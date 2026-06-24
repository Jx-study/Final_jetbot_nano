"""utils/yolo.py

TRT_YOLO wrapper for YOLO11n TensorRT engine (.trt).

YOLO11n TRT output shape: [1, 8 + num_classes - 4, 8400]
  actually exported as:   [1, 4 + num_classes, 8400]
  where each column is:   [cx, cy, w, h, cls0_conf, cls1_conf, ...]

detect() returns (boxes, scores, classes) matching the same interface
as the original YOLOv4 wrapper so final.ipynb needs no changes.
"""

import numpy as np
import cv2
import tensorrt as trt
import pycuda.driver as cuda

# NOTE: we intentionally do NOT `import pycuda.autoinit`.
# autoinit creates its OWN CUDA primary context, which on the 4GB Jetson Nano
# duplicates the context torch already created (hundreds of MB wasted, enough
# to starve the camera's NVMM buffer allocation -> "nvbuf_utils: dmabuf_fd -1").
# Instead we retain the SAME primary context torch already initialised, so the
# two share one context. Caller must have initialised CUDA via torch first
# (e.g. torch.device('cuda') / any .cuda() call) before constructing TRT_YOLO.
cuda.init()


class HostDeviceMem:
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem


class TRT_YOLO:
    def __init__(self, model, input_shape, category_num=4, cuda_ctx=None):
        """
        model        : model name, used to locate '<model>.trt' in current dir
        input_shape  : (H, W) e.g. (320, 320)
        category_num : number of classes (4 for stop/pedestrian/rail/blocked)
        """
        self.input_shape = input_shape   # (H, W)
        self.num_classes = category_num

        # Share torch's existing primary context instead of creating a new one.
        # retain_primary_context() returns the context torch already made; it
        # does NOT allocate a second context. We push it while building buffers
        # so allocations land in the right context.
        if cuda_ctx is None:
            cuda_ctx = cuda.Device(0).retain_primary_context()
        self.cuda_ctx = cuda_ctx
        self.cuda_ctx.push()

        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        self.engine = self._load_engine(model)
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings, self.stream = \
            self._allocate_buffers()

        self.cuda_ctx.pop()

    def _load_engine(self, model):
        trt_path = '%s.trt' % model
        with open(trt_path, 'rb') as f, trt.Runtime(self.trt_logger) as runtime:
            return runtime.deserialize_cuda_engine(f.read())

    def _allocate_buffers(self):
        inputs, outputs, bindings = [], [], []
        stream = cuda.Stream()
        for binding in self.engine:
            shape = self.engine.get_binding_shape(binding)
            size = trt.volume(shape) * self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))
            if self.engine.binding_is_input(binding):
                inputs.append(HostDeviceMem(host_mem, device_mem))
            else:
                outputs.append(HostDeviceMem(host_mem, device_mem))
        return inputs, outputs, bindings, stream

    def _preprocess(self, img):
        h, w = self.input_shape
        img = cv2.resize(img, (w, h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.ascontiguousarray(img)

    def _postprocess(self, raw, img_w, img_h, conf_th, nms_th=0.45):
        """
        raw  : flat float32 array from TRT output binding
        YOLO11n ONNX/TRT output after export: shape [1, 4+nc, 8400]
        We receive it flattened; reshape accordingly.
        """
        nc = self.num_classes
        # reshape to [4+nc, 8400] then transpose to [8400, 4+nc]
        out = raw.reshape(4 + nc, -1).T   # (8400, 4+nc)

        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        class_confs = out[:, 4:]          # (8400, nc)

        scores = class_confs.max(axis=1)
        class_ids = class_confs.argmax(axis=1)

        mask = scores >= conf_th
        if not mask.any():
            return (np.zeros((0, 4), dtype=np.int32),
                    np.zeros(0, dtype=np.float32),
                    np.zeros(0, dtype=np.int32))

        cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        # convert from normalised [0,1] cx/cy/w/h  →  pixel x1y1x2y2
        ih, iw = self.input_shape
        x1 = ((cx - bw / 2) * img_w / iw).astype(np.float32)
        y1 = ((cy - bh / 2) * img_h / ih).astype(np.float32)
        x2 = ((cx + bw / 2) * img_w / iw).astype(np.float32)
        y2 = ((cy + bh / 2) * img_h / ih).astype(np.float32)

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_th, nms_th)

        if len(indices) == 0:
            return (np.zeros((0, 4), dtype=np.int32),
                    np.zeros(0, dtype=np.float32),
                    np.zeros(0, dtype=np.int32))

        indices = np.array(indices).flatten()
        x1f = np.clip(x1[indices], 0, img_w - 1).astype(np.int32)
        y1f = np.clip(y1[indices], 0, img_h - 1).astype(np.int32)
        x2f = np.clip(x2[indices], 0, img_w - 1).astype(np.int32)
        y2f = np.clip(y2[indices], 0, img_h - 1).astype(np.int32)
        boxes = np.stack([x1f, y1f, x2f, y2f], axis=1)

        return boxes, scores[indices], class_ids[indices].astype(np.int32)

    def detect(self, img, conf_th=0.5):
        """
        img     : BGR uint8 numpy array (any resolution)
        conf_th : confidence threshold

        Returns:
            boxes   : (N, 4) int32  [x1, y1, x2, y2] in pixel coords
            scores  : (N,)   float32
            classes : (N,)   int32
        """
        img_h, img_w = img.shape[:2]
        self.inputs[0].host = self._preprocess(img)

        if self.cuda_ctx:
            self.cuda_ctx.push()
        [cuda.memcpy_htod_async(i.device, i.host, self.stream)
         for i in self.inputs]
        self.context.execute_async_v2(
            bindings=self.bindings, stream_handle=self.stream.handle)
        [cuda.memcpy_dtoh_async(o.host, o.device, self.stream)
         for o in self.outputs]
        self.stream.synchronize()
        if self.cuda_ctx:
            self.cuda_ctx.pop()

        return self._postprocess(
            self.outputs[0].host, img_w, img_h, conf_th)

    def __del__(self):
        del self.outputs
        del self.inputs
        del self.stream
