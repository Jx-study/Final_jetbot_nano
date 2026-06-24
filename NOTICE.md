# 出處與授權聲明（NOTICE）

本期末專案的 **Road Following** 部分（資料收集、訓練、TensorRT 轉換、live demo 等流程與 notebook）改寫自 NVIDIA 官方 JetBot 開源專案：

- 專案名稱：JetBot — An educational AI robot based on NVIDIA Jetson Nano
- 來源：NVIDIA-AI-IOT, <https://github.com/NVIDIA-AI-IOT/jetbot>
- 官方文件：<https://jetbot.org>
- 授權：MIT License

原始（未修改）的參考 notebook 保留於專案的 [`ref/road_following/`](../ref/road_following/) 目錄。
本專案在其基礎上加入以下修改與整合，屬於本組成果：

1. 整合 YOLO11n 路牌辨識與 ResNet18 道路跟隨。
2. 以 PD 控制與 `camera.observe(execute)` 事件驅動方式整合巡線與偵測。
3. State Machine 路牌行為控制、防誤判機制（conf 門檻、連續幀確認、cooldown、框寬門檻）。

相關整合程式碼見 [`final.ipynb`](final.ipynb) 與 [`final_yolov11n.ipynb`](final_yolov11n.ipynb)。

---

## MIT License（NVIDIA-AI-IOT/jetbot 原始授權）

依 MIT License 規定，需於再散布時保留下列版權聲明。完整授權條款請參見原始 repository。

```
Copyright (c) 2019 NVIDIA Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
