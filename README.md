# fire-agent

基于 YOLO 和大模型智能体的宿舍自动灭火系统（本科毕业设计）

An automatic fire extinguishing system for dormitories based on YOLO and a large language model agent.

## 简介

摄像头画面先由 YOLO 检测火焰和烟雾，再交给多模态大模型看图复核，减少台灯、暖光灯、屏幕里播放的火焰视频这类东西造成的误报。确认起火后，系统先通知人，再在安全规则的约束下断电、用云台对准火源喷水，最后复查现场并再次通知。

大模型只能让系统更谨慎，不能单独决定喷水：每个动作执行前都要先过一遍写死在程序里的规则；断网或接口超时时，系统退回规则模式，仍然能报警和断电；急停按钮优先级最高。

```
摄像头 ─> YOLO 初筛 ─> 大模型复核 ─> 通知 ─> 断电 ─> 云台对准 ─> 喷水 ─> 复查 ─> 再次通知
                                    └──── 每一步都先经过规则引擎 ────┘
```

## 系统组成

| 部分 | 内容 |
|---|---|
| 检测 | Ultralytics YOLO，在 D-Fire 数据集上训练，类别为 smoke、fire |
| 复核 | 多模态大模型看图，按固定格式输出 JSON：是不是真火、可信度、理由 |
| 规则引擎 | 允许喷水的条件、单次喷水时长和轮数、超时降级、急停优先 |
| 执行端 | ESP32 通过 USB 串口接收指令，控制二自由度舵机云台、12V 隔膜水泵、继电器断电和声光报警，读取火焰传感器和急停按钮 |
| 通知 | 企业微信群机器人 |

## 进度

- [x] 开发环境：Python 3.12、PyTorch（CUDA 版）、Ultralytics
- [x] 用公开的预训练权重测试火焰、烟雾检测（图片、视频）
- [x] 摄像头实时检测脚本
- [ ] 在 D-Fire 上训练检测模型
- [ ] 大模型复核模块
- [ ] 规则引擎和智能体工具
- [ ] ESP32 固件和串口通信
- [ ] 整体闭环、对比实验和断网降级测试

## 目录

| 目录 | 内容 |
|---|---|
| `configs/` | data.yaml、训练参数、规则配置 |
| `scripts/` | 训练、评估、预测脚本 |
| `agent/` | 大模型复核、规则引擎、工具、通知 |
| `firmware/` | ESP32 程序 |
| `data/` | 数据集（不包含在仓库中） |
| `weights/` | 模型权重（不包含在仓库中） |
| `outputs/` | 图表、日志、实验结果（不包含在仓库中） |

## 环境

开发环境：Windows 10、Python 3.12、NVIDIA RTX 4060 Laptop（8 GB 显存）。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
pip install -r requirements.txt
```

- 先装 PyTorch，再装其他依赖。顺序反过来，ultralytics 会自己装一个只能用 CPU 的 PyTorch。
- CUDA 版本要在显卡驱动支持的范围内，到 [pytorch.org](https://pytorch.org/get-started/locally/) 按自己的情况选安装命令。
- 检查能不能用显卡：`python -c "import torch; print(torch.cuda.is_available())"` 应该输出 `True`。

## 使用

模型权重不随仓库提供，放到 `weights/` 下。

检测图片或视频：

```powershell
yolo predict model=weights/fire-smoke-yolov8n/best.pt source=<图片、视频或文件夹> conf=0.25
```

摄像头实时检测：

```powershell
python scripts/webcam_detect.py --seconds 60
```

按 `s` 截图，按 `q` 退出；带框的视频和截图保存在 `outputs/webcam/`。其他参数见 `python scripts/webcam_detect.py --help`。

## 安全说明和免责声明

- 本项目是毕业设计的实验原型，**不是经过认证的消防产品**，不能代替烟雾报警器、灭火器等正规消防设施。
- 硬件只使用 12V 以下的低压电。"断电"用继电器切断 USB 小灯来模拟，**不要改装 220V 线路**。
- 水和电要隔开；调试水路前先断开电源。
- **不要在室内点火测试。** 调试时用屏幕播放火焰视频触发系统；真火测试要在安全的室外场地进行，旁边备好灭火器或水桶，最好有人陪同。
- 使用本项目的代码、硬件方案造成的任何损失，由使用者自行承担。

## 致谢

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)：目标检测框架。
- [D-Fire 数据集](https://github.com/gaia-solutions-on-demand/DFireDataset)：P. V. A. B. de Venâncio, A. C. Lisboa, A. V. Barbosa. An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices. *Neural Computing and Applications*, 2022.
- [rabahdev/fire-smoke-yolov8n](https://huggingface.co/rabahdev/fire-smoke-yolov8n)：在 D-Fire 上训练的 YOLOv8n 权重，用于前期测试。

## 许可证

Copyright (C) 2026 xxoingr

本项目使用 [GNU AGPL-3.0](LICENSE) 许可证。项目依赖的 Ultralytics YOLO 采用 AGPL-3.0，因此本项目也采用同一许可证。数据集和模型权重不包含在仓库中，使用时请遵守它们各自的许可证。
