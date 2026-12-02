"""摄像头实时检测火焰和烟雾。

显示带框的画面并保存成视频；按 s 截图，按 q 退出，到了 --seconds 也会自动退出。
用法：python scripts/webcam_detect.py --seconds 60
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="weights/fire-smoke-yolov8n/best.pt")
parser.add_argument("--camera", type=int, default=0, help="摄像头编号，笔记本自带的一般是 0")
parser.add_argument("--seconds", type=float, default=60, help="最长运行多少秒")
parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
parser.add_argument("--out", default="outputs/webcam")
args = parser.parse_args()

model = YOLO(args.weights)
cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit(f"打不开摄像头 {args.camera}")

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
video_path = out_dir / f"webcam_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
writer = None
frames = fire_frames = 0
infer_ms = 0.0
start = time.time()

while time.time() - start < args.seconds:
    ok, frame = cap.read()
    if not ok:
        break
    result = model.predict(frame, conf=args.conf, verbose=False)[0]
    frames += 1
    infer_ms += result.speed["inference"]
    if any(model.names[int(c)] == "fire" for c in result.boxes.cls):
        fire_frames += 1

    annotated = result.plot()
    if writer is None:
        h, w = annotated.shape[:2]
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
    writer.write(annotated)
    cv2.imshow("fire detection (s: screenshot, q: quit)", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        shot = out_dir / f"shot_{time.strftime('%H%M%S')}.jpg"
        cv2.imwrite(str(shot), annotated)
        print(f"截图：{shot}")
    elif key == ord("q"):
        break

elapsed = time.time() - start
cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()

if frames:
    print(f"共 {frames} 帧，用时 {elapsed:.1f} 秒，平均 {frames / elapsed:.1f} 帧/秒")
    print(f"检测到 fire 的帧：{fire_frames}（{fire_frames / frames:.0%}）")
    print(f"平均推理耗时：{infer_ms / frames:.1f} ms")
    print(f"视频：{video_path}")
