"""B5：按官方划分准备训练用的 D-Fire 数据集。

官方只分了训练集和测试集，另给了 5 折交叉验证名单。这里用第 1 折：
  训练 = dfire_train1.txt，验证 = dfire_valid1.txt（都来自官方训练集），测试 = dfire_test.txt。
图片用硬链接放进 data/dfire_yolo，不多占空间。注意：Ultralytics 读到结尾残缺的 JPEG 会重新保存，
硬链接下 data/dfire 里的同一张图也会跟着变（原始压缩包不受影响）。标签复制一份再修（A6 查出的问题）：
  所有框裁到图片范围以内，裁完宽或高为 0 的框删掉。改了哪些记在 data/dfire_yolo/label_fixes.txt。
最后写 configs/dfire.yaml 给 Ultralytics 用。

用法：python scripts/b5_prepare_dfire.py
"""
import argparse
import os
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--src", default="data/dfire", help="A6 解压出来的数据集")
parser.add_argument("--splits", default="data/dfire_splits/Data splitting", help="官方划分名单")
parser.add_argument("--fold", type=int, default=1, help="用 5 折交叉验证的第几折")
parser.add_argument("--dst", default="data/dfire_yolo")
parser.add_argument("--yaml", default="configs/dfire.yaml")
args = parser.parse_args()
src, splits, dst = Path(args.src), Path(args.splits), Path(args.dst)
cv = splits / "5-fold cross validation"


def read_list(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def names_in(folder):
    return {p.name for p in (src / folder / "images").iterdir()}


# split 名 -> (名单, 图片所在的官方文件夹)
plan = {
    "train": (read_list(cv / f"dfire_train{args.fold}.txt"), "train"),
    "val": (read_list(cv / f"dfire_valid{args.fold}.txt"), "train"),
    "test": (read_list(splits / "dfire_test.txt"), "test"),
}

# 先核对名单：训练和验证不重叠，合起来正好是官方训练集；测试名单正好是官方测试集
train, val, test = (set(plan[k][0]) for k in ("train", "val", "test"))
assert not train & val, "训练和验证名单有重叠"
assert train | val == set(read_list(splits / "dfire_train.txt")) == names_in("train"), "训练 + 验证和官方训练集对不上"
assert test == names_in("test"), "测试名单和官方测试集对不上"

if dst.exists():
    raise SystemExit(f"{dst} 已经存在；要重新生成就先删掉它")

fixes, clipped, dropped, copied = [], 0, 0, 0
for split, (names, folder) in plan.items():
    (dst / "images" / split).mkdir(parents=True)
    (dst / "labels" / split).mkdir(parents=True)
    for name in names:
        img = src / folder / "images" / name
        try:
            os.link(img, dst / "images" / split / name)
        except OSError:  # 不在同一个盘时不能硬链接，就复制
            shutil.copy2(img, dst / "images" / split / name)
            copied += 1

        label = (src / folder / "labels" / name).with_suffix(".txt")
        out = []
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c, *v = line.split()
            xc, yc, w, h = map(float, v)
            x1, y1 = max(0.0, xc - w / 2), max(0.0, yc - h / 2)
            x2, y2 = min(1.0, xc + w / 2), min(1.0, yc + h / 2)
            if x2 <= x1 or y2 <= y1:
                dropped += 1
                fixes.append(f"{split}/{label.name}  删掉：{line.strip()}")
                continue
            new = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            if any(abs(a - b) > 1e-9 for a, b in zip(new, (xc, yc, w, h))):
                clipped += 1
                fixed = f"{c} " + " ".join(f"{a:.6f}" for a in new)
                fixes.append(f"{split}/{label.name}  裁剪：{line.strip()}  ->  {fixed}")
                out.append(fixed)
            else:
                out.append(line.strip())  # 没问题的行原样保留
        (dst / "labels" / split / label.name).write_text("".join(s + "\n" for s in out), encoding="utf-8")

(dst / "label_fixes.txt").write_text("".join(s + "\n" for s in fixes), encoding="utf-8")
Path(args.yaml).parent.mkdir(parents=True, exist_ok=True)
Path(args.yaml).write_text(
    f"# D-Fire：训练和验证用官方 5 折交叉验证的第 {args.fold} 折，测试用官方测试集。\n"
    "# 由 scripts/b5_prepare_dfire.py 生成。path 要写绝对路径：写相对路径时 Ultralytics 会接到它的 datasets_dir 后面。\n"
    f"path: {dst.resolve().as_posix()}\n"
    "train: images/train\nval: images/val\ntest: images/test\n"
    "names:\n  0: smoke\n  1: fire\n",
    encoding="utf-8",
)

print(f"训练 {len(train)} 张、验证 {len(val)} 张、测试 {len(test)} 张（第 {args.fold} 折）")
print(f"图片：硬链接 {len(train) + len(val) + len(test) - copied} 张，复制 {copied} 张")
print(f"标签：裁剪了 {clipped} 个超出图片的框，删掉了 {dropped} 个宽或高为 0 的框；改动记录在 {dst / 'label_fixes.txt'}")
print(f"配置：{args.yaml}")
