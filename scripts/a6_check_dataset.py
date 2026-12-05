"""A6：检查 D-Fire 数据集。

统计每个划分的图片数、每类框数，以及"只有火 / 只有烟 / 都有 / 都没有"的图片数，和官方 README 对比；
检查标注格式（类别编号、坐标范围、框越界）和打不开的图片；找出内容完全相同、却分在不同划分里的图片；
最后按类别抽 30 张，把框画回原图，拼成一张总览图，用来核对标注和类别编号。

用法：python scripts/a6_check_dataset.py --root data/dfire
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

NAMES = {0: "smoke", 1: "fire"}  # 按指导书的约定，抽查图上核对框是不是真的落在烟和火上
COLORS = {0: (0, 200, 255), 1: (255, 0, 255)}  # 烟用青色、火用品红，和火焰、烟、草木的颜色都区分得开
README = {"images": 21527, "fire_only": 1164, "smoke_only": 5867, "both": 4658, "none": 9838,
          "fire_boxes": 14692, "smoke_boxes": 11865}  # 官方 README 公布的数字
COLUMNS = {"images": "图片", "fire_only": "只有火", "smoke_only": "只有烟", "both": "都有", "none": "都没有",
           "fire_boxes": "火框", "smoke_boxes": "烟框"}
QUOTA = {"fire_only": 8, "smoke_only": 8, "both": 8, "none": 6}  # 抽查 30 张，每类都覆盖到
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

parser = argparse.ArgumentParser()
parser.add_argument("--root", default="data/dfire", help="数据集解压后的文件夹")
parser.add_argument("--out", default="outputs/a6_check")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
root = Path(args.root)
out = Path(args.out)
(out / "samples").mkdir(parents=True, exist_ok=True)


def label_path(img):
    """YOLO 的约定：.../images/xxx.jpg 的标签在 .../labels/xxx.txt。"""
    parts = list(img.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def split_of(img):
    parts = img.relative_to(root).parts
    return parts[parts.index("images") - 1] if "images" in parts[1:] else img.parent.name


def read_boxes(lab, problems):
    boxes = []
    for n, line in enumerate(lab.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        f = line.split()
        try:
            if len(f) != 5:
                raise ValueError
            c, (xc, yc, w, h) = int(f[0]), map(float, f[1:])
        except ValueError:
            problems.append((str(lab), f"第 {n} 行格式不对：{line.strip()[:40]}"))
            continue
        if c not in NAMES:
            problems.append((str(lab), f"第 {n} 行类别编号是 {c}"))
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
            problems.append((str(lab), f"第 {n} 行坐标不在 0～1 之间，或宽高不是正数"))
        elif xc - w / 2 < -0.01 or xc + w / 2 > 1.01 or yc - h / 2 < -0.01 or yc + h / 2 > 1.01:
            problems.append((str(lab), f"第 {n} 行框超出图片边界"))
        boxes.append((c, xc, yc, w, h))
    return boxes


images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)
if not images:
    raise SystemExit(f"{root} 里没有图片")
print(f"找到 {len(images)} 张图片，开始检查……")

stats = defaultdict(Counter)
problems = []
sizes = Counter()
hashes = defaultdict(list)
by_category = defaultdict(list)
for img in images:
    split, lab = split_of(img), label_path(img)
    if lab.exists():
        boxes = read_boxes(lab, problems)
    else:
        boxes = []
        problems.append((str(img), "没有标签文件"))
    classes = {b[0] for b in boxes}
    cat = "both" if {0, 1} <= classes else "fire_only" if 1 in classes else "smoke_only" if 0 in classes else "none"
    s = stats[split]
    s["images"] += 1
    s[cat] += 1
    for b in boxes:
        s[f"{NAMES.get(b[0], b[0])}_boxes"] += 1
    try:
        with Image.open(img) as im:
            sizes[im.size] += 1
    except OSError:
        problems.append((str(img), "图片打不开"))
        continue
    hashes[hashlib.md5(img.read_bytes()).hexdigest()].append((split, str(img.relative_to(root))))
    by_category[cat].append((img, boxes))

expected_labels = {label_path(p) for p in images}
for p in root.rglob("*.txt"):
    if "labels" in p.parts and p not in expected_labels:
        problems.append((str(p), "标签文件没有对应的图片"))

# 统计表（Markdown 格式，可以直接贴进开发日志）
total = Counter()
for s in stats.values():
    total.update(s)
print("\n| 划分 | " + " | ".join(COLUMNS.values()) + " |")
print("|" + "---|" * (len(COLUMNS) + 1))
for name, s in sorted(stats.items()) + [("合计", total), ("README", README)]:
    print(f"| {name} | " + " | ".join(f"{s.get(c, 0):,}" for c in COLUMNS) + " |")
diff = {COLUMNS[c]: total.get(c, 0) - README[c] for c in COLUMNS if total.get(c, 0) != README[c]}
print("和 README 完全一致" if not diff else f"和 README 不一致（实际减 README）：{diff}")

kinds = Counter(re.sub(r"第 \d+ 行", "", msg).split("：")[0] for _, msg in problems)
print(f"\n标注和图片问题：{len(problems)} 处" + (f"，按类型：{dict(kinds)}" if problems else ""))
for path, msg in problems[:15]:
    print(f"  {path}  {msg}")

dups = [v for v in hashes.values() if len(v) > 1]
cross = [v for v in dups if len({sp for sp, _ in v}) > 1]
print(f"\n内容完全相同的图片：{len(dups)} 组，其中分在不同划分里的 {len(cross)} 组")
for v in cross[:5]:
    print("  " + "  =  ".join(f"[{sp}] {p}" for sp, p in v))

print(f"\n图片尺寸：{len(sizes)} 种；最常见的：" + "，".join(f"{w}×{h}（{n} 张）" for (w, h), n in sizes.most_common(5)))

# 抽查：每类各抽几张，画框后拼成总览图
rng = random.Random(args.seed)
picked = [(cat, img, boxes) for cat, n in QUOTA.items()
          for img, boxes in rng.sample(by_category[cat], min(n, len(by_category[cat])))]
tile_w, tile_h, cap_h, cols = 400, 300, 26, 6
sheet = Image.new("RGB", (cols * tile_w, (len(picked) + cols - 1) // cols * (tile_h + cap_h)), "white")
cap_font = ImageFont.load_default(size=16)
for i, (cat, img, boxes) in enumerate(picked):
    im = Image.open(img).convert("RGB")
    W, H = im.size
    draw = ImageDraw.Draw(im)
    lw = max(2, round(min(W, H) / 150))
    fs = max(14, round(min(W, H) / 25))
    font = ImageFont.load_default(size=fs)
    for c, xc, yc, w, h in boxes:
        x1, y1, x2, y2 = (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H
        color = COLORS.get(c, (255, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        draw.text((x1 + lw, max(0, y1 - fs - 2)), NAMES.get(c, str(c)), fill=color, font=font)
    im.save(out / "samples" / f"{i + 1:02d}_{cat}_{img.stem}.jpg", quality=90)
    im.thumbnail((tile_w, tile_h))
    x, y = (i % cols) * tile_w, (i // cols) * (tile_h + cap_h)
    sheet.paste(im, (x + (tile_w - im.width) // 2, y + (tile_h - im.height) // 2))
    ImageDraw.Draw(sheet).text((x + 4, y + tile_h + 4), f"{i + 1:02d} {cat} {img.name}"[:44], fill="black", font=cap_font)
sheet.save(out / "spot_check.jpg", quality=90)

summary = {"stats": {k: dict(v) for k, v in stats.items()}, "total": dict(total), "readme": README,
           "problems": problems, "duplicate_groups": len(dups), "cross_split_duplicates": cross,
           "sizes": {f"{w}x{h}": n for (w, h), n in sizes.most_common()},
           "spot_check": [f"{i + 1:02d} {cat} {img.relative_to(root)}" for i, (cat, img, _) in enumerate(picked)]}
(out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n抽查总览图：{out / 'spot_check.jpg'}（{len(picked)} 张；单张带框的图在 {out / 'samples'}）")
print(f"完整结果：{out / 'summary.json'}")
