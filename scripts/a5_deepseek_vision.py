"""A5：测试 DeepSeek 看图。

把文件夹里的每张图片发给 deepseek-flash，要求按固定 JSON 回答"有没有火、把握多大、理由"，
记下每次的耗时、token 数和费用；最后试一次"图片 + 工具调用"能不能放在同一个请求里。

key 写在仓库根目录的 .env 里，只有一行：DEEPSEEK_API_KEY=你的key（.env 不会被提交）。
接口说明：https://api-docs.deepseek.com/zh-cn/guides/vision （2026-12-05 查）

用法：python scripts/a5_deepseek_vision.py              （关闭思考模式，复核要快）
      python scripts/a5_deepseek_vision.py --thinking   （打开思考模式，对比耗时和费用）
"""
import argparse
import base64
import json
import mimetypes
import time
from datetime import datetime
from pathlib import Path

from openai import OpenAI

PROMPT = """判断这张图片里有没有火（正在燃烧的火焰，或燃烧产生的烟）。
只输出 json，不要输出别的内容，格式如下：
{"is_fire": true, "confidence": 0.9, "reason": "画面中间有橙色火焰，上方有黑烟"}
is_fire：有火填 true，没有填 false。
confidence：你对这个判断有多大把握，0 到 1 之间的小数。
reason：中文，一句话，不超过 50 字。"""

TOOLS = [{
    "type": "function",
    "function": {
        "name": "report_fire",
        "description": "报告图片里有没有火",
        "parameters": {
            "type": "object",
            "properties": {
                "is_fire": {"type": "boolean", "description": "有火填 true，没有填 false"},
                "confidence": {"type": "number", "description": "把握多大，0 到 1"},
                "reason": {"type": "string", "description": "一句话理由"},
            },
            "required": ["is_fire", "confidence", "reason"],
        },
    },
}]

# deepseek-flash 空闲时段价格（元 / 百万 token）：输入命中缓存、输入未命中、输出。
# 工作日 9:00–12:00、14:00–18:00 是高峰，价格翻倍。来源：官网价格页，2026-12-05 查。
PRICE_HIT, PRICE_MISS, PRICE_OUT = 0.02, 1.0, 4.0

parser = argparse.ArgumentParser()
parser.add_argument("--images", default="data/samples/a4", help="放测试图片的文件夹")
parser.add_argument("--model", default="deepseek-flash")
parser.add_argument("--thinking", action="store_true", help="打开思考模式（官方默认开，这里默认关）")
parser.add_argument("--out", default="outputs/a5_deepseek")
args = parser.parse_args()
mode = "thinking" if args.thinking else "no_thinking"


def load_key():
    env = Path(".env")
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("DEEPSEEK_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"')
    return ""


def image_block(path):
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def cost_yuan(usage, when):
    hit = getattr(usage, "prompt_cache_hit_tokens", None) or 0
    miss = getattr(usage, "prompt_cache_miss_tokens", None)
    if miss is None:
        miss = usage.prompt_tokens - hit
    peak = when.weekday() < 5 and (9 <= when.hour < 12 or 14 <= when.hour < 18)  # 没算法定节假日
    return (hit * PRICE_HIT + miss * PRICE_MISS + usage.completion_tokens * PRICE_OUT) / 1e6 * (2 if peak else 1)


def check_answer(text):
    """检查是不是约定格式的 JSON，返回 (是否合法, 解析结果)。"""
    try:
        ans = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return False, None
    if not isinstance(ans, dict):
        return False, None
    ok = (
        isinstance(ans.get("is_fire"), bool)
        and isinstance(ans.get("confidence"), (int, float))
        and 0 <= ans["confidence"] <= 1
        and isinstance(ans.get("reason"), str)
    )
    return ok, ans


def ask(test, img, text, **kwargs):
    """把一段文字和一张图片发给模型，返回 (响应, 记录)；出错时响应是 None。"""
    content = [{"type": "text", "text": text}, image_block(img)]
    when = datetime.now()
    rec = {"test": test, "mode": mode, "image": img.name, "time": when.isoformat(timespec="seconds"), "valid": False}
    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": content}],
            extra_body={"thinking": {"type": "enabled" if args.thinking else "disabled"}},
            **kwargs,
        )
    except Exception as e:  # 记下报错，接着测下一张
        rec.update(seconds=round(time.perf_counter() - start, 2), error=f"{type(e).__name__}: {e}")
        return None, rec
    rec.update(seconds=round(time.perf_counter() - start, 2),
               usage=resp.usage.model_dump(), cost_yuan=cost_yuan(resp.usage, when))
    return resp, rec


key = load_key()
if not key:
    raise SystemExit("没找到 key：在仓库根目录的 .env 里写一行 DEEPSEEK_API_KEY=你的key")
images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
if not images:
    raise SystemExit(f"{args.images} 里没有图片")

# 不自动重试，量出来的才是一次请求的真实耗时
client = OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=60, max_retries=0)
records = []

print(f"== 看图 + JSON 输出：{args.model}，思考模式{'开' if args.thinking else '关'}，{len(images)} 张图 ==")
for img in images:
    resp, rec = ask("json", img, PROMPT, response_format={"type": "json_object"})
    if resp is None:
        print(f"{img.name}  出错（{rec['seconds']} 秒）：{rec['error']}")
    else:
        content = resp.choices[0].message.content
        rec["valid"], ans = check_answer(content)
        rec.update(answer=ans, raw=content)
        a = ans or {}
        verdict = "JSON 合法" if rec["valid"] else f"JSON 不合法：{(content or '')[:80]!r}"
        print(f"{img.name}  有火={a.get('is_fire')}  把握={a.get('confidence')}  {rec['seconds']} 秒  "
              f"输入 {resp.usage.prompt_tokens} / 输出 {resp.usage.completion_tokens} token  "
              f"{rec['cost_yuan']:.5f} 元  {verdict}")
        if a.get("reason"):
            print(f"    理由：{a['reason']}")
    records.append(rec)

answered = [r for r in records if "usage" in r]
print(f"\n合法 JSON：{sum(r['valid'] for r in records)}/{len(records)}")
if answered:
    secs = [r["seconds"] for r in answered]
    total = sum(r["cost_yuan"] for r in answered)
    print(f"耗时：平均 {sum(secs) / len(secs):.1f} 秒，最快 {min(secs):.1f}，最慢 {max(secs):.1f}")
    print(f"费用：共 {total:.4f} 元，平均每张 {total / len(answered):.5f} 元")

print("\n== 图片 + 工具调用放在同一个请求里 ==")
img = images[-1]
resp, rec = ask("tools", img, "判断这张图片里有没有火，然后调用 report_fire 工具报告结果。", tools=TOOLS)
if resp is None:
    print(f"{img.name}  出错（{rec['seconds']} 秒）：{rec['error']}")
elif resp.choices[0].message.tool_calls:
    fn = resp.choices[0].message.tool_calls[0].function
    rec["valid"], _ = check_answer(fn.arguments)
    rec["tool_call"] = {"name": fn.name, "arguments": fn.arguments}
    print(f"{img.name}  调用了 {fn.name}（{rec['seconds']} 秒），参数{'合法' if rec['valid'] else '不合法'}：{fn.arguments}")
else:
    rec["raw"] = resp.choices[0].message.content
    print(f"{img.name}  请求成功，但没调用工具，直接回答了（{rec['seconds']} 秒）：{(rec['raw'] or '')[:100]}")
records.append(rec)

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{mode}.jsonl"
log_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
print(f"\n每次调用的完整记录：{log_path}")
