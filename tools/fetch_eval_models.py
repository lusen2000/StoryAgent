# -*- coding: utf-8 -*-
"""下载评估用真实模型权重到 models/eval/。

    python tools/fetch_eval_models.py

CLIP:  openai/clip-vit-base-patch32  (~605 MB, 走 hf-mirror)
DINOv2: facebook/dinov2-base         (~346 MB, 走 ModelScope)

两个小文件用单连接 + 重试；大文件用 Range 分块并行。下载后可用
SB_REAL_CLIP=1 SB_REAL_DINO=1 启用真实指标（见 README）。
"""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "eval"
_lock = threading.Lock()

# (目标相对路径, 下载 URL, 是否大文件)
CLIP = "https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/"
DINO = "https://www.modelscope.cn/models/facebook/dinov2-base/resolve/master/"

FILES = [
    # CLIP 必要文件
    ("clip/config.json", CLIP + "config.json", False),
    ("clip/preprocessor_config.json", CLIP + "preprocessor_config.json", False),
    ("clip/tokenizer_config.json", CLIP + "tokenizer_config.json", False),
    ("clip/special_tokens_map.json", CLIP + "special_tokens_map.json", False),
    ("clip/vocab.json", CLIP + "vocab.json", False),
    ("clip/merges.txt", CLIP + "merges.txt", False),
    ("clip/tokenizer.json", CLIP + "tokenizer.json", False),
    ("clip/pytorch_model.bin", CLIP + "pytorch_model.bin", True),
    # DINOv2 必要文件
    ("dinov2/config.json", DINO + "config.json", False),
    ("dinov2/preprocessor_config.json", DINO + "preprocessor_config.json", False),
    ("dinov2/model.safetensors", DINO + "model.safetensors", True),
]

CHUNK = 64 * 1024 * 1024
WORKERS = 6


def log(m):
    with _lock:
        print("[EVAL-MODEL] " + m, flush=True)


def total_size(url):
    r = requests.head(url, allow_redirects=True, timeout=30)
    cl = r.headers.get("Content-Length")
    if cl:
        return int(cl)
    r2 = requests.get(url, headers={"Range": "bytes=0-0"},
                      stream=True, timeout=30)
    cr = r2.headers.get("Content-Range", "")
    r2.close()
    if "/" not in cr:
        return 0
    return int(cr.rsplit("/", 1)[1])


def download_small(url, out):
    for i in range(1, 5):
        try:
            with requests.get(url, stream=True, timeout=(20, 180)) as r:
                r.raise_for_status()
                with open(out, "wb") as f:
                    for c in r.iter_content(1 << 20):
                        if c:
                            f.write(c)
            return out.stat().st_size
        except Exception as e:
            log("  retry %s %d/4: %s" % (out.name, i, e))
            time.sleep(2 * i)
    raise RuntimeError("下载失败 " + str(out))


def get_range(url, start, end, path, retries=4):
    want = end - start + 1
    for i in range(1, retries + 1):
        try:
            with requests.get(url, headers={"Range": "bytes=%d-%d" % (start, end)},
                              stream=True, timeout=(20, 240)) as r:
                if r.status_code != 206:
                    raise IOError("期望 206，得到 %s" % r.status_code)
                with open(path, "wb") as f:
                    for c in r.iter_content(1 << 20):
                        if c:
                            f.write(c)
            if path.stat().st_size == want:
                return want
            raise IOError("短读")
        except Exception as e:
            log("  retry chunk %d/%d: %s" % (i, retries, e))
            time.sleep(2 * i)
    raise RuntimeError("分块失败 %s" % path)


def download_big(url, out):
    part = out.with_suffix(out.suffix + ".part")
    total = total_size(url)
    if out.exists() and out.stat().st_size == total:
        log("SKIP %-28s %.2f MB" % (out.name, total / 1e6))
        return total
    if not total:
        return download_small(url, out)
    ranges = []
    s = 0
    while s < total:
        ranges.append((s, min(s + CHUNK - 1, total - 1)))
        s += CHUNK
    tmp = DEST / ".chunks"
    tmp.mkdir(exist_ok=True)
    log("START %-28s %.2f MB, %d 块" % (out.name, total / 1e6, len(ranges)))
    t0 = time.time()
    jobs = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, (a, b) in enumerate(ranges):
            p = tmp / ("%s.chunk%03d" % (out.name, i))
            jobs.append((p, ex.submit(get_range, url, a, b, p)))
    with open(part, "wb") as f:
        for p, fut in jobs:
            fut.result()
            with open(p, "rb") as c:
                while True:
                    buf = c.read(1 << 22)
                    if not buf:
                        break
                    f.write(buf)
            p.unlink()
    if part.stat().st_size != total:
        raise RuntimeError("%s 大小不符" % out.name)
    part.replace(out)
    log("DONE  %-28s %.2f MB  %.1fs" %
        (out.name, total / 1e6, time.time() - t0))
    return total


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for rel, url, big in FILES:
        out = DEST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size > 0:
            log("SKIP %s" % rel)
            continue
        try:
            if big:
                download_big(url, out)
            else:
                n = download_small(url, out)
                log("OK   %-28s %d bytes" % (rel, n))
        except Exception as e:
            log("FAILED %s: %s" % (rel, e))
            return 1
    log("全部就绪，目录: %s" % DEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
