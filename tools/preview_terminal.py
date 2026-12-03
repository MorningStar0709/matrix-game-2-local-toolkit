"""终端内 ANSI 真彩色帧预览：把一帧画面渲染成半块字符画。

每个字符用上半块 ▀ 表示两个竖直像素：前景色=上像素，背景色=下像素，
于是 rows*2 的像素高度只占 rows 行终端行。零依赖（PIL + 转义序列），
任何现代终端可直接显示。

仅用于交互模式：pipeline 每生成完一个 block 会调 process_video 存盘，
驱动脚本包一层 ci.process_video，顺带把最后一帧刷到终端——这样
「打一个动作 → 立刻看到世界变了」在终端里成立。
"""
import os
import shutil
import sys

import numpy as np
from PIL import Image

RESET = "\x1b[0m"
HALF_BLOCK = "\u2580"  # ▀


def _fit_cols(frame, cols):
    """按终端高度收窄列数，保证 rows 不超出可视区（少 3 行给提示用）。"""
    h, w = frame.shape[0], frame.shape[1]
    try:
        term_lines = shutil.get_terminal_size().lines
    except Exception:
        return cols
    max_rows = max(4, term_lines - 3)
    want_rows = cols * h / w / 2
    if want_rows <= max_rows:
        return cols
    return max(8, round(max_rows * 2 * w / h))


def _enabled():
    if os.environ.get("MG_FORCE_PREVIEW") == "1":
        return True
    return sys.stdout.isatty() and not os.environ.get("MG_NO_PREVIEW")


def render_frame(frame, cols=96):
    """frame: HxWx3 uint8（或可被 np.asarray 的类数组）。返回 ANSI 字符串。"""
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expect HxWx3, got {arr.shape}")
    h, w, _ = arr.shape
    rows = max(1, round(cols * h / w / 2))
    img = Image.fromarray(arr).resize((cols, rows * 2), Image.BILINEAR)
    small = np.asarray(img)
    lines = []
    for r in range(rows):
        top, bot = small[r * 2], small[r * 2 + 1]
        cells = []
        for c in range(cols):
            t, b = top[c], bot[c]
            cells.append(
                f"\x1b[38;2;{t[0]};{t[1]};{t[2]}m"
                f"\x1b[48;2;{b[0]};{b[1]};{b[2]}m{HALF_BLOCK}"
            )
        lines.append("".join(cells) + RESET)
    return "\n".join(lines)


def render_file(path, cols=96):
    with Image.open(path) as im:
        return render_frame(np.asarray(im.convert("RGB")), cols)


def show(frame, cols=96, out=None):
    if not _enabled():
        return False
    out = out or sys.stdout
    arr = np.asarray(frame)
    cols = _fit_cols(arr, cols)
    out.write("\x1b[2J\x1b[H")  # 清屏，光标回左上——每块刷新同一块区域
    out.write(render_frame(arr, cols) + "\n")
    out.flush()
    return True


def show_file(path, cols=96, out=None):
    if not _enabled():
        return False
    with Image.open(path) as im:
        return show(np.asarray(im.convert("RGB")), cols, out)
