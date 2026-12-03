"""交互动作输入解析：把一行人类输入变成 Matrix-Game 的条件向量。

协议（与上游 pipeline/causal_inference.py:get_current_action 的 universal 模式对齐）：
- keyboard 4 维：w=forward, s=back, a=left, d=right, q=none（可组合，one-hot 相或）
- mouse 2 维：i=camup, k=camdown, j=camleft, l=camright, u=none，步长 0.1（可组合，相加）
- 空行返回 None，表示「保持上一动作」
"""
import re

CAMERA_VALUE = 0.1

_KEYBOARD_TOKENS = {
    "w": [1, 0, 0, 0], "s": [0, 1, 0, 0], "a": [0, 0, 1, 0], "d": [0, 0, 0, 1],
    "q": [0, 0, 0, 0],
    "forward": [1, 0, 0, 0], "back": [0, 1, 0, 0],
    "left": [0, 0, 1, 0], "right": [0, 0, 0, 1], "none": [0, 0, 0, 0],
}
_CAMERA_TOKENS = {
    "i": [CAMERA_VALUE, 0], "k": [-CAMERA_VALUE, 0],
    "j": [0, -CAMERA_VALUE], "l": [0, CAMERA_VALUE], "u": [0, 0],
    "camup": [CAMERA_VALUE, 0], "camdown": [-CAMERA_VALUE, 0],
    "camleft": [0, -CAMERA_VALUE], "camright": [0, CAMERA_VALUE], "camnone": [0, 0],
}

_SPLIT = re.compile(r"[\s,;+]+")


def parse_action_line(line: str):
    """解析一行动作输入。

    返回 {"keyboard": [4 个 0/1], "mouse": [2 个 float]}；空行返回 None（保持上一动作）。
    非法 token 抛 ValueError，消息带合法 token 列表。
    """
    tokens = [t for t in _SPLIT.split(line.strip().lower()) if t]
    if not tokens:
        return None
    keyboard = [0, 0, 0, 0]
    mouse = [0.0, 0.0]
    for tok in tokens:
        if tok in _KEYBOARD_TOKENS:
            k = _KEYBOARD_TOKENS[tok]
            keyboard = [a or b for a, b in zip(keyboard, k)]
        elif tok in _CAMERA_TOKENS:
            m = _CAMERA_TOKENS[tok]
            mouse = [a + b for a, b in zip(mouse, m)]
        else:
            raise ValueError(
                f"unknown action token '{tok}'; "
                f"keyboard: {sorted(set(_KEYBOARD_TOKENS))}, "
                f"camera: {sorted(set(_CAMERA_TOKENS))}"
            )
    return {"keyboard": keyboard, "mouse": mouse}
