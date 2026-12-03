"""Bench76 动作 → Matrix-Game 2.0 universal 动作条件。

GameWorldScore 的 76 个动作用的是 VPT 六键键盘（forward/back/left/right/
jump/attack）+ 相机。Matrix-Game 2.0 的 universal 动作空间只有 4 键
（configs/distilled_model/universal/config.json 的 action_config：
keyboard_dim_in=4、mouse_dim_in=2），jump/attack 没有通道——这两个动作
本 checkpoint 无法忠实表达，跑榜时只能跳过（见 README「评测」节）。

相机步长与上游 utils/conditions.py 的 Bench_actions_universal 保持一致：
CAM_VALUE = 0.1，camera_l = [0, -0.1]，camera_r = [0, 0.1]。
条件整段恒定（一篇视频一个动作），与 Matrix-Game-1 condtions.py 的
Bench_actions_76 语义一致。
"""

import torch

# 上游 Bench_actions_universal 实际启用的动作子集（back/jump/attack 被注释或无通道）
SUPPORTED_ACTIONS = (
    "forward",
    "left",
    "right",
    "forward_left",
    "forward_right",
    "camera_l",
    "camera_r",
    "forward_camera_l",
    "forward_camera_r",
    "left_camera_l",
    "left_camera_r",
    "right_camera_l",
    "right_camera_r",
)

KEYBOARD_IDX = {"forward": 0, "back": 1, "left": 2, "right": 3}
KEYBOARD_DIM = 4
CAM_VALUE = 0.1


def action_cond(action_name):
    """单个动作步的 (keyboard one-hot[4], mouse[2])。

    Raises:
        ValueError: 动作不在 SUPPORTED_ACTIONS（jump/attack/back 等无通道）。
    """
    if action_name not in SUPPORTED_ACTIONS:
        raise ValueError(
            f"action {action_name!r} is not in the Matrix-Game 2.0 universal "
            f"action space; supported: {list(SUPPORTED_ACTIONS)}"
        )
    keyboard = [0] * KEYBOARD_DIM
    mouse = [0.0, 0.0]
    for button in ("forward", "back", "left", "right"):
        if button in action_name:
            keyboard[KEYBOARD_IDX[button]] = 1
    if "camera_l" in action_name:
        mouse = [0.0, -CAM_VALUE]
    elif "camera_r" in action_name:
        mouse = [0.0, CAM_VALUE]
    return keyboard, mouse


def bench_cond(action_name, num_latent_frames):
    """整段视频的动作条件，长度 1 + 4*(num_latent_frames-1)。

    与 causal_inference.py 的 cond_current 切片约定一致：下标 0 是首帧，
    之后每个 latent 帧 4 个条目。返回 float32 CPU tensor：
    {"keyboard": [N, 4], "mouse": [N, 2]}。
    """
    keyboard, mouse = action_cond(action_name)
    num_entries = 1 + 4 * (num_latent_frames - 1)
    return {
        "keyboard": torch.tensor([keyboard] * num_entries, dtype=torch.float32),
        "mouse": torch.tensor([mouse] * num_entries, dtype=torch.float32),
    }
