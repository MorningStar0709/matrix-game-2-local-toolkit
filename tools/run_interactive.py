#!/usr/bin/env python
"""Matrix-Game 2.0 交互入口：逐 block 喂键鼠动作，边生成边落盘。

用法（CWD 任意，脚本自行 chdir 到 upstream/Matrix-Game-2，因为 configs/ 与 assets/ 是相对路径）：

  # 交互模式：每块一行动作，空行重复上一动作，stop 结束
  .venv/bin/python tools/run_interactive.py --image <png> --frames 12

  # 脚本化模式（冒烟/自动化）：动作序列分号分隔，耗尽后循环
  .venv/bin/python tools/run_interactive.py --frames 12 --scripted "w l;w;a j"

  # 评测生成模式：对每个 (init 图 × 动作) 产出一段恒定动作视频，
  # 命名 {index}_{action}.mp4 喂给 GameWorldScore
  .venv/bin/python tools/run_interactive.py --bench --bench-scenes beach --bench-limit 4

动作协议（每块一行，token 以空白/逗号/加号分隔）：
  键盘 w=前进 s=后退 a=左 d=右 q=不动（可组合，one-hot 相或）
  相机 i=抬头 k=低头 j=左转 l=右转 u=不动（步长 0.1，可组合相加）
产物：outputs/{图片名}_current.mp4（每块刷新）、{图片名}.mp4（整段）、{图片名}_icon.mp4（带键鼠图标）。
"""
import argparse
import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS_DIR)
UPSTREAM = os.path.join(os.environ.get("WORLDLAB_UPSTREAM", os.path.join(ROOT, "upstream")), "Matrix-Game-2")

sys.path.insert(0, TOOLS_DIR)
import preview_terminal  # noqa: E402

DEFAULT_IMAGE = os.path.join(UPSTREAM, "demo_images", "universal", "0000.png")
DEFAULT_CKPT = os.path.join(ROOT, "models", "Matrix-Game-2.0",
                            "base_distilled_model", "base_distill.safetensors")
DEFAULT_PRETRAINED = os.path.join(ROOT, "models", "Matrix-Game-2.0")
BENCH_IMAGES = os.path.join(os.environ.get("WORLDLAB_UPSTREAM", os.path.join(ROOT, "upstream")), "Matrix-Game-1", "GameWorldScore",
                            "asset", "init_image")

_STOP_WORDS = ("stop", "quit", "exit")
_IDLE = {"keyboard": [0, 0, 0, 0], "mouse": [0.0, 0.0]}


class ActionSource:
    """逐 block 提供动作。scripted 模式按序发、耗尽循环；stdin 模式读单行。

    reader 可注入（测试用）；EOF 视为 stop。非法/空行保持上一动作。
    """

    def __init__(self, scripted=None, reader=None):
        self.scripted = [s for s in scripted.split(";") if s.strip()] if scripted else None
        self._reader = reader if reader is not None else input
        self._i = 0
        self.last = dict(_IDLE)
        self.stop = False

    def describe(self):
        k = self.last["keyboard"]
        m = self.last["mouse"]
        keys = [n for n, v in zip("wsad", k) if v]
        cams = [n for n, v in zip("ikjl", m) if v > 0] + \
               [n.upper() for n, v in zip("ikjl", m) if v < 0]
        return " ".join(keys + cams) or "待机"

    def next_action(self):
        if self.scripted is not None:
            line = self.scripted[self._i % len(self.scripted)]
            self._i += 1
            print(f"[scripted {self._i}/{len(self.scripted)}] {line}", flush=True)
        else:
            try:
                line = self._reader(f"[{self.describe()}] 动作 (w/s/a/d/q i/k/j/l/u；空行重复；stop 结束)> ")
            except EOFError:
                line = "stop"
        line = line.strip().lower()
        if line in _STOP_WORDS:
            self.stop = True
            print("[stop] 本块后结束", flush=True)
            return dict(self.last)
        try:
            from action_input import parse_action_line
            parsed = parse_action_line(line)
        except ValueError as e:
            print(f"[warn] {e}；保持上一动作", flush=True)
            parsed = None
        if parsed is None:
            parsed = dict(self.last)
        self.last = parsed
        return parsed


class ConstantSource:
    """整个视频只发一个动作（benchmark 协议：一段视频一个恒定动作）。"""

    def __init__(self, action):
        # action: {"keyboard": [4], "mouse": [2]}（bench_actions.action_cond 的输出）
        self.action = action
        self.last = action
        self.stop = False

    def describe(self):
        return "恒定动作（bench）"

    def next_action(self):
        return self.action


def setup_pipeline(args):
    """chdir + import + monkeypatch，返回 (pipeline, mode, state, src)。

    state["image"] 是当前输入图（ist.input 每次调用都读它，可逐视频换）；
    src 是动作源，bench 模式换成 ConstantSource / 固定长度 ActionSource。
    权重只加载一次，循环调用 generate_videos 时 pipeline.inference 会
    自行重置 kv cache（causal_inference.py:481），可安全复用。
    """
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    os.chdir(UPSTREAM)  # configs/ 与 assets/images/mouse.png 均为相对路径
    sys.path.insert(0, UPSTREAM)
    sys.path.insert(0, TOOLS_DIR)

    import torch  # noqa: E402
    import inference_streaming as ist  # noqa: E402
    import pipeline.causal_inference as ci  # noqa: E402

    if args.no_preview:
        os.environ["MG_NO_PREVIEW"] = "1"
    src = ActionSource(args.scripted)
    holder = [src]  # bench 模式逐视频换动作源，闭包读 holder[0]
    state = {"image": args.image}

    if src.scripted is None and not args.bench:
        print("操作：w 前进 s 后退 a 左移 d 右移 | i/k 抬头/低头 j/l 左转/右转 | "
              "组合如「w l」| 空行重复上一动作 | stop 结束", flush=True)
        preview_terminal.show_file(args.image)

    # pipeline 每块生成完会调 process_video 存 {name}_current.mp4；
    # 包一层，顺路把最后一帧刷进终端——打一个动作立刻看到世界变化。
    _orig_process_video = ci.process_video

    def _preview_process_video(video, *a, **k):
        result = _orig_process_video(video, *a, **k)
        try:
            preview_terminal.show(video[-1])
        except Exception as e:  # 预览失败不该打断生成
            print(f"[preview skipped] {e}", flush=True)
        return result

    ci.process_video = _preview_process_video

    def fake_get_current_action(mode="universal"):
        act = holder[0].next_action()
        return {
            "mouse": torch.tensor(act["mouse"], dtype=torch.bfloat16).cuda(),
            "keyboard": torch.tensor(act["keyboard"], dtype=torch.bfloat16).cuda(),
        }

    # get_current_action 是模块级函数，推理循环每块调用一次；input 只被
    # "Continue?" 提示用到。两者都在 pipeline.causal_inference 命名空间，
    # 模块级赋值即可遮蔽 builtins（Python 先查模块全局）。
    ci.get_current_action = fake_get_current_action
    ci.input = lambda prompt="": "n" if holder[0].stop else ""

    # inference_streaming.input 只被「图片路径」提示用到一次（每段视频一次）
    ist.input = lambda prompt="": state["image"]

    # MG_PROFILE=1：用 torch.profiler 记录第 2、3 块的算子级耗时
    # （实验仪表，不进补丁集；块 1 跳过——含 VAE 编译/时钟爬坡，读数被污染）。
    # 挂点复用已有的 monkeypatch 位置：get_current_action = 每块起点，
    # process_video = 每块终点（4 次 DiT 前向 + VAE 解码之后）。
    if os.environ.get("MG_PROFILE"):
        import time

        import torch.profiler as tp

        _state = {"block": 0, "t0": None, "prof": None}

        def _profiled_get_current_action(mode="universal"):
            _state["block"] += 1
            _state["t0"] = time.monotonic()
            if _state["block"] >= 2:
                _state["prof"] = tp.profile(
                    activities=[tp.ProfilerActivity.CPU, tp.ProfilerActivity.CUDA])
                _state["prof"].__enter__()
            return fake_get_current_action(mode=mode)

        ci.get_current_action = _profiled_get_current_action

        def _profiled_process_video(video, *a, **k):
            wall = (time.monotonic() - _state["t0"]) * 1000 if _state["t0"] else -1
            try:
                result = _orig_process_video(video, *a, **k)
            finally:
                if _state["prof"] is not None:
                    _state["prof"].__exit__(None, None, None)
                    print(f"[profile] block {_state['block']} 墙钟 {wall:.0f}ms",
                          flush=True)
                    print(_state["prof"].key_averages().table(
                        sort_by="cuda_time_total", row_limit=12), flush=True)
                    _state["prof"] = None
            try:
                preview_terminal.show(video[-1])
            except Exception as e:  # 预览失败不该打断生成
                print(f"[preview skipped] {e}", flush=True)
            return result

        ci.process_video = _profiled_process_video

    ist_args = argparse.Namespace(
        config_path="configs/inference_yaml/inference_universal.yaml",
        checkpoint_path=args.checkpoint,
        output_folder=os.path.join(ROOT, "outputs"),
        max_num_output_frames=args.frames,
        seed=args.seed,
        pretrained_model_path=args.pretrained,
    )
    pipeline = ist.InteractiveGameInference(ist_args)
    mode = pipeline.config.pop("mode")
    return pipeline, mode, state, holder


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default=DEFAULT_IMAGE, help="输入图片路径")
    ap.add_argument("--frames", type=int, default=12,
                    help="latent 帧数，3 的倍数（每块 3 latent 帧 = 12 真实帧）")
    ap.add_argument("--scripted", default=None,
                    help='分号分隔的动作序列，如 "w l;w;a j"，耗尽后循环')
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--pretrained", default=DEFAULT_PRETRAINED,
                    help="VAE/CLIP 目录（Matrix-Game-2.0 仓库根目录）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None,
                    help="给本轮产物加后缀（A/B 对照用）：outputs/0000.png-<tag>.mp4")
    ap.add_argument("--no-preview", action="store_true",
                    help="不在终端里刷帧（默认刷；自动检测非 tty 时也不刷）")
    # ---- 评测生成模式（GameWorldScore） ----
    ap.add_argument("--bench", action="store_true",
                    help="benchmark 生成模式：逐 (init 图 × 动作) 产出恒定动作视频")
    ap.add_argument("--bench-images", default=BENCH_IMAGES,
                    help="init 图根目录（下面按场景分子目录，每个场景 00-03.png）")
    ap.add_argument("--bench-scenes", default=None,
                    help="逗号分隔场景子集，默认 8 个全跑")
    ap.add_argument("--bench-actions", default=None,
                    help="逗号分隔动作子集，默认 13 个 universal 动作")
    ap.add_argument("--bench-mirror", type=int, default=0,
                    help="额外生成 N 组对称动作序列（scenario_consistency 用）")
    ap.add_argument("--bench-out", default=None,
                    help="视频输出目录，默认 outputs/bench-<tag 或 base>")
    ap.add_argument("--bench-limit", type=int, default=0,
                    help="最多生成多少段（0=不限；冒烟用）")
    args = ap.parse_args()
    if args.frames % 3 != 0:
        ap.error("--frames 必须是 3 的倍数（num_frame_per_block=3）")
    # 所有路径参数一律先转成绝对路径：setup_pipeline 里会 os.chdir(UPSTREAM)，
    # 之后任何相对路径都会解析到 upstream/Matrix-Game-2 下（A/B 第一轮两个 run
    # 就是这么 FileNotFoundError 的，bench 输出目录也曾因此落进 upstream）。
    for attr in ("image", "checkpoint", "pretrained", "bench_images", "bench_out"):
        val = getattr(args, attr, None)
        if val and not os.path.isabs(val):
            setattr(args, attr, os.path.abspath(val))
    if args.bench_out is None:
        args.bench_out = os.path.join(ROOT, "outputs",
                                      "bench-" + (args.tag or os.path.basename(args.checkpoint)))

    pipeline, mode, state, holder = setup_pipeline(args)
    if args.bench:
        run_bench(args, pipeline, mode, state, holder)
    else:
        run_interactive(args, pipeline, mode, state, holder)


def run_interactive(args, pipeline, mode, state, holder):
    state["image"] = args.image
    pipeline.generate_videos(mode)
    stem = os.path.basename(args.image)
    if args.tag:
        for suffix in (".mp4", "_current.mp4", "_icon.mp4"):
            src_p = os.path.join(ROOT, "outputs", stem + suffix)
            dst = os.path.join(ROOT, "outputs", f"{stem}-{args.tag}{suffix}")
            if os.path.exists(src_p):
                os.replace(src_p, dst)
                print(f"[tag] {os.path.basename(dst)}", flush=True)
    print(f"[done] outputs/{stem}{'-' + args.tag if args.tag else ''}*.mp4", flush=True)


# scenario_consistency 的 8 组对称序列：seq = [A, B, B, A]，B 是 A 的逆向动作。
# 视频因此时间对称，评分代码把第 i 帧与倒数第 i+1 帧配对（2n+1 帧）。
MIRROR_SEQUENCES = (
    "w;s;s;w",
    "s;w;w;s",
    "a;d;d;a",
    "d;a;a;d",
    "l;r;r;l",
    "r;l;l;r",
    "w l;s r;s r;w l",
    "a l;d r;d r;a l",
)


def _bench_items(args):
    """(index, 名字, 动作源) 列表。index = 动作序号*32 + 图序号（官方协议：
    同一动作的 32 张 init 图连续编号）。"""
    import bench_actions

    scenes = (args.bench_scenes.split(",") if args.bench_scenes
              else sorted(os.listdir(args.bench_images)))
    images = []
    for scene in scenes:
        scene_dir = os.path.join(args.bench_images, scene)
        scene_images = [os.path.join(scene_dir, f) for f in sorted(os.listdir(scene_dir))
                        if f.endswith(".png") and os.path.isfile(os.path.join(scene_dir, f))]
        if not scene_images:
            raise SystemExit(f"no init PNGs for requested scene: {scene}")
        images += scene_images
    if not images:
        raise SystemExit(f"no init images under {args.bench_images} (scenes={scenes})")

    actions = (args.bench_actions.split(",") if args.bench_actions
               else list(bench_actions.SUPPORTED_ACTIONS))
    for a in actions:
        if a not in bench_actions.SUPPORTED_ACTIONS:
            raise SystemExit(f"unsupported bench action {a!r}; "
                             f"choose from {list(bench_actions.SUPPORTED_ACTIONS)}")

    num_blocks = args.frames // 3
    items = []
    for a_idx, action in enumerate(actions):
        for i_idx, img in enumerate(images):
            items.append((a_idx * 32 + i_idx, action,
                          ConstantSource(dict(zip(("keyboard", "mouse"),
                                                  bench_actions.action_cond(action)))), img))
    for m_idx in range(args.bench_mirror):
        seq = MIRROR_SEQUENCES[m_idx % len(MIRROR_SEQUENCES)].split(";")
        if len(seq) != num_blocks:
            raise SystemExit(f"mirror {m_idx} 需要 {num_blocks} 步（frames={args.frames}），"
                             f"序列只有 {len(seq)} 步")
        for i_idx, img in enumerate(images):
            items.append((m_idx * 32 + i_idx, f"Mirror_{m_idx}",
                          ActionSource(scripted=";".join(seq)), img))
    return items


def run_bench(args, pipeline, mode, state, holder):
    """评测生成：逐 (init 图 × 动作) 跑一段恒定动作视频，落成 {index}_{action}.mp4。

    generate_videos 每段视频只问一次图片路径（ist.input 读 state["image"]），
    产物名固定为 {图片名}.mp4，所以先把整段跑进 outputs/bench-work/ 再改名。
    """
    items = _bench_items(args)
    if args.bench_limit:
        items = items[:args.bench_limit]
    out_dir = args.bench_out or os.path.join(
        ROOT, "outputs", "bench-" + (args.tag or os.path.basename(args.checkpoint)))
    work_dir = os.path.join(ROOT, "outputs", "bench-work")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    print(f"[bench] {len(items)} 段视频 → {out_dir}", flush=True)

    import inference_streaming as ist  # noqa: E402（已 chdir/import 过）

    for n, (index, name, action_src, img) in enumerate(items, 1):
        state["image"] = img
        holder[0] = action_src
        ist.set_seed(args.seed)  # 同 seed 同噪声明，base/merged 才能逐帧对表
        stem = os.path.basename(img)
        produced = os.path.join(ROOT, "outputs", stem + ".mp4")
        if os.path.lexists(produced):
            os.remove(produced)
        pipeline.generate_videos(mode)
        target = os.path.join(out_dir, f"{index:04d}_{name}.mp4")
        if not os.path.isfile(produced):
            print(f"[bench {n}/{len(items)}] MISSING {produced}", flush=True)
            raise SystemExit(
                f"benchmark generation incomplete: expected MP4 not produced: {target}")
        os.replace(produced, target)
        for junk in (stem + "_current.mp4", stem + "_icon.mp4"):
            p = os.path.join(ROOT, "outputs", junk)
            if os.path.exists(p):
                os.remove(p)
        print(f"[bench {n}/{len(items)}] {os.path.basename(target)}", flush=True)
    print(f"[bench done] {len(items)} 段 → {out_dir}", flush=True)


if __name__ == "__main__":
    main()
