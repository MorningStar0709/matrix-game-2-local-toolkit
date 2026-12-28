#!/usr/bin/env python3
"""Generate and independently verify the two Task 2 figures.

Usage:
  python docs/assets/world-models-20261203/figures/generate_figures.py --preview
  python docs/assets/world-models-20261203/figures/generate_figures.py --export
  python docs/assets/world-models-20261203/figures/generate_figures.py --verify

Preview output defaults to ``build/figure-previews`` under the repository root.
Set ``FIGURE_PREVIEW_DIR`` to override it with an absolute or repository-relative
directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import Bbox

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "docs/assets/world-models-20261203"
FIGURES = ROOT / "figures"
SANITIZATION_NOTE = (
    "Absolute source roots in text evidence were replaced with "
    "repository-relative prefixes; binary media and numeric values were "
    "preserved. On 2026-12-28 the two internal provenance identifiers "
    "recorded in this manifest (a private workspace path and a "
    "project-knowledge note ID) were replaced with neutral descriptions. "
    "The only archived file whose bytes were changed in that 2026-12-28 "
    "pass is figures/generate_figures.py, so that regenerating this manifest "
    "cannot revert that disclosure; its bytes and sha256 entry were updated "
    "accordingly, while all other per-file sha256 entries remain unchanged. "
    "One archived evidence file (logs/historical-baseline.json) still "
    "contains an opaque internal project-knowledge note ID; it was left "
    "byte-identical on purpose so that its per-file sha256 entry stays "
    "valid. One archived evidence file (logs/host-immutability.txt) contains "
    "internal task-style sentinel filenames; it was left byte-identical on "
    "purpose so that its per-file sha256 entry stays valid."
)
_preview_dir = Path(os.environ.get("FIGURE_PREVIEW_DIR", "build/figure-previews")).expanduser()
PREVIEWS = _preview_dir if _preview_dir.is_absolute() else REPO / _preview_dir

BLUE = "#0072B2"
ORANGE = "#D55E00"
METRICS = [
    "temporal_consistency",
    "aesthetic_quality",
    "imaging_quality",
    "motion_smoothness",
    "scenario_consistency",
    "action_control keyboard",
    "action_control camera",
]
ARMS = ["base", "merged"]


def setup_style() -> None:
    """Apply the small, self-contained style subset used by these figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "lines.linewidth": 1.2,
            "lines.markersize": 5,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.constrained_layout.use": False,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
        }
    )


def strip_trailing_whitespace(path: Path) -> None:
    """Remove trailing spaces/tabs while preserving SVG XML and line endings."""
    text = path.read_text(encoding="utf-8")
    cleaned = re.sub(r"[ \t]+(?=\r?$)", "", text, flags=re.MULTILINE)
    if cleaned != text:
        path.write_text(cleaned, encoding="utf-8")


def export_figure(
    fig,
    basename: str,
    formats: tuple[str, ...] = ("svg",),
    dpi: int = 300,
    size_inches: tuple[float, float] | None = None,
    tight: bool = False,
) -> list[str]:
    """Export figures without optional helper packages."""
    if size_inches is not None:
        fig.set_size_inches(*size_inches)
    saved: list[str] = []
    for fmt in formats:
        path = Path(f"{basename}.{fmt}")
        path.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {"bbox_inches": "tight"} if tight else {}
        if fmt in {"png", "tiff", "tif"}:
            kwargs["dpi"] = dpi
        if fmt == "svg":
            kwargs["metadata"] = {"Date": None}
        fig.savefig(path, format=fmt, **kwargs)
        if fmt == "svg":
            strip_trailing_whitespace(path)
        saved.append(str(path))
        print(f"[figure] wrote {path}")
    return saved


def render_preview(fig, out_png: str, dpi: int = 150) -> str:
    path = Path(out_png)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=dpi, bbox_inches="tight")
    return str(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_paths() -> list[Path]:
    paths = [
        ROOT / "logs/lora-smoke-train.json",
        ROOT / "logs/lora-control-train.json",
    ]
    for arm in ARMS:
        matches = sorted((ROOT / "eval").glob(f"{arm}-*/*_eval_results.json"))
        if len(matches) != 3:
            raise ValueError(f"Expected 3 evaluation JSON files for {arm}, got {matches}")
        paths.extend(matches)
    return paths


def input_hashes() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha256(path) for path in input_paths()}


def load_data() -> tuple[dict, dict, dict, dict]:
    train = json.loads((ROOT / "logs/lora-smoke-train.json").read_text())
    control = json.loads((ROOT / "logs/lora-control-train.json").read_text())
    for name, data in (("train", train), ("control", control)):
        if data["args"]["steps"] != 40 or [row["step"] for row in data["log"]] != list(range(1, 41)):
            raise ValueError(f"{name} log must contain steps 1-40 exactly once")
    if train["args"]["lr"] != 0.0001 or control["args"]["lr"] != 0.0:
        raise ValueError("Unexpected learning rates in archived logs")

    evaluations = {}
    for arm in ARMS:
        evaluations[arm] = {}
        for path in sorted((ROOT / "eval").glob(f"{arm}-*/*_eval_results.json")):
            evaluations[arm].update(json.loads(path.read_text()))
        expected = set(METRICS[:5]) | {"action_control"}
        if set(evaluations[arm]) != expected:
            raise ValueError(f"Unexpected metric keys for {arm}: {set(evaluations[arm])}")
    return train, control, evaluations["base"], evaluations["merged"]


def loss_means(data: dict) -> tuple[float, float]:
    rows = sorted(data["log"], key=lambda row: row["step"])
    first = sum(row["loss"] for row in rows[:10]) / 10
    last = sum(row["loss"] for row in rows[-10:]) / 10
    return first, last


def metric_deltas(base: dict, merged: dict) -> list[float]:
    deltas = [merged[name][0] - base[name][0] for name in METRICS[:5]]
    base_action = base["action_control"][0]
    merged_action = merged["action_control"][0]
    if len(base_action) != 2 or len(merged_action) != 2:
        raise ValueError("Action control must contain keyboard and camera aggregates")
    # The evaluator stores keyboard precision first and camera precision second.
    deltas.extend(merged_action[i] - base_action[i] for i in range(2))
    return deltas


def draw_loss(train: dict, control: dict):
    setup_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.17, top=0.76)
    for data, label, color, marker, linestyle in (
        (train, "Train (lr=1e-4)", BLUE, "o", "-"),
        (control, "Control (lr=0)", ORANGE, "s", "--"),
    ):
        rows = sorted(data["log"], key=lambda row: row["step"])
        ax.plot(
            [row["step"] for row in rows],
            [row["loss"] for row in rows],
            label=label,
            color=color,
            marker=marker,
            markersize=3.2,
            linewidth=0.9,
            linestyle=linestyle,
        )
    train_first, train_last = loss_means(train)
    control_first, control_last = loss_means(control)
    ax.text(
        0.02,
        0.97,
        "Mean loss (steps 1-10 → 31-40)\n"
        f"Train:    {train_first:.4f} → {train_last:.4f}\n"
        f"Control: {control_first:.4f} → {control_last:.4f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        linespacing=1.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB", "linewidth": 0.6},
    )
    ax.set(xlabel="Training step", ylabel="Loss", xlim=(0.5, 40.5), ylim=(0.0, 0.30))
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        frameon=False,
        borderaxespad=0.0,
        columnspacing=2.0,
        handlelength=2.4,
    )
    return fig


def draw_metrics(deltas: list[float]):
    setup_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.96, bottom=0.23)
    positions = list(range(len(METRICS) - 1, -1, -1))
    ax.axvline(0, color="#333333", linewidth=1.4, zorder=1)
    for y, name, delta in zip(positions, METRICS, deltas):
        positive = delta > 0
        ax.scatter(
            delta,
            y,
            marker="o" if positive else "s",
            s=52,
            color=BLUE if positive else ORANGE,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        ax.annotate(
            f"{delta:+.4f}",
            (delta, y),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9,
        )
    ax.set_yticks(positions, labels=METRICS)
    ax.set_xlim(-0.0006, 0.0026)
    ax.set_xticks([-0.0005, 0.0, 0.0005, 0.0010, 0.0015, 0.0020, 0.0025])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_ylim(-0.65, 6.65)
    ax.set_xlabel("Merged - base (aggregate score difference)")
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.text(
        0.02,
        0.035,
        "Single subset aggregate difference; not a confidence interval.",
        fontsize=9,
        ha="left",
        va="bottom",
    )
    return fig


def verify_loss_layout(fig) -> None:
    """Reject any legend collision with data markers, including step 38."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    legend_bb = ax.get_legend().get_window_extent(renderer)
    for line in ax.lines:
        radius = line.get_markersize() * fig.dpi / 72 / 2 + 1
        for step, loss in line.get_xydata():
            x, y = ax.transData.transform((step, loss))
            marker_bb = Bbox.from_bounds(x - radius, y - radius, 2 * radius, 2 * radius)
            if legend_bb.overlaps(marker_bb):
                raise AssertionError(
                    f"Legend overlaps {line.get_label()} marker at step {int(step)}"
                )
    if legend_bb.y0 < ax.bbox.y1:
        raise AssertionError("Loss legend is not fully outside the axes data area")
    print("[layout] loss legend is outside axes and clear of all 80 data markers: PASS")


def qa(fig, name: str) -> None:
    preview = PREVIEWS / f"{name}.png"
    render_preview(fig, str(preview), dpi=150)
    print(f"[preview] {preview}")
    if name == "lora-loss":
        verify_loss_layout(fig)


def make_figures():
    train, control, base, merged = load_data()
    return (
        draw_loss(train, control),
        draw_metrics(metric_deltas(base, merged)),
        train,
        control,
        base,
        merged,
    )


def update_manifest() -> None:
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["files"]
    if len(entries) != 34:
        raise ValueError(f"Expected 34 manifest entries, got {len(entries)}")
    for entry in entries:
        path = ROOT / entry["archived_path"]
        entry["bytes"] = path.stat().st_size
        entry["sha256"] = sha256(path)
    manifest["asset_root"] = "docs/assets/world-models-20261203"
    manifest["sanitization"] = {
        "applied": True,
        "note": SANITIZATION_NOTE,
    }
    manifest["updated_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    checksum = sha256(manifest_path)
    (ROOT / "manifest.sha256").write_text(f"{checksum}  manifest.json\n")
    print(f"[manifest] {len(entries)} files; manifest sha256={checksum}")


def svg_texts(path: Path) -> tuple[str, ET.Element]:
    if not path.exists():
        raise FileNotFoundError(path)
    tree = ET.parse(path)
    root = tree.getroot()
    if not root.tag.endswith("svg"):
        raise ValueError(f"Not an SVG root: {path}")
    width = float(root.attrib["width"].removesuffix("pt"))
    height = float(root.attrib["height"].removesuffix("pt"))
    expected = (518.4, 259.2) if path.stem == "lora-loss" else (518.4, 302.4)
    if abs(width - expected[0]) > 0.01 or abs(height - expected[1]) > 0.01:
        raise ValueError(f"Unexpected SVG dimensions for {path}: {width} x {height} pt")
    for element in root.iter():
        for key, value in element.attrib.items():
            if key.endswith("href") and value and not value.startswith("#"):
                raise ValueError(f"External SVG link in {path}: {value}")
        if element.tag.endswith("image"):
            raise ValueError(f"Unexpected embedded raster image in {path}")
    texts = ["".join(element.itertext()) for element in root.iter() if element.tag.endswith("text")]
    for element in root.iter():
        if not element.tag.endswith("text"):
            continue
        match = re.search(r"font-size:\s*([0-9.]+)px", element.attrib.get("style", ""))
        if not match or float(match.group(1)) < 8:
            raise ValueError(f"SVG text smaller than 8 px in {path}: {element.text!r}")
    return "\n".join(texts), root


def count_filled_markers(root: ET.Element, color: str) -> int:
    parents = {child: parent for parent in root.iter() for child in parent}
    count = 0
    for element in root.iter():
        if not element.tag.endswith("use") or f"fill: {color.lower()};" not in element.attrib.get("style", ""):
            continue
        ancestor = element
        in_legend = False
        while ancestor in parents:
            ancestor = parents[ancestor]
            if ancestor.attrib.get("id", "").startswith("legend_"):
                in_legend = True
                break
        if not in_legend:
            count += 1
    return count


def verify(before: dict[str, str]) -> None:
    train, control, base, merged = load_data()
    means = {"Train": loss_means(train), "Control": loss_means(control)}
    deltas = metric_deltas(base, merged)
    for name, (first, last) in means.items():
        print(f"[loss] {name}: first10={first:.12f} last10={last:.12f} label={first:.4f} → {last:.4f}")
    for name, delta in zip(METRICS, deltas):
        print(f"[delta] {name}: base/merged difference={delta:+.12f} label={delta:+.4f}")
    print(f"[delta] max_abs={max(map(abs, deltas)):.12f} label={max(map(abs, deltas)):.4f}")

    loss_text, loss_root = svg_texts(FIGURES / "lora-loss.svg")
    metric_text, metric_root = svg_texts(FIGURES / "metric-delta.svg")
    marker_counts = {
        "loss train": count_filled_markers(loss_root, BLUE),
        "loss control": count_filled_markers(loss_root, ORANGE),
        "metric positive": count_filled_markers(metric_root, BLUE),
        "metric negative": count_filled_markers(metric_root, ORANGE),
    }
    expected_counts = {"loss train": 40, "loss control": 40, "metric positive": 6, "metric negative": 1}
    if marker_counts != expected_counts:
        raise AssertionError(f"Unexpected SVG marker counts: {marker_counts}")
    print(f"[svg] marker counts (40+40 loss, 6+1 metric): {marker_counts}")
    for name, (first, last) in means.items():
        expected = f"{name}:    {first:.4f} → {last:.4f}" if name == "Train" else f"{name}: {first:.4f} → {last:.4f}"
        if expected not in loss_text:
            raise AssertionError(f"Missing loss label in SVG: {expected!r}")
    for label in ("Train (lr=1e-4)", "Control (lr=0)", "Mean loss (steps 1-10 → 31-40)"):
        if label not in loss_text:
            raise AssertionError(f"Missing loss text in SVG: {label!r}")
    for name, delta in zip(METRICS, deltas):
        if name not in metric_text or f"{delta:+.4f}" not in metric_text:
            raise AssertionError(f"Missing metric label in SVG: {name} {delta:+.4f}")
    if "Single subset aggregate difference; not a confidence interval." not in metric_text:
        raise AssertionError("Missing single-subset/non-CI caption")
    print("[svg] XML parse, exact dimensions, local-only links, and all numeric labels: PASS")

    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    by_path = {entry["archived_path"]: entry for entry in manifest["files"]}
    for name in ("lora-loss.svg", "metric-delta.svg"):
        entry = by_path[f"figures/{name}"]
        path = FIGURES / name
        if entry["bytes"] != path.stat().st_size or entry["sha256"] != sha256(path):
            raise AssertionError(f"Manifest entry does not match {path}")
        print(f"[manifest] figures/{name}: bytes={entry['bytes']} sha256={entry['sha256']}")
    checksum_line = (ROOT / "manifest.sha256").read_text().strip()
    expected_checksum = f"{sha256(manifest_path)}  manifest.json"
    if checksum_line != expected_checksum:
        raise AssertionError("manifest.sha256 does not match manifest.json")
    print(f"[manifest] checksum line: {checksum_line}")

    after = input_hashes()
    if before != after:
        changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
        raise AssertionError(f"Read-only inputs changed: {changed}")
    print(f"[inputs] {len(after)} archived JSON inputs unchanged: PASS")
    print("[verify] ALL CHECKS PASS")


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true")
    group.add_argument("--export", action="store_true")
    group.add_argument("--export-loss", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    before = input_hashes()
    if args.verify:
        verify(before)
        return 0

    loss_fig, metric_fig, *_ = make_figures()
    qa(loss_fig, "lora-loss")
    if args.export_loss:
        export_figure(
            loss_fig,
            str(FIGURES / "lora-loss"),
            formats=("svg",),
            size_inches=(7.2, 3.6),
            dpi=300,
            tight=False,
        )
        update_manifest()
        verify(before)
        plt.close("all")
        return 0
    qa(metric_fig, "metric-delta")
    if args.export:
        for fig, name, size in (
            (loss_fig, "lora-loss", (7.2, 3.6)),
            (metric_fig, "metric-delta", (7.2, 4.2)),
        ):
            export_figure(
                fig,
                str(FIGURES / name),
                formats=("svg",),
                size_inches=size,
                dpi=300,
                tight=False,
            )
        update_manifest()
        verify(before)
    plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
