"""Render the presentation figures and their underlying CSV tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "cs302"})


ROOT = Path(__file__).resolve().parents[1]
NAVY = "#14273C"
TEAL = "#087E82"
BLUE = "#38699D"
ORANGE = "#CB682E"
GRAY = "#667687"
LIGHT = "#E2E8EE"
THRESHOLDS = np.array([1, 2, 4, 8, 16])

ABLATIONS = (
    ("CoTracker3 · threshold 0.60", "selective-recovery-check", "cotracker3"),
    ("DINOv2 · single candidate", "recovery-check", "dino_recovery"),
    ("SAM · visibility check", "sam-recovery-check", "sam_recovery"),
    ("DINOv2 · full-image candidates", "multi-recovery-check", "global_multi"),
    ("SAM · restricted candidates", "multi-recovery-check", "sam_multi"),
    ("SAM · restricted candidates, tuned acceptance", "multi-recovery-check", "sam_multi_calibrated"),
    ("Previous recovery · threshold 0.75", "verified-recovery-check", "sam_dino_selective"),
    ("Recovery without later confirmation · 0.75", "verified-recovery-check", "without_later_confirmation"),
    ("CoTracker3 · threshold 0.75", "verified-recovery-check", "cotracker3_threshold_075"),
    ("Final verified recovery · threshold 0.75", "verified-recovery-check", "sam_dino_verified"),
)


def read(path):
    return json.loads(path.read_text())


def save(fig, output, name):
    options = dict(dpi=210, facecolor="white", bbox_inches="tight", pad_inches=.2)
    fig.savefig(output / f"{name}.png", **options)
    svg_path = output / f"{name}.svg"
    fig.savefig(svg_path, metadata={"Date": None}, **options)
    svg = svg_path.read_text(encoding="utf-8")
    svg_path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(LIGHT)
    axis.tick_params(length=0, pad=7)
    axis.set_axisbelow(True)


def pipeline(output, name, title, subtitle, steps):
    width = len(steps) * 2.6
    fig, ax = plt.subplots(figsize=(width, 2.75))
    ax.set(xlim=(0, width), ylim=(.47, 3.15))
    ax.axis("off")
    ax.text(.12, 2.96, title, fontsize=25, weight="bold", color=NAVY)
    ax.text(.12, 2.59, subtitle, color=GRAY, fontsize=12)
    for i, (title, description) in enumerate(steps):
        x = .12 + 2.62 * i
        color = TEAL if i == len(steps) - 1 else NAVY
        ax.add_patch(FancyBboxPatch((x, .68), 2.22, 1.52, boxstyle="round,pad=.06,rounding_size=.10",
                                    linewidth=0, facecolor=color))
        ax.text(x + .13, 1.76, title, color="white", weight="bold", fontsize=11.5)
        ax.text(x + .13, 1.48, description, color="#EDF5F7", fontsize=10, va="top", linespacing=1.32)
        if i < len(steps) - 1:
            ax.annotate("", (x + 2.51, 1.44), (x + 2.31, 1.44),
                        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.6})
    save(fig, output, name)


def ablation_chart(results, output, csv_dir):
    data = [(label, read(results / f"{name}.json")[key]["mean"]) for label, name, key in ABLATIONS]
    vals = np.array([metrics["aj"] for _, metrics in data])
    fig, ax = plt.subplots(figsize=(12, 6.6), layout="constrained")
    positions = np.arange(len(data))[::-1]
    colors = [GRAY] * (len(data) - 2) + [BLUE, TEAL]
    for y, value, color in zip(positions, vals, colors):
        ax.hlines(y, 60.5, value, color=LIGHT, linewidth=3, zorder=1)
        ax.scatter(value, y, s=80, color=color, edgecolor="white", zorder=3)
        ax.text(value + .075, y, f"{value:.3f}", va="center", color=color, fontsize=10)
    ax.axvline(vals[-2], color=BLUE, alpha=.6, linestyle="--", linewidth=1)
    ax.set_yticks(positions, [label for label, _ in data])
    ax.set_xlim(60.4, 65.3)
    ax.set_xlabel("Average Jaccard (%)")
    ax.set_title("Recovery ablations on the same 20 videos", loc="left", weight="bold", fontsize=21, pad=17)
    ax.grid(axis="x", color=LIGHT, linewidth=.7)
    style_axis(ax)
    save(fig, output, "aj-ablation")
    write_csv(csv_dir / "aj-ablation.csv", ("method", "aj_pct", "d_avg_pct", "oa_pct", "reappearance_d_avg_pct"),
              [(name, mean["aj"], mean["d_avg"], mean["oa"], mean["reappearance_d_avg"]) for name, mean in data])


def metric_curve(report, method, prefix):
    return 100 * np.array([np.mean([row[f"{prefix}_{k}"] for row in report[method]["clips"]])
                           for k in THRESHOLDS])


def tolerance_curves(report, output, csv_dir):
    base = "cotracker3_online"
    final = "dino_and_sam"
    labels = {base: "CoTracker3", final: "Consensus with image evidence"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained",
                             gridspec_kw={"height_ratios": [2.2, 1]})
    fig.suptitle("Performance across pixel tolerances", fontsize=23, weight="bold", x=.03, ha="left")
    data = {}
    for i, (prefix, title) in enumerate((("jac", "Jaccard"), ("d", "Visible-point position accuracy"))):
        axis, delta_axis = axes[:, i]
        for method, color, marker, line, size, face in (
            (final, TEAL, "s", "-", 5, TEAL),
            (base, BLUE, "o", "--", 8, "none"),
        ):
            data[prefix, method] = metric_curve(report, method, prefix)
            axis.plot(THRESHOLDS, data[prefix, method], color=color, marker=marker, linestyle=line, lw=2,
                      label=labels[method], markersize=size, markerfacecolor=face)
        axis.set(title=title, ylabel="Score (%)", ylim=(0, 100))
        handles, legend_labels = axis.get_legend_handles_labels()
        axis.legend(handles[::-1], legend_labels[::-1], loc="lower right", frameon=False, fontsize=9)
        delta = data[prefix, final] - data[prefix, base]
        delta_axis.axhline(0, color=GRAY, lw=1)
        delta_axis.plot(THRESHOLDS, delta, marker="o", color=TEAL, lw=2, markersize=5)
        extent = max(.1, np.max(np.abs(delta)) * 1.35)
        delta_axis.set(ylim=(-extent, extent), ylabel="Change (points)", xlabel="Tolerance (pixels at 256 × 256)")
        for panel in (axis, delta_axis):
            panel.set_xscale("log", base=2)
            panel.set_xticks(THRESHOLDS, THRESHOLDS)
            panel.grid(axis="y", color=LIGHT, lw=.7)
            style_axis(panel)
    save(fig, output, "tolerance-curves")
    fields = ("threshold_pixels", "base_jaccard_pct", "final_jaccard_pct", "base_position_pct", "final_position_pct")
    write_csv(csv_dir / "tolerance-curves.csv", fields,
              zip(THRESHOLDS, data["jac", base], data["jac", final], data["d", base], data["d", final]))


def paired_chart(report, output, csv_dir):
    base = {row["clip"]: row["aj"] * 100 for row in report["cotracker3_online"]["clips"]}
    final = {row["clip"]: row["aj"] * 100 for row in report["dino_and_sam"]["clips"]}
    pairs = sorted([(name, base[name], final[name], final[name] - base[name]) for name in base], key=lambda item: item[3])
    delta = np.array([row[3] for row in pairs])
    positions = np.arange(1, len(pairs) + 1)
    positive, negative = delta > 1e-8, delta < -1e-8
    fig, ax = plt.subplots(figsize=(11.8, 5.3), layout="constrained")
    ax.axhline(0, color=GRAY, lw=1)
    ax.bar(positions, delta, color=np.where(positive, TEAL, ORANGE), width=.65, zorder=2)
    tied = ~(positive | negative)
    ax.scatter(positions[tied], delta[tied], color=GRAY, s=16, zorder=3)
    ax.set_title("Per-video change in AJ", loc="left", pad=18, weight="bold", fontsize=21)
    subtitle = (f"Mean {delta.mean():+.3f} points   •   {positive.sum()} improved   "
                f"•   {tied.sum()} tied   •   {negative.sum()} declined")
    ax.text(0, 1.005, subtitle, transform=ax.transAxes, color=GRAY, fontsize=10)
    ax.set(xlabel="Video rank by AJ change", ylabel="Consensus minus CoTracker3 (points)")
    ax.set_xticks(positions)
    ax.grid(axis="y", color=LIGHT, lw=.7)
    style_axis(ax)
    save(fig, output, "paired-aj")
    write_csv(csv_dir / "paired-aj.csv", ("rank", "clip", "cotracker3_aj_pct", "image_consensus_aj_pct", "aj_delta_points"),
              [(rank, *row) for rank, row in zip(positions, pairs)])


def confidence_chart(report, output, csv_dir):
    methods = (("Spatial only", "spatial_only"), ("+ DINOv2", "dino_only"),
               ("+ SAM", "sam_only"), ("+ DINOv2 and SAM", "dino_and_sam"))
    positions = np.arange(len(methods))[::-1]
    colors = [GRAY, BLUE, BLUE, TEAL]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    fig.suptitle("Image evidence improves confidence weighting", x=.02, ha="left", fontsize=19, fontweight="bold")
    for axis, key, title in zip(axes, ("aj", "oa"), ("Average Jaccard", "Visibility accuracy")):
        baseline = report["spatial_only"]["mean"][key]
        gain = np.array([report[method]["mean"][key] - baseline for _, method in methods])
        axis.barh(positions, gain, color=colors, height=.47)
        axis.axvline(0, color=GRAY, linewidth=1)
        axis.set_yticks(positions, [name for name, _ in methods])
        axis.set(xlim=(-.025, .25), xlabel="Change vs. spatial consensus (points)", title=title)
        axis.grid(axis="x", color=LIGHT)
        for y, change in zip(positions, gain):
            axis.text(change + .008, y, f"{change:+.3f}", va="center", fontsize=10)
        style_axis(axis)
    save(fig, output, "confidence-evidence")
    write_csv(csv_dir / "confidence-evidence.csv", ("method", "aj_pct", "oa_pct"),
              [(name, report[key]["mean"]["aj"], report[key]["mean"]["oa"]) for name, key in methods])


def diagnostics_chart(data, output):
    labels = ("Visible in search window", "Candidate within 4 px", "Selected within 4 px")
    values = [data[key] for key in ("visible_events", "candidate_hits_4px", "ranked_hits_4px")]
    fig, ax = plt.subplots(figsize=(10.8, 4.5), layout="constrained")
    ys = np.arange(len(labels))[::-1]
    ax.barh(ys, values, color=[GRAY, BLUE, TEAL], height=.52)
    for y, value in zip(ys, values):
        ax.text(value + 1.4, y, str(value), va="center", fontsize=12, weight="bold")
    ax.set_yticks(ys, labels)
    ax.set(xlim=(0, max(values) * 1.12), xlabel="Recovery intervals")
    ax.set_title("How often the candidate search finds the correct point", loc="left", weight="bold", fontsize=18, pad=18)
    ax.grid(axis="x", color=LIGHT, lw=.7)
    style_axis(ax)
    save(fig, output, "candidate-diagnostics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "plot-data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.csv.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": NAVY,
        "axes.labelcolor": NAVY, "xtick.color": GRAY, "ytick.color": NAVY,
        "svg.fonttype": "none", "svg.hashsalt": "cs302-point-recovery",
    })
    image_report = read(args.results / "appearance-consensus-check.json")
    report = read(args.results / "consensus-check.json") | image_report
    pipeline(args.output, "consensus-pipeline", "Confidence-weighted tracker consensus",
             "Three tracker predictions checked against DINOv2 features and SAM object regions", (
                 ("Track the query", "Run three trackers\nfrom the same point."),
                 ("Check agreement", "Find frames where\ntracks diverge."),
                 ("Check image cues", "Compare appearance\nand object regions."),
                 ("Reweight tracks", "Use image evidence\nand track confidence."),
                 ("Fuse positions", "Pick and average\nnearby predictions."),
             ))
    pipeline(args.output, "algorithm", "Point recovery and position refinement",
             "Offline recovery with frozen CoTracker3, SAM 2.1 and DINOv2", (
                 ("Track the point", "CoTracker3 starts at\nthe labeled query."),
                 ("Find candidates", "SAM guides DINOv2\nsearch for anchors."),
                 ("Rank backward", "Reverse tracks check\ntrusted references."),
                 ("Verify recovery", "Confirm agreement\nin later frames."),
                 ("Refine positions", "Combine nearby online\nand offline tracks."),
             ))
    ablation_chart(args.results, args.output, args.csv)
    confidence_chart(image_report, args.output, args.csv)
    tolerance_curves(report, args.output, args.csv)
    paired_chart(report, args.output, args.csv)
    diagnostics_chart(read(args.results / "candidate-diagnostics.json"), args.output)


if __name__ == "__main__":
    main()
