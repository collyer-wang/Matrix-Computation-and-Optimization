"""Save registration previews and experiment plots without opening a GUI."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

METHODS = ("ICP", "FPFH + RANSAC + ICP")
COLORS = ("#2266a7", "#cc571c")
METRICS = (
    ("RE_mean", "Rotation error (deg)"),
    ("TE_mean", "Translation error (normalized)"),
    ("RR", "Recall (%)"),
    ("time_mean", "Registration time (s)"),
)


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"Saved {path}")


def print_results_table(icp, lpicp, title):
    print(f"\n{title}")
    print(f"{'Method':<22} {'RE (deg)':>10} {'TE':>10} {'Recall':>10} {'Time (s)':>10}")
    for name, row in zip(METHODS, (icp, lpicp)):
        print(f"{name:<22} {row['RE_mean']:10.3f} {row['TE_mean']:10.4f} "
              f"{row['RR']:9.1f}% {row['time_mean']:10.3f}")


def visualize_registration(source, target, T_pred, T_gt, title, save_path=None):
    """Use one shared XY view to compare the input, prediction and ground truth."""
    src, tgt = np.asarray(source.points), np.asarray(target.points)
    fig = Figure(figsize=(11, 4), layout="constrained")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for ax, pose, label in zip(axes, (np.eye(4), T_pred, T_gt),
                               ("Input", "Prediction", "Ground truth")):
        moved = src @ pose[:3, :3].T + pose[:3, 3]
        for points, color, name in zip((tgt, moved), COLORS, ("Target", "Source")):
            ax.scatter(*points[:, :2].T, color=color, s=1.5, alpha=.6, label=name)
        ax.set(title=label, xlabel="X", aspect="equal")
    axes[0].set_ylabel("Y")
    axes[0].legend(markerscale=4, loc="upper left", fontsize=8)
    fig.suptitle(f"{title} (XY projection)")
    _save(fig, save_path or Path(title.lower().replace(" ", "_") + ".png"))


def _metric_panels(title):
    fig = Figure(figsize=(10, 6.3), layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    fig.suptitle(title, fontsize=15)
    for ax, (key, label) in zip(axes, METRICS):
        ax.set_title(label, fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
        if key == "RR":
            ax.set_ylim(0, 110)
    return fig, axes


def plot_summary_bar(icp, lpicp, save_path):
    fig, axes = _metric_panels("Baseline registration")
    for ax, (key, _) in zip(axes, METRICS):
        bars = ax.bar(METHODS, [icp[key], lpicp[key]], color=COLORS, width=.55)
        ax.margins(y=.18)
        ax.bar_label(bars, fmt="%.3g", padding=3)
    _save(fig, save_path)


def plot_metric_vs_condition(levels, icp, lpicp, x_label, condition_name, save_path, invert_x=False):
    fig, axes = _metric_panels(condition_name.split(" | ")[0])
    for ax, (key, _) in zip(axes, METRICS):
        for results, name, color, marker in zip((icp, lpicp), METHODS, COLORS, ("o", "s")):
            ax.plot(levels, [row[key] for row in results], marker=marker, color=color, label=name)
        ax.set_xlabel(x_label.split(" |")[0])
        if invert_x:
            ax.invert_xaxis()
    axes[0].legend(fontsize=8)
    _save(fig, save_path)


def plot_speed_comparison(point_sizes, icp_times, lpicp_times, icp_stds, lpicp_stds, save_path):
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.subplots()
    for means, stds, name, color in zip((icp_times, lpicp_times), (icp_stds, lpicp_stds),
                                       METHODS, COLORS):
        ax.errorbar(point_sizes, means, yerr=stds, fmt="o-", color=color, label=name, capsize=4)
    ax.set(title="Registration time (mean ± SD)", xlabel="Sample limit per scan before voxel filtering",
           ylabel="Registration time (s)", xticks=point_sizes)
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    _save(fig, save_path)
