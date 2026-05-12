import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def add_gloss_effect(ax, bars):
    """
    给每个横向柱子加一个简单的高光层，
    让它看起来更有一点光泽感。
    """
    for bar in bars:
        x = bar.get_x()
        y = bar.get_y()
        w = bar.get_width()
        h = bar.get_height()

        # 在柱子上半部分叠一层半透明白色
        gloss = patches.Rectangle(
            (x, y + h * 0.55),
            w,
            h * 0.25,
            facecolor="white",
            alpha=0.18,
            linewidth=0,
            zorder=3,
        )
        ax.add_patch(gloss)


def plot_horizontal_bar(metrics: dict, title: str, filename: str, cmap_name: str):
    labels = list(metrics.keys())[::-1]
    values = list(metrics.values())[::-1]

    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10, 5.2))

    cmap = plt.get_cmap(cmap_name)
    colors = [cmap(i) for i in np.linspace(0.25, 0.9, len(labels))]

    bars = ax.barh(
        y,
        values,
        color=colors,
        edgecolor="black",
        linewidth=0.8,
        height=0.65,
        zorder=2,
    )

    add_gloss_effect(ax, bars)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)

    # 网格线
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=1)

    # 去掉上右边框，让图更干净
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 数值标签
    for bar, value in zip(bars, values):
        ax.text(
            value + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            va="center",
            ha="left",
            fontsize=11,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    detail_metrics = {
        "Count Accuracy": 0.796,
        "Detail Direction F1": 0.6986,
        "Detail Motion F1": 0.7605,
        "Triplet Presence Recall": 0.5925,
    }

    summary_metrics = {
        "Summary Clutter Accuracy": 0.8275,
        "Summary Count Accuracy": 0.8125,
        "Summary Motion Flag Accuracy": 1.000,
        "Summary Direction F1": 0.7526,
        "Summary Motion F1": 0.946,
    }

    plot_horizontal_bar(
        detail_metrics,
        "Detail-Level Metrics",
        "detail_metrics_pretty.png",
        "viridis",
    )

    plot_horizontal_bar(
        summary_metrics,
        "Summary-Level Metrics",
        "summary_metrics_pretty.png",
        "plasma",
    )

    print("Saved:")
    print("  detail_metrics_pretty.png")
    print("  summary_metrics_pretty.png")


if __name__ == "__main__":
    main()