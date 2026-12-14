"""Banner, logo, favicon and the method diagram of the documentation (docs/_static).

The motif is a pair of response clouds: forty answers to a bare question (blue) and to the
same question with context (vermilion). Context may pull the answers together or spread
them out; the banner shows one of each.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "_static")
NAVY, BRAND, VERM, GREEN, SKY, PINK, ORANGE = "#14304a", "#285780", "#D55E00", "#009E73", "#56B4E9", "#CC79A7", "#E69F00"
BAND = "#EEF2F6"
BASE = "#6E8CA8"


def clouds(ax, cx, cy, r_base, r_ctx, n=40, seed=0, s=18, shift=(0.0, 0.0)):
    rng = np.random.default_rng(seed)
    b = np.clip(rng.normal(0, 1, (n, 2)), -2.2, 2.2) * r_base + (cx, cy)
    c = np.clip(rng.normal(0, 1, (n, 2)), -2.2, 2.2) * r_ctx + (cx + shift[0], cy + shift[1])
    ax.scatter(*b.T, s=s, color=BASE, alpha=0.85, edgecolor="white", lw=0.5, zorder=3)
    ax.scatter(*c.T, s=s, color=VERM, alpha=0.85, edgecolor="white", lw=0.5, zorder=3)


def banner():
    fig = plt.figure(figsize=(16, 4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 8); ax.set_ylim(0, 2); ax.axis("off")
    ax.add_patch(Rectangle((0.25, 0), 1.45, 2, color=BAND, lw=0, zorder=0))
    ax.add_patch(Rectangle((1.75, 0), 1.45, 2, color="#FBEFE6", lw=0, zorder=0))
    clouds(ax, 0.97, 1.05, 0.07, 0.25, seed=3, shift=(0.0, 0.0))      # expansion
    clouds(ax, 2.47, 1.05, 0.25, 0.07, seed=5, shift=(0.05, -0.03))   # contraction
    ax.text(0.97, 0.18, "context spreads", ha="center", fontsize=13, color=NAVY)
    ax.text(2.47, 0.18, "context focuses", ha="center", fontsize=13, color=NAVY)
    ax.text(3.75, 1.2, "ctxdist", fontsize=64, fontweight="bold", color=NAVY, va="center")
    ax.text(3.78, 0.62, "how context reshapes the distribution\nof LLM recommendations", fontsize=21, color=BRAND,
            va="center", linespacing=1.3)
    ax.add_patch(Rectangle((3.78, 0.22), 0.7, 0.04, color=VERM))
    fig.savefig(os.path.join(OUT, "banner.png"), dpi=100)
    plt.close(fig)


def logo():
    fig = plt.figure(figsize=(4, 4), dpi=128)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 3); ax.set_ylim(-0.7, 2.3); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.15, 0.1), 2.7, 2.0, boxstyle="round,pad=0,rounding_size=0.25", fc=BAND, lw=0))
    clouds(ax, 1.5, 1.1, 0.11, 0.36, seed=3, s=70)
    ax.text(1.5, -0.35, "ctxdist", fontsize=40, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.savefig(os.path.join(OUT, "logo.png"), dpi=128, transparent=True)
    plt.close(fig)
    fig = plt.figure(figsize=(1, 1), dpi=64)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.06, 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.18", fc=BRAND, lw=0))
    for (x, y, c) in [(0.36, 0.6, "white"), (0.5, 0.42, "white"), (0.64, 0.62, VERM), (0.3, 0.32, VERM), (0.7, 0.3, VERM)]:
        ax.add_patch(plt.Circle((x, y), 0.08, color=c))
    fig.savefig(os.path.join(OUT, "favicon.png"), dpi=64, transparent=True)
    plt.close(fig)


def box(ax, x, y, w, h, title, body, fc, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="none", zorder=2))
    ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="top", fontsize=12.5, fontweight="bold", color=tc, zorder=3)
    ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=9.6, color=tc, zorder=3, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, col=NAVY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.8, color=col, zorder=1))


def pipeline():
    fig = plt.figure(figsize=(15, 5.2), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 15); ax.set_ylim(0, 5.2); ax.axis("off")
    W, H, y = 2.35, 2.05, 2.75
    xs = [0.2, 3.05, 5.9, 8.75]
    box(ax, xs[0], y, W, H, "1  Prompt", "bare question Q\nor  Context: C  Question: Q\n\nbaseline, informative,\nmandate, irrelevant", BRAND)
    box(ax, xs[1], y, W, H, "2  Generate", "40 independent answers\nper prompt, temperature 1\n\n4 generators from\n3 model families", SKY, NAVY)
    box(ax, xs[2], y, W, H, "3  Extract", "each answer reduced to a\nstructured record by a\nschema (JSON mode, T = 0)\n\nmaterial | method | sensor", GREEN)
    box(ax, xs[3], y, W, H, "4  Embed", "record text embedded\n(gemini-embedding-001,\n3072-d; bge-small as a\nsecond backend)", ORANGE, NAVY)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + W + 0.05, y + H / 2, b - 0.05, y + H / 2)
    # clouds
    cx0 = 11.65
    ax.add_patch(FancyBboxPatch((11.55, 0.6), 3.25, 4.2, boxstyle="round,pad=0.02,rounding_size=0.1", fc=BAND, ec="none"))
    ax.text(13.18, 4.62, "5  Compare the clouds", ha="center", va="top", fontsize=12.5, fontweight="bold", color=NAVY)
    rng = np.random.default_rng(4)
    b = np.clip(rng.normal(0, 1, (40, 2)), -2, 2) * 0.13 + (12.45, 3.45)
    c = np.clip(rng.normal(0, 1, (40, 2)), -2, 2) * (0.3, 0.26) + (13.85, 3.45)
    ax.scatter(*b.T, s=14, color=BASE, edgecolor="white", lw=0.4, zorder=3)
    ax.scatter(*c.T, s=14, color=VERM, edgecolor="white", lw=0.4, zorder=3)
    ax.text(12.45, 2.82, "baseline", ha="center", fontsize=9, color=BASE, fontweight="bold")
    ax.text(13.85, 2.6, "with context", ha="center", fontsize=9, color=VERM, fontweight="bold")
    ax.text(13.18, 2.15, "spread ratio  S_C / S_0\nlocal log-radius,  MST entropy\nenergy distance,  MMD\npermutation and split-half floors",
            ha="center", va="top", fontsize=9.6, color=NAVY, linespacing=1.4)
    arrow(ax, xs[3] + W + 0.05, y + H / 2, 11.5, y + H / 2)
    # lower row: entity layer
    box(ax, 3.05, 0.6, 5.2, 1.55, "6  Read the records", "canonical entity families, diversity, self-consistency\n"
        "explicit checks of the stated constraints\n(PREN \u2265 40, prediction intervals, Ex/IP67/4\u201320 mA, mandates)", PINK)
    arrow(ax, xs[2] + W / 2, y - 0.05, xs[2] + W / 2 - 0.3, 2.25, col=NAVY)
    box(ax, 8.75, 0.6, 2.55, 1.55, "7  Interpret", "how the distribution\nmoved, next to whether\nthe answers satisfy\nthe context", VERM)
    arrow(ax, 8.3, 1.37, 8.7, 1.37)
    arrow(ax, 11.5, 1.37, 11.35, 1.37)
    fig.savefig(os.path.join(OUT, "pipeline.png"), dpi=110, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    banner(); logo(); pipeline()
    print("written to", os.path.abspath(OUT))
