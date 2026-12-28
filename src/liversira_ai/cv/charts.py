"""One look for the charts in the CV notebooks, and a drawn image for their examples. Needs matplotlib (``cv`` extra).

A color always means the same thing: ``HCC`` and ``HEMANGIOMA`` for the classes, ``LESION`` and ``TISSUE`` for the
two crops, ``PLAIN`` when there is one series. The pairs stay apart for color-blind readers.
"""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

HCC, HEMANGIOMA = "#f47230", "#257de0"
LESION, TISSUE = "#00b894", "#6a4ce2"
PLAIN = "#257de0"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110,
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "xtick.color": MUTED, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1, "legend.frameon": False,
})


def limit(ax, value, text, side="right"):
    """A dashed vertical line at a limit, with its name and number at the top."""
    ax.axvline(value, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(text, (value, 1), xycoords=("data", "axes fraction"), xytext=(4 if side == "right" else -4, 2),
                textcoords="offset points", ha="left" if side == "right" else "right", va="bottom", color=MUTED, fontsize=9)


def rows(ax, names):
    """One horizontal line per name, the first at the top; returns their y positions."""
    y = list(range(len(names)))[::-1]
    ax.set_yticks(y, names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.grid(axis="y", visible=False)
    return y


def dots(ax, y, value, low=None, high=None, color=PLAIN, label=None, marker="o"):
    """Points with their 95% intervals, one per row of ``rows``."""
    if low is not None:
        ax.hlines(y, low, high, color=color, linewidth=2, alpha=0.45, zorder=2)
    ax.plot(value, y, marker, color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)


def bars(ax, y, value, color=PLAIN, label=None, height=0.36, text="{:.0%}"):
    """Thin horizontal bars from zero, with the value at the end."""
    drawn = ax.barh(y, value, height=height, color=color, label=label, zorder=2)
    ax.bar_label(drawn, [text.format(v) for v in value], padding=4, color=INK, fontsize=9,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})


def drawn_image(marks=True, width=640, height=480, seed=4):
    """A computer drawing that looks like a B-mode image, with a dark round "lesion"; RGB array.

    The dataset's images may not be shown in the repository, so the examples use this drawing. With ``marks``, two
    crosses measure the lesion, as a radiologist would.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width]
    radius, angle = np.hypot(xx - width / 2, yy + 0.3 * height), np.arctan2(xx - width / 2, yy + 0.3 * height)
    speckle = gaussian_filter(rng.rayleigh(1, (height, width)), 1.4)
    gray = 95 + 60 * (speckle - speckle.mean()) / speckle.std() * 0.45
    lesion = np.clip((62 - np.hypot(xx - 0.56 * width, yy - 0.52 * height)) / 8 + 0.5, 0, 1)
    gray = gray * (1 - 0.55 * lesion) * np.clip(1.25 - radius / (1.9 * height), 0.4, 1)
    gray[(np.abs(angle) > 0.62) | (radius < 0.36 * height) | (radius > 1.27 * height)] = 0
    image = Image.fromarray(np.clip(gray, 0, 200).astype(np.uint8)).convert("RGB")
    if marks:
        draw = ImageDraw.Draw(image)
        for x in (0.56 * width - 60, 0.56 * width + 60):
            x, y = round(x), round(0.52 * height)
            for wide, color in ((3, (0, 0, 0)), (1, (255, 255, 255))):
                draw.line((x - 7, y, x + 7, y), fill=color, width=wide)
                draw.line((x, y - 7, x, y + 7), fill=color, width=wide)
    return np.asarray(image)


def show(ax, image, title, box=None, color=LESION):
    """An image without axes, with an optional [x0, y0, x1, y1] box."""
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")
    if box:
        ax.add_patch(plt.Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, edgecolor=color, linewidth=2))
