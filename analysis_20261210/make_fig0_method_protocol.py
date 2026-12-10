from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parent / "fig0_method_protocol.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
})

fig, ax = plt.subplots(figsize=(13.6, 4.0), dpi=300)
ax.set_xlim(0, 13.6)
ax.set_ylim(0, 4.0)
ax.axis("off")

navy = "#263B53"
blue = "#DCEAF5"
blue_dark = "#AFCFE3"
orange = "#F7E4CD"
green = "#DDEADF"
gray = "#EEF1F4"


def box(x, y, w, h, title, lines, facecolor, title_size=10, body_size=8.5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.09",
        linewidth=1.15, edgecolor=navy, facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.27, title, ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=navy)
    ax.text(x + w / 2, y + h - 0.72, lines, ha="center", va="top",
            fontsize=body_size, color="#172532", linespacing=1.4)
    return patch


def arrow(x1, x2, y=2.15):
    ax.add_patch(FancyArrowPatch(
        (x1, y), (x2, y), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.2, color=navy, shrinkA=2, shrinkB=2,
    ))


ax.text(6.8, 3.82, "Controlled Feature and Encoder-Block Ablation",
        ha="center", va="center", fontsize=13, fontweight="bold", color=navy)

box(0.15, 1.30, 1.75, 1.80, "Input features",
    "S / P / R / M / F\n\nFive text\nrepresentations", blue)
box(2.35, 1.30, 1.65, 1.80, "Tokenization",
    "WordPiece\n\nMaximum length\n384 tokens", gray)
box(4.45, 1.30, 2.05, 1.80, "Frozen BERT",
    "L1–4  |  L5–8  |  L9–12\n\n12-layer encoder\nAll weights frozen", blue_dark,
    body_size=8.2)
box(6.95, 1.30, 2.25, 1.80, "Block intervention",
    "Full\nNo-L1–4 / No-L5–8 / No-L9–12\nOnly-L1–4 / Only-L5–8\nOnly-L9–12",
    orange, body_size=7.35)
box(9.65, 1.30, 1.55, 1.80, "Prediction",
    "Trainable linear\n[CLS] head\n\nSoftmax", green,
    body_size=8.2)
box(11.65, 1.30, 1.80, 1.80, "Evaluation",
    "Macro-F1\nAccuracy\nECE\nSaved predictions", gray,
    body_size=8.2)

for left, right in [(1.90, 2.35), (4.00, 4.45), (6.50, 6.95),
                    (9.20, 9.65), (11.20, 11.65)]:
    arrow(left, right)

protocol = FancyBboxPatch(
    (2.50, 0.27), 8.60, 0.52,
    boxstyle="round,pad=0.025,rounding_size=0.08",
    linewidth=0.9, edgecolor="#75899B", facecolor="#F7F9FB",
)
ax.add_patch(protocol)
ax.text(6.80, 0.53,
        "5 input features  ×  7 ablation conditions  ×  3 random seeds  =  105 runs",
        ha="center", va="center", fontsize=10, color=navy, fontweight="bold")

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.08, facecolor="white")
plt.close(fig)
print(OUT)
