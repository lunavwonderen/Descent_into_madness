"""Architecture figure of the feedforward network as used in this project.

Run from VS Code (or: python feedforward_architecture.py).
Saves feedforward_architecture.png and .pdf next to this script, then shows the figure.
Only needs matplotlib.

Laid out left to right, with the same colours as the FT-Transformer figure (blue = continuous
variables, orange = categorical variables, purple = missing indicators, pink = prediction head),
so the two architectures can be compared directly.

The numbers below match the final model (python_scripts/models.py, FeedForward, with the
preprocessing of python_scripts/preprocessing_flat.py and missing indicators):
55 continuous variables, 90 categorical variables, 128 missing indicators, 5 hidden layers
of 500 units. Change them here if the setup changes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# --- Setup (edit if the model or data change) ----------------------------------
N_CONT = 55          # continuous variables
N_CAT = 90           # categorical variables
N_IND = 128          # missing indicators (variables with missing values in training, minus blood metals)
N_HIDDEN = 500       # units per hidden layer
N_LAYERS = 5         # hidden layers

N_INPUTS = N_CONT + N_CAT + N_IND   # 273
# Trainable weights and biases: first layer, the other hidden layers, output layer
N_PARAMS = ((N_INPUTS + 1) * N_HIDDEN
            + (N_LAYERS - 1) * (N_HIDDEN + 1) * N_HIDDEN
            + (N_HIDDEN + 1))

# --- Colours (as in the FT-Transformer figure) -------------------------------------
INK = "#1f2937"        # titles and dark arrows
MUTED = "#6b7280"      # secondary text
GREY = "#9ca3af"       # box edges
BLUE = "#2f6fd6"       # continuous variables
ORANGE = "#e07b22"     # categorical variables
PURPLE = "#8a5cc2"     # missing indicators
C_PANEL = "#f3f4f6"    # hidden layers background
C_HEAD = "#fde8ec"     # prediction head


def box(ax, x, y, w, h, text, face="white", edge=GREY, lw=1.6, size=12, weight="normal",
        color=INK, rounding=1.2):
    """Rounded box with centred text. (x, y) = lower-left corner."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                                facecolor=face, edgecolor=edge, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            weight=weight, color=color, linespacing=1.4)


def input_box(ax, x, y, w, h, title, note, colour):
    """Input group: coloured edge, bold coloured title, grey note below it."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="white", edgecolor=colour, linewidth=2.2))
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=13,
            weight="bold", color=colour, linespacing=1.2)
    ax.text(x + w / 2, y + h * 0.25, note, ha="center", va="center", fontsize=10.5,
            color=MUTED, linespacing=1.4)


def arrow(ax, x0, y0, x1, y1, color=INK):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15,
                                 color=color, linewidth=1.8, shrinkA=0, shrinkB=0))


def header(ax, x, text):
    ax.text(x, 95, text, ha="center", va="center", fontsize=14.5, weight="bold", color=INK)


def main():
    fig, ax = plt.subplots(figsize=(16, 7.6))
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # --- Column 1: input variables ----------------------------------------------------
    in_x, in_w, in_h = 2, 30, 20
    inputs = [
        (f"{N_CONT} continuous\nvariables", "median-imputed,\nz-scores", BLUE, 62),
        (f"{N_CAT} categorical\nvariables", "mode-imputed codes,\nz-scores", ORANGE, 37),
        (f"{N_IND} missing\nindicators", "0 = observed,\n1 = missing", PURPLE, 12),
    ]
    header(ax, in_x + in_w / 2, "Input variables")
    for title, note, colour, y in inputs:
        input_box(ax, in_x, y, in_w, in_h, title, note, colour)

    # --- Column 2: input vector (one value per variable) --------------------------------
    vec_x, vec_w = 44, 22
    header(ax, vec_x + vec_w / 2, "Input vector")
    groups = [   # (cell names, colour, top of the group)
        (["BMI", "age", "…"], BLUE, 80),
        (["sleep", "income", "…"], ORANGE, 56),
        (["BMI_missing", "…"], PURPLE, 31),
    ]
    cell_h, gap = 4.6, 0.8
    for (names, colour, top), (_, _, _, in_y) in zip(groups, inputs):
        for k, name in enumerate(names):
            cy = top - (k + 1) * cell_h - k * gap
            ax.add_patch(FancyBboxPatch((vec_x, cy), vec_w, cell_h,
                                        boxstyle="round,pad=0,rounding_size=0.5",
                                        facecolor=colour, edgecolor="white", linewidth=1,
                                        alpha=0.9 if name != "…" else 0.35))
            ax.text(vec_x + vec_w / 2, cy + cell_h / 2, name, ha="center", va="center",
                    fontsize=10, color="white" if name != "…" else INK)
        group_mid = top - (len(names) * cell_h + (len(names) - 1) * gap) / 2
        arrow(ax, in_x + in_w + 1, in_y + in_h / 2, vec_x - 1.5, group_mid, color=colour)
    ax.text(vec_x + vec_w / 2, 11,
            f"{N_INPUTS} values per participant\n({N_CONT} + {N_CAT} + {N_IND}), one per variable",
            ha="center", va="center", fontsize=11, color=MUTED, linespacing=1.4)

    # --- Column 3: hidden layers (× N_LAYERS) --------------------------------------------
    hid_x, hid_w, hid_y, hid_h = 80, 58, 18, 66
    header(ax, hid_x + hid_w / 2, f"Hidden layers  (× {N_LAYERS})")
    for k in (2, 1):   # stacked panels behind the front one, as for the Transformer blocks
        ax.add_patch(FancyBboxPatch((hid_x + k * 1.2, hid_y - k * 1.6), hid_w, hid_h,
                                    boxstyle="round,pad=0,rounding_size=2.5",
                                    facecolor=C_PANEL, edgecolor="#c4c8d0", linewidth=1.2))
    ax.add_patch(FancyBboxPatch((hid_x, hid_y), hid_w, hid_h,
                                boxstyle="round,pad=0,rounding_size=2.5",
                                facecolor=C_PANEL, edgecolor=GREY, linewidth=1.8))
    lay_x, lay_w = hid_x + 6, hid_w - 12
    fc_y, fc_h = 52, 24
    sig_y, sig_h = 26, 16
    box(ax, lay_x, fc_y, lay_w, fc_h,
        f"Fully connected layer ({N_HIDDEN} units)\n"
        "z = Wx + b (weighted sum + bias)\n"
        f"layer 1: {N_INPUTS} → {N_HIDDEN}\nlayers 2–{N_LAYERS}: {N_HIDDEN} → {N_HIDDEN}",
        size=11.5)
    box(ax, lay_x, sig_y, lay_w, sig_h,
        "Sigmoid activation\n"
        r"$\sigma(z) = 1 / (1 + e^{-z})$ per unit," "\noutput between 0 and 1",
        size=11.5)
    arrow(ax, lay_x + lay_w / 2, fc_y, lay_x + lay_w / 2, sig_y + sig_h)
    arrow(ax, vec_x + vec_w + 2, 50, hid_x - 1.5, 50)
    ax.text(hid_x + hid_w / 2, 6,
            f"Initialisation: Xavier (normal) weights, zero biases.\n{N_PARAMS:,} trainable parameters.",
            ha="center", va="center", fontsize=11, color=MUTED, style="italic", linespacing=1.4)

    # --- Column 4: prediction head ----------------------------------------------------
    head_x, head_w = 155, 34
    header(ax, head_x + head_w / 2, "Prediction head")
    lin_y, sgm_y, res_y, b_h = 68, 47, 22, 13
    box(ax, head_x, lin_y, head_w, b_h, f"Linear ({N_HIDDEN} → 1)\n= logit", face=C_HEAD, size=12)
    box(ax, head_x, sgm_y, head_w, b_h, "Sigmoid", face=C_HEAD, size=12)
    box(ax, head_x, res_y, head_w, 15, "P(depressed)\nPHQ-9 ≥ 10", edge=INK, lw=2.6,
        size=14, weight="bold")
    mid = head_x + head_w / 2
    arrow(ax, mid, lin_y, mid, sgm_y + b_h)
    arrow(ax, mid, sgm_y, mid, res_y + 15)
    arrow(ax, hid_x + hid_w + 4, lin_y + b_h / 2, head_x - 1.5, lin_y + b_h / 2)
    ax.text(mid, 13.5, "threshold chosen on validation\n(max F1) → yes / no", ha="center",
            va="center", fontsize=11, color=MUTED, linespacing=1.4)

    out_dir = Path(__file__).resolve().parent
    fig.savefig(out_dir / "feedforward_architecture.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "feedforward_architecture.pdf", bbox_inches="tight")
    print("Saved:", out_dir / "feedforward_architecture.png")
    plt.show()


if __name__ == "__main__":
    main()
