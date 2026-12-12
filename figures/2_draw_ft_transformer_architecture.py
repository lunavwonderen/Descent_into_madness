"""Architecture figure of the FT-Transformer as used in this project.

Run from VS Code (or: python ft_transformer_architecture.py).
Saves ft_transformer_architecture.png and .pdf next to this script, then shows the figure.
Only needs matplotlib.

The numbers below match the current setup (temporal split): 55 continuous variables,
90 categorical variables, 50 missing indicators, default FT-Transformer settings.
Change them here if the setup changes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

# --- Setup (edit if the model or data change) ----------------------------------
N_CONT = 55          # continuous variables
N_CAT = 90           # categorical variables
N_IND = 50           # missing indicators (continuous variables with missing values, minus blood metals)
D_TOKEN = 192        # d_block: length of every token vector
N_BLOCKS = 3         # transformer blocks
N_HEADS = 8          # attention heads
FFN_HIDDEN = 256     # d_block × 4/3

N_TOKENS = N_CONT + N_CAT + N_IND   # 195 (+ 1 CLS)

# --- Colours --------------------------------------------------------------------
INK = "#1f2937"       # text and arrows
MUTED = "#6b7280"     # secondary text
C_CONT = "#2a6fdb"    # continuous
C_CAT = "#e07a1f"     # categorical
C_IND = "#8a5cc2"     # missing indicators
C_CLS = "#2f9e6e"     # CLS token
C_BLOCK = "#f3f4f6"   # transformer block background
C_LAYER = "#ffffff"   # layers inside blocks
C_HEAD = "#fde7e9"    # prediction head
EDGE = "#9ca3af"


def box(ax, x, y, w, h, text, face, edge=EDGE, fontsize=9, color=INK, weight="normal", lw=1.0,
        rounding=0.012):
    """Rounded box with centred text. (x, y) = lower-left corner, in axes units."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                                facecolor=face, edgecolor=edge, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            color=color, weight=weight, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.2, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
                                 color=color, linewidth=lw, shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Column headers
    header_y = 0.95
    for x, label in [(0.075, "Input variables"), (0.245, "Feature tokenizer"),
                     (0.41, "Tokens"), (0.635, f"Transformer  (× {N_BLOCKS} blocks)"),
                     (0.885, "Prediction head")]:
        ax.text(x, header_y, label, ha="center", va="center", fontsize=11, weight="bold", color=INK)

    # --- 1. Input variables -------------------------------------------------------
    in_x, in_w, in_h = 0.01, 0.13, 0.17
    rows = [
        (0.65, C_CONT, f"{N_CONT} continuous\nvariables",
         "median-imputed,\nstandardised"),
        (0.41, C_CAT, f"{N_CAT} categorical\nvariables",
         "codes → row numbers;\nmissing = own row"),
        (0.17, C_IND, f"{N_IND} missing\nindicators",
         "0 = observed,\n1 = missing"),
    ]
    for y, colour, title, note in rows:
        box(ax, in_x, y, in_w, in_h, "", "white", edge=colour, lw=1.6)
        ax.text(in_x + in_w / 2, y + in_h * 0.7, title, ha="center", va="center",
                fontsize=9.5, weight="bold", color=colour, linespacing=1.25)
        ax.text(in_x + in_w / 2, y + in_h * 0.25, note, ha="center", va="center",
                fontsize=7.8, color=MUTED, linespacing=1.25)

    # --- 2. Feature tokenizer -----------------------------------------------------
    tk_x, tk_w = 0.175, 0.14
    tokenizer = [
        (0.65, C_CONT, "Linear embedding\none vector w, b per variable\ntoken = value × w + b"),
        (0.41, C_CAT, "Embedding lookup\none learned vector\nper answer option"),
        (0.17, C_IND, "Embedding lookup\n2 learned vectors\n(observed / missing)"),
    ]
    for (y, colour, text), (_, _, _, _) in zip(tokenizer, rows):
        box(ax, tk_x, y, tk_w, in_h, text, "white", edge=colour, fontsize=8.2, lw=1.6)
        arrow(ax, in_x + in_w + 0.004, y + in_h / 2, tk_x - 0.004, y + in_h / 2)

    # --- 3. Token sequence ----------------------------------------------------------
    seq_x, seq_w = 0.36, 0.1
    cell_h = 0.034
    gap = 0.008
    groups = [  # (label, colour, number of cells drawn)
        ("CLS", C_CLS, 1),
        (f"{N_CONT} tokens", C_CONT, 3),
        (f"{N_CAT} tokens", C_CAT, 3),
        (f"{N_IND} tokens", C_IND, 3),
    ]
    y = 0.82
    group_mid = {}
    for label, colour, n in groups:
        top = y
        for _ in range(n):
            ax.add_patch(Rectangle((seq_x, y - cell_h), seq_w, cell_h, facecolor=colour,
                                   edgecolor="white", linewidth=1.2, alpha=0.9))
            y -= cell_h
        if label != "CLS":
            ax.text(seq_x + seq_w / 2, y - 0.012, "⋮", ha="center", va="center",
                    fontsize=11, color=colour)
            y -= 0.03
        group_mid[label] = (top + y) / 2
        ax.text(seq_x + seq_w + 0.008, (top + y + (0.03 if label != "CLS" else 0)) / 2,
                label, ha="left", va="center", fontsize=8.2, color=colour, weight="bold")
        y -= gap
    ax.text(seq_x + seq_w / 2, 0.83 + 0.012, "[CLS] (learned)", ha="center", va="bottom",
            fontsize=7.8, color=C_CLS)
    ax.text(seq_x + seq_w / 2, y - 0.01,
            f"{N_TOKENS} + 1 tokens,\neach a vector of {D_TOKEN}",
            ha="center", va="top", fontsize=8.2, color=MUTED, linespacing=1.3)

    # tokenizer → token groups
    for (ty, colour, _), label in zip(tokenizer, [f"{N_CONT} tokens", f"{N_CAT} tokens",
                                                   f"{N_IND} tokens"]):
        arrow(ax, tk_x + tk_w + 0.004, ty + in_h / 2, seq_x - 0.006, group_mid[label],
              color=colour, lw=1.0)

    # --- 4. Transformer block --------------------------------------------------------
    blk_x, blk_y, blk_w, blk_h = 0.52, 0.16, 0.23, 0.7
    ax.add_patch(FancyBboxPatch((blk_x, blk_y), blk_w, blk_h,
                                boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=C_BLOCK, edgecolor=EDGE, linewidth=1.2))
    # stacked "shadow" to suggest repetition
    for k in (2, 1):
        ax.add_patch(FancyBboxPatch((blk_x + 0.006 * k, blk_y - 0.012 * k), blk_w, blk_h,
                                    boxstyle="round,pad=0,rounding_size=0.02",
                                    facecolor=C_BLOCK, edgecolor=EDGE, linewidth=0.8,
                                    zorder=-k, alpha=0.7))

    lx, lw_ = blk_x + 0.03, blk_w - 0.06
    lh = 0.075
    layer_ys = {
        "ln1": blk_y + 0.06,
        "att": blk_y + 0.17,
        "ln2": blk_y + 0.36,
        "ffn": blk_y + 0.47,
    }
    box(ax, lx, layer_ys["ln1"], lw_, lh, "LayerNorm", C_LAYER, fontsize=8.5)
    box(ax, lx, layer_ys["att"], lw_, lh + 0.02,
        f"Multi-head self-attention\n({N_HEADS} heads: every token\nlooks at every other token)",
        C_LAYER, fontsize=8.2)
    box(ax, lx, layer_ys["ln2"], lw_, lh, "LayerNorm", C_LAYER, fontsize=8.5)
    box(ax, lx, layer_ys["ffn"], lw_, lh + 0.02,
        f"Feed-forward network\n(per token: {D_TOKEN} → {FFN_HIDDEN} → {D_TOKEN},\nReGLU)",
        C_LAYER, fontsize=8.2)

    cx = lx + lw_ / 2
    # data flow inside the block (bottom → top)
    arrow(ax, cx, blk_y + 0.015, cx, layer_ys["ln1"])
    arrow(ax, cx, layer_ys["ln1"] + lh, cx, layer_ys["att"])
    add1_y = layer_ys["att"] + lh + 0.02 + 0.045
    arrow(ax, cx, layer_ys["att"] + lh + 0.02, cx, add1_y - 0.014)
    ax.text(cx, add1_y, "⊕", ha="center", va="center", fontsize=15, color=INK)
    arrow(ax, cx, add1_y + 0.014, cx, layer_ys["ln2"])
    arrow(ax, cx, layer_ys["ln2"] + lh, cx, layer_ys["ffn"])
    add2_y = layer_ys["ffn"] + lh + 0.02 + 0.045
    arrow(ax, cx, layer_ys["ffn"] + lh + 0.02, cx, add2_y - 0.014)
    ax.text(cx, add2_y, "⊕", ha="center", va="center", fontsize=15, color=INK)
    arrow(ax, cx, add2_y + 0.014, cx, blk_y + blk_h - 0.012)

    # residual connections (skip paths on the right)
    rx = lx + lw_ + 0.012
    for y0, y1 in [(blk_y + 0.035, add1_y), (add1_y + 0.022, add2_y)]:
        ax.plot([cx, rx, rx], [y0, y0, y1], color=MUTED, linewidth=1.0, linestyle="--")
        arrow(ax, rx, y1, cx + 0.012, y1, color=MUTED, lw=1.0)

    ax.text(blk_x + blk_w / 2, blk_y - 0.05,
            "Dashed lines: residual connections.\nIn the last block only the [CLS] token is updated.",
            ha="center", va="top", fontsize=7.8, color=MUTED, style="italic")

    # tokens → transformer
    arrow(ax, 0.479, 0.5, blk_x - 0.004, 0.5, lw=1.4)

    # --- 5. Prediction head -------------------------------------------------------------
    hx, hw = 0.81, 0.15
    arrow(ax, blk_x + blk_w + 0.012, 0.8, hx - 0.006, 0.8, color=C_CLS, lw=1.4)
    ax.text((blk_x + blk_w + hx) / 2 + 0.006, 0.825, "[CLS]\nvector", ha="center",
            va="bottom", fontsize=7.8, color=C_CLS, linespacing=1.2)

    head = [
        (0.76, "LayerNorm → ReLU", C_HEAD),
        (0.6, f"Linear ({D_TOKEN} → 1)\n= logit", C_HEAD),
        (0.44, "Sigmoid", C_HEAD),
    ]
    hh = 0.08
    for y, text, face in head:
        box(ax, hx, y, hw, hh, text, face, fontsize=8.6)
    for (y_top, _, _), (y_next, _, _) in zip(head[:-1], head[1:]):
        arrow(ax, hx + hw / 2, y_top - 0.002, hx + hw / 2, y_next + hh + 0.002)
    out_y = 0.25
    arrow(ax, hx + hw / 2, head[-1][0] - 0.002, hx + hw / 2, out_y + 0.1)
    box(ax, hx, out_y, hw, 0.1, "P(depressed)\nPHQ-9 ≥ 10", "white", edge=INK,
        fontsize=9.5, weight="bold", lw=1.6)
    ax.text(hx + hw / 2, out_y - 0.03,
            "threshold chosen on validation\n(max F1) → yes / no",
            ha="center", va="top", fontsize=7.8, color=MUTED, linespacing=1.3)

    # --- Footer -------------------------------------------------------------------------
    ax.text(0.01, 0.03,
            f"FT-Transformer (Gorishniy et al., 2021), default settings: {N_BLOCKS} blocks, "
            f"token size {D_TOKEN}, {N_HEADS} attention heads, attention dropout 0.2, "
            f"FFN dropout 0.1. Trained with AdamW (lr 1e-4, weight decay 1e-5), "
            f"binary cross-entropy, early stopping on validation AUC.",
            ha="left", va="center", fontsize=7.8, color=MUTED)

    out_dir = Path(__file__).resolve().parent
    fig.savefig(out_dir / "ft_transformer_architecture.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "ft_transformer_architecture.pdf", bbox_inches="tight")
    print("Saved:", out_dir / "ft_transformer_architecture.png")
    plt.show()


if __name__ == "__main__":
    main()
