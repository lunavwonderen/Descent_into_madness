"""Architecture figure of the FT-Transformer as configured in our project."""
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED = "#1f2328", "#57606a"
C_IN, C_TOK, C_CLS, C_BLOCK, C_HEAD = "#eef2f6", "#dbe9f7", "#fde7c8", "#e4f1e2", "#efe6f8"

fig, ax = plt.subplots(figsize=(11, 13.6))
ax.set_xlim(0, 11)
ax.set_ylim(0, 13.6)
ax.axis("off")


def box(x, y, w, h, title, sub=None, fc=C_IN, ec="#8c959f", lw=1.2, fs=11.5, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs,
                color=INK, weight="bold" if bold else "normal")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=9.3, color=MUTED)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=INK,
                weight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#6e7781", lw=1.3, shrinkA=2, shrinkB=2))


def side(y, text):
    ax.text(0.15, y, text, ha="left", va="center", fontsize=10, color=MUTED, style="italic")


# --- 1. Inputs -------------------------------------------------------------------------
side(12.45, "1. Inputs\n(one participant)")
box(2.3, 12.0, 2.6, 0.9, "x_cont", "55 continuous\n(z-scores)")
box(5.2, 12.0, 2.6, 0.9, "x_cat", "90 categorical\n(row numbers)")
box(8.1, 12.0, 2.6, 0.9, "x_cat (end)", "50 missing indicators\n(0 / 1)")

# --- 2. Feature tokenizer ---------------------------------------------------------------
side(10.75, "2. Feature\ntokenizer")
box(2.3, 10.3, 2.6, 0.9, "Linear embedding", "token = value × w + b\n(own w, b per variable)", fc=C_TOK)
box(5.2, 10.3, 5.5, 0.9, "Lookup embedding",
    "token = learned vector for this answer option (incl. 'missing') + b\n(own table per variable)", fc=C_TOK)
for xs in (3.6, 6.5, 9.4):
    arrow(xs, 12.0, xs, 11.2)

# --- 3. Token sequence with [CLS] ---------------------------------------------------------
side(9.0, "3. Token\nsequence")
ax.add_patch(FancyBboxPatch((2.3, 8.55), 8.4, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="white", ec="#8c959f", lw=1.2))
ax.add_patch(FancyBboxPatch((2.45, 8.68), 0.95, 0.64, boxstyle="round,pad=0.01,rounding_size=0.08",
                            fc=C_CLS, ec="#d4a259", lw=1.1))
ax.text(2.925, 9.0, "[CLS]", ha="center", va="center", fontsize=10, weight="bold", color=INK)
for i, lab in enumerate(["BMI", "age", "…", "sleep", "income", "…", "BMI_miss", "…"]):
    x = 3.55 + i * 0.88
    ax.add_patch(FancyBboxPatch((x, 8.68), 0.78, 0.64, boxstyle="round,pad=0.01,rounding_size=0.08",
                                fc=C_TOK, ec="#7aa7d6", lw=1.0))
    ax.text(x + 0.39, 9.0, lab, ha="center", va="center", fontsize=8.6, color=INK)
ax.text(6.5, 8.28, "1 + 195 tokens, each a vector of 192 numbers", ha="center", fontsize=9.5, color=MUTED)
arrow(3.6, 10.3, 3.9, 9.45)
arrow(7.95, 10.3, 7.6, 9.45)

# --- 4. Transformer blocks ----------------------------------------------------------------
side(6.0, "4. Transformer\nblocks (× 3)")
ax.add_patch(FancyBboxPatch((2.3, 4.05), 8.4, 3.75, boxstyle="round,pad=0.02,rounding_size=0.15",
                            fc=C_BLOCK, ec="#6fa86a", lw=1.4, ls="--"))
ax.text(10.55, 7.55, "× 3", ha="right", va="center", fontsize=13, weight="bold", color="#3f7a3a")
box(3.3, 6.45, 6.4, 0.95, "Multi-head self-attention (8 heads)",
    "every token is updated with a weighted mix of all tokens\nLayerNorm before (skipped in block 1) · residual connection", fc="white")
box(3.3, 4.5, 6.4, 0.95, "Feed-forward network (ReGLU, 192 → 256 → 192)",
    "applied to each token separately\nLayerNorm before · residual connection", fc="white")
arrow(6.5, 8.28 - 0.18, 6.5, 7.4)
arrow(6.5, 6.45, 6.5, 5.45)

# --- 5. Prediction head ------------------------------------------------------------------------
side(2.85, "5. Prediction\nhead")
box(3.3, 2.4, 6.4, 0.9, "[CLS] token only → LayerNorm → ReLU → Linear",
    "the [CLS] token has gathered information from all variables", fc=C_HEAD)
arrow(6.5, 4.05, 6.5, 3.3)

side(1.05, "Output")
box(3.3, 0.6, 6.4, 0.9, "logit → sigmoid → P(depressed)",
    "compared with the threshold chosen on validation", fc="white")
arrow(6.5, 2.4, 6.5, 1.5)

ax.text(5.5, 13.4, "FT-Transformer as used in our project (default configuration of Gorishniy et al., 2021)",
        ha="center", va="center", fontsize=12.5, weight="bold", color=INK)

fig.savefig(sys.argv[1], dpi=180, bbox_inches="tight", facecolor="white")
print("saved", sys.argv[1])
