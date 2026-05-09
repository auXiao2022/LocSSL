"""Fig.1 — compose 2x4 paper figure.

CPU only. Reads the four PNGs produced by scripts/fig1_render.py:
    {scene}_rgb.png, {scene}_feat.png   for scene in {chess, shopfacade}

Layout (2 rows x 4 cols):
    row 1 (Indoor: Chess)      : RGB | Feature(PCA) | RGB Crop | Feature Crop(PCA)
    row 2 (Outdoor: ShopFacade): RGB | Feature(PCA) | RGB Crop | Feature Crop(PCA)

Crop boxes are configured below per scene; they are drawn on the first two
columns and the cropped regions are shown enlarged in the last two columns.

If a real PNG is missing, a labeled placeholder image is used so layout
work can proceed without GPU. Replace placeholders by re-running the
render script later.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


RAW_DIR = "results/figs/fig1/raw"
OUT_PNG = "results/figs/fig1/fig1_feature_gaussian.png"
OUT_PDF = "results/figs/fig1/fig1_feature_gaussian.pdf"

# ---------------------------------------------------------------------------
# Per-scene config: row label, file basenames, crop box (x0, y0, x1, y1)
# Crop coords are in pixels of the rendered image. Tweak after seeing
# the actual renderings; placeholders below assume 640x480 / 480x270.
# ---------------------------------------------------------------------------
SCENES = [
    {
        "name": "chess",
        "row_label": "Indoor scene:\nChess",
        "rgb_file":  "chess_rgb.png",
        "feat_file": "chess_feat.png",
        "crop_box":  (220, 140, 420, 320),  # (x0, y0, x1, y1)
    },
    {
        "name": "shopfacade",
        "row_label": "Outdoor scene:\nShopFacade",
        "rgb_file":  "shopfacade_rgb.png",
        "feat_file": "shopfacade_feat.png",
        "crop_box":  (180, 100, 420, 360),
    },
]

COL_TITLES = ["RGB Rendering", "Feature Rendering (PCA)", "RGB Crop", "Feature Crop (PCA)"]
CROP_COLOR = "#e67e22"         # matched border color for box and crop frames
CROP_LW = 1.6


def load_or_placeholder(path, label):
    if os.path.isfile(path):
        return np.array(Image.open(path).convert("RGB"))
    # Placeholder: light gray with diagonal stripes + label
    H, W = 360, 480
    img = np.full((H, W, 3), 235, dtype=np.uint8)
    yy, xx = np.indices((H, W))
    stripe = ((xx + yy) // 18) % 2 == 0
    img[stripe] = 215
    return img, label  # signal placeholder


def get_image(path, label):
    res = load_or_placeholder(path, label)
    if isinstance(res, tuple):
        return res[0], True
    return res, False


def draw_panel(ax, img, title=None, crop_box=None, is_placeholder=False, placeholder_label=""):
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6); s.set_color("#888")
    if title is not None:
        ax.set_title(title, fontsize=10, pad=4)
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        rect = patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            linewidth=CROP_LW, edgecolor=CROP_COLOR, facecolor="none",
        )
        ax.add_patch(rect)
    if is_placeholder:
        ax.text(
            0.5, 0.5, f"[placeholder]\n{placeholder_label}",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=9, color="#666",
        )


def crop_image(img, box):
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    x0, x1 = max(0, x0), min(W, x1)
    y0, y1 = max(0, y0), min(H, y1)
    return img[y0:y1, x0:x1]


def main():
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
    })

    n_rows, n_cols = len(SCENES), 4
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(11.0, 5.2),
        gridspec_kw={"wspace": 0.06, "hspace": 0.18, "left": 0.06, "right": 0.99,
                     "top": 0.92, "bottom": 0.02},
    )
    if n_rows == 1:
        axes = axes[None, :]

    for r, sc in enumerate(SCENES):
        rgb_path  = os.path.join(RAW_DIR, sc["rgb_file"])
        feat_path = os.path.join(RAW_DIR, sc["feat_file"])
        rgb_img,  rgb_ph  = get_image(rgb_path,  f"{sc['name']} RGB")
        feat_img, feat_ph = get_image(feat_path, f"{sc['name']} Feat")

        # If both placeholders share size mismatch with crop box, clamp here
        crop_rgb  = crop_image(rgb_img,  sc["crop_box"])
        crop_feat = crop_image(feat_img, sc["crop_box"])

        titles = COL_TITLES if r == 0 else [None] * 4
        draw_panel(axes[r, 0], rgb_img,  title=titles[0], crop_box=sc["crop_box"],
                   is_placeholder=rgb_ph,  placeholder_label=f"{sc['name']} RGB")
        draw_panel(axes[r, 1], feat_img, title=titles[1], crop_box=sc["crop_box"],
                   is_placeholder=feat_ph, placeholder_label=f"{sc['name']} Feat")
        draw_panel(axes[r, 2], crop_rgb,  title=titles[2],
                   is_placeholder=rgb_ph,  placeholder_label=f"{sc['name']} RGB crop")
        draw_panel(axes[r, 3], crop_feat, title=titles[3],
                   is_placeholder=feat_ph, placeholder_label=f"{sc['name']} Feat crop")

        # Frame the crop panels in the same color as the box for visual link
        for c in (2, 3):
            for s in axes[r, c].spines.values():
                s.set_linewidth(CROP_LW); s.set_color(CROP_COLOR)

        # Row label on the left of column 0
        axes[r, 0].annotate(
            sc["row_label"],
            xy=(0, 0.5), xytext=(-0.18, 0.5),
            xycoords="axes fraction", textcoords="axes fraction",
            ha="center", va="center", rotation=90, fontsize=11,
        )

    fig.savefig(OUT_PNG, dpi=220)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"saved: {OUT_PNG}")
    print(f"saved: {OUT_PDF}")
    print("\nCaption:")
    print(
        "Figure 1. Visualization of the proposed Feature Gaussian scene. "
        "For each scene, we render both the RGB appearance and the corresponding "
        "feature field visualized by PCA. The feature renderings exhibit coherent "
        "spatial structure rather than random noise, indicating that the same "
        "Gaussian representation preserves informative dense features in addition "
        "to scene appearance. The zoomed-in regions further show that local "
        "boundaries and structural patterns remain well organized in feature space "
        "for both indoor and outdoor scenes."
    )


if __name__ == "__main__":
    main()
