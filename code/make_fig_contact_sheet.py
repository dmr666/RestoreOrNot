# -*- coding: utf-8 -*-
"""Fig. 1 · degradation contact sheet with the corrected oracle inverse.

Columns: clean | defocus L2 | motion L2 | low-light+noise L2 | haze L2 |
         blind DCP on haze L2 | oracle inverse (registered Wiener, true kernel, defocus L2)

Rows: one GC10 image (320-px crop around its annotated defects) and one NEU image
(200-px full frame, upscaled for print). Levels are calibrated per dataset, so L2 is not
the same pixel operation in the two rows. Grayscale-safe layout, 300 dpi.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_common as LC        # noqa: E402
import degrade as DG             # noqa: E402
import restore as RS             # noqa: E402

OUT = LC.OUT / "contact_sheet_degradations.png"
CROP = 320        # GC10 window, centred on the annotation centroid (was 640: panels too small)
NEU_UP = 1.6      # NEU is only 200x200; upscale so both rows read at the same size


def pick(dataset: str):
    """Pick a defect-rich frame and return (image, crop_box or None)."""
    imgdir = LC.CLEAN[dataset] / "val" / "images"
    lbldir = LC.CLEAN[dataset] / "val" / "labels"
    best, best_n, best_lbl = None, -1, None
    for p in sorted(imgdir.iterdir()):
        lbl = lbldir / f"{p.stem}.txt"
        n = sum(1 for _ in open(lbl, encoding="utf-8")) if lbl.exists() else 0
        if n > best_n:
            best, best_n, best_lbl = p, n, lbl
    bgr = cv2.imdecode(np.fromfile(str(best), np.uint8), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    if max(H, W) <= 400:                      # NEU: full frame
        return bgr, None
    xs, ys = [], []
    for line in open(best_lbl, encoding="utf-8"):
        parts = line.split()
        if len(parts) >= 5:
            xs.append(float(parts[1]) * W); ys.append(float(parts[2]) * H)
    cx, cy = (float(np.mean(xs)), float(np.mean(ys))) if xs else (W / 2, H / 2)
    h = CROP // 2
    x0 = int(min(max(cx - h, 0), W - CROP)); y0 = int(min(max(cy - h, 0), H - CROP))
    return bgr, (x0, y0, x0 + CROP, y0 + CROP)


def crop(img, box):
    if box is None:
        return img
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def panels(dataset: str):
    bgr, box = pick(dataset)
    out = [crop(bgr, box)]
    for fam in ("defocus", "motion", "lowlight_noise", "haze"):
        out.append(crop(DG.degrade(bgr.copy(), fam, 2, name="sheet", dataset=dataset), box))
    out.append(crop(RS.restore(DG.degrade(bgr.copy(), "haze", 2, name="sheet",
                                        dataset=dataset), "dehaze_dcp", "haze", 2, dataset), box))
    out.append(crop(RS.restore(DG.degrade(bgr.copy(), "defocus", 2, name="sheet",
                                         dataset=dataset), "oracle_wiener_1e-2",
                               "defocus", 2, dataset), box))
    out = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in out]
    if box is None and NEU_UP != 1.0:
        out = [cv2.resize(x, None, fx=NEU_UP, fy=NEU_UP, interpolation=cv2.INTER_CUBIC) for x in out]
    return out


def main() -> None:
    gc10 = panels("gc10")
    neu = panels("neu")

    fig, axes = plt.subplots(2, 7, figsize=(7.2, 2.35), dpi=300)
    for row, imgs in enumerate((gc10, neu)):
        for col, im in enumerate(imgs):
            ax = axes[row, col]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.5)
    for col, t in enumerate(["clean", "defocus L2", "motion L2", "low-light\n+noise L2",
                             "haze L2", "blind DCP\n(haze L2)", "oracle inverse\n(defocus L2)"]):
        axes[0, col].set_title(t, fontsize=6.2, pad=2)
    axes[0, 0].set_ylabel(f"GC10 ({CROP} px crop)", fontsize=6)
    axes[1, 0].set_ylabel("NEU (200 px frame)", fontsize=6)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
