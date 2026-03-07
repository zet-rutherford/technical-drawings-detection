import argparse, sys, time, os

from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage.feature import hog as sk_hog


# ══════════════════════════════════════════════════════════════════════
#  UTILITIES
# ══════════════════════════════════════════════════════════════════════

def load_cv2(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    return img

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

def enhance(gray):
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(gray)

def nms_xywh(boxes, scores, iou_thr=0.35):
    if not boxes: return [], []
    boxes  = np.array(boxes,  dtype=float)
    scores = np.array(scores, dtype=float)
    x1=boxes[:,0]; y1=boxes[:,1]; x2=x1+boxes[:,2]; y2=y1+boxes[:,3]
    areas=boxes[:,2]*boxes[:,3]; order=np.argsort(scores)[::-1]; keep=[]
    while len(order):
        i=order[0]; keep.append(i)
        ix1=np.maximum(x1[i],x1[order[1:]]); iy1=np.maximum(y1[i],y1[order[1:]])
        ix2=np.minimum(x2[i],x2[order[1:]]); iy2=np.minimum(y2[i],y2[order[1:]])
        inter=np.maximum(0,ix2-ix1)*np.maximum(0,iy2-iy1)
        iou=inter/(areas[i]+areas[order[1:]]-inter+1e-6)
        order=order[1:][iou<iou_thr]
    return boxes[keep].astype(int).tolist(), scores[keep].tolist()


def smart_cliff(sc, decay=0.52, min_gap=0.28):
    if not sc: return 0
    above = [s for s in sc if s >= sc[0] * decay]
    for k in range(len(above)-1):
        if (above[k]-above[k+1])/(above[k]+1e-6) >= min_gap:
            return k+1
    return len(above)


# ══════════════════════════════════════════════════════════════════════
#  STAGE 1 — TEMPLATE MATCHING
# ══════════════════════════════════════════════════════════════════════

def find_best_scale(base_e, ref_e, steps=80):
    rh0, rw0 = ref_e.shape[:2]; bh, bw = base_e.shape[:2]
    best = (0, 0.25, 20, 20)
    for scale in np.linspace(0.05, 0.85, steps):
        rw = max(6, int(rw0*scale)); rh = max(6, int(rh0*scale))
        if rw >= bw-1 or rh >= bh-1: continue
        ref_s = cv2.resize(ref_e, (rw, rh), interpolation=cv2.INTER_AREA)
        res   = cv2.matchTemplate(base_e, ref_s, cv2.TM_CCOEFF_NORMED)
        mx    = float(res.max())
        if mx > best[0]: best = (mx, scale, rw, rh)
    return best   # (score, scale, rw, rh)


def tm_stage(base_img, ref_img, wide_thr=0.25, nms_iou=0.35, top_k=15):
    """
    Stage 1: Template matching → top-K candidates.
    Returns: (boxes_xywh, tm_scores, rw_b, rh_b)
    """
    base_e = enhance(to_gray(base_img))
    ref_e  = enhance(to_gray(ref_img))
    bh, bw = base_e.shape[:2]
    rh0, rw0 = ref_e.shape[:2]

    print("[TM] Scale sweep...")
    best_score, best_scale, rw_b, rh_b = find_best_scale(base_e, ref_e)
    print(f"[TM] Best scale={best_scale:.3f}  TM={best_score:.4f}  size=({rw_b}×{rh_b})")

    if best_score < 0.25:
        print("[WARN] TM score thấp — ref có thể không phải line art.")

    low  = max(0.04, best_scale * 0.80)
    high = min(0.90, best_scale * 1.20)

    raw = {}
    for scale in np.linspace(low, high, 30):
        rw = max(6, int(rw0*scale)); rh = max(6, int(rh0*scale))
        if rw >= bw or rh >= bh: continue
        ref_s  = cv2.resize(ref_e, (rw, rh), interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(base_e, ref_s, cv2.TM_CCOEFF_NORMED)
        k_h = max(3, rh//2); k_w = max(3, rw//2)
        r_u8    = ((result-result.min())/(result.max()-result.min()+1e-6)*255).astype(np.uint8)
        dilated = cv2.dilate(r_u8, np.ones((k_h, k_w), np.uint8))
        locs    = np.where((r_u8==dilated) & (result >= wide_thr))
        for (y, x) in zip(*locs):
            key  = (int(x), int(y), int(rw), int(rh))
            tm_s = float(result[y, x])
            if key not in raw or raw[key] < tm_s: raw[key] = tm_s

    print(f"[TM] Raw local maxima: {len(raw)}")

    boxes  = [list(k) for k in raw.keys()]
    scores = list(raw.values())
    boxes, scores = nms_xywh(boxes, scores, iou_thr=nms_iou)

    order  = np.argsort(scores)[::-1][:top_k]
    boxes  = [boxes[i]  for i in order]
    scores = [scores[i] for i in order]

    print(f"[TM] After NMS → {len(boxes)} candidates")
    for i, ((x,y,w,h), s) in enumerate(zip(boxes, scores), 1):
        print(f"         #{i:2d}  tm={s:.3f}  pos=({x},{y})")

    return boxes, scores, rw_b, rh_b


# ══════════════════════════════════════════════════════════════════════
#  VISUALIZATION
# ══════════════════════════════════════════════════════════════════════

def draw_results(base_img, ref_img, boxes, scores, output_path):
    base_rgb = cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB)
    ref_rgb  = cv2.cvtColor(ref_img,  cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(18, 9), facecolor="#0d1117")
    gs  = fig.add_gridspec(1, 2, width_ratios=[1, 3], wspace=0.04)

    ax_r = fig.add_subplot(gs[0])
    ax_r.imshow(ref_rgb); ax_r.axis("off")
    ax_r.set_title("Reference Part", color="#58a6ff", fontsize=12, fontweight="bold", pad=8)
    for sp in ax_r.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#58a6ff"); sp.set_linewidth(2)
    ax_r.text(0.5, -0.04, "TM", transform=ax_r.transAxes,
              ha="center", color="#8b949e", fontsize=9)

    ax_b = fig.add_subplot(gs[1])
    ax_b.imshow(base_rgb); ax_b.axis("off")
    ax_b.set_title(f"Detected Matches  ({len(boxes)} found)  [TM]",
                   color="#58a6ff", fontsize=12, fontweight="bold", pad=8)

    s_arr = np.array(scores) if scores else np.array([0.5])
    cmap  = plt.cm.RdYlGn
    norm  = plt.Normalize(vmin=max(0, s_arr.min()-0.05), vmax=1.0)

    for rank, ((x,y,w,h), score) in enumerate(
            sorted(zip(boxes, scores), key=lambda t: t[1], reverse=True), 1):
        color = cmap(norm(score))
        ax_b.add_patch(mpatches.Rectangle(
            (x,y), w, h, linewidth=2.5,
            edgecolor=color, facecolor=(*color[:3], 0.15), zorder=3))
        by = y-18 if y>25 else y+h+5
        ax_b.text(x+w/2, by, f"#{rank}  {score:.2f}",
                  ha="center", va="bottom", color="white",
                  fontsize=8, fontweight="bold", zorder=4,
                  bbox=dict(boxstyle="round,pad=0.3",
                            facecolor=(*color[:3], 0.88), edgecolor="none"))

    sm   = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax_b, fraction=0.02, pad=0.01)
    cbar.set_label("Score", color="#8b949e", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#8b949e")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8b949e", fontsize=8)

    plt.savefig(str(output_path), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[INFO] Result → {output_path}")


def print_table(boxes, scores):
    print("\n" + "═"*66)
    print(f"  {'#':<4} {'Score':>7}   {'x':>5} {'y':>5}   {'w':>4} {'h':>4}")
    print("─"*66)
    for i,((x,y,w,h),s) in enumerate(
            sorted(zip(boxes,scores),key=lambda t:t[1],reverse=True),1):
        print(f"  {i:<4} {s:>7.4f}   {x:>5} {y:>5}   {w:>4} {h:>4}")
    print("═"*66 + "\n")


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Part Detector — Template Matching",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("--base",    required=True)
    p.add_argument("--ref",     required=True)
    p.add_argument("--output",  default="output_detection.png")
    g = p.add_argument_group("Detection")
    g.add_argument("--top_k",    type=int,   default=15,
        help="Số candidates tối đa (default: 15)")
    g.add_argument("--wide_thr", type=float, default=0.25,
        help="TM threshold (default: 0.25). Hạ để bắt occluded parts.")
    g.add_argument("--nms_iou",  type=float, default=0.35)
    return p.parse_args()


def main():
    args = parse_args()

    for attr in ("base", "ref"):
        if not Path(getattr(args, attr)).exists():
            print(f"[ERROR] File không tồn tại: {getattr(args, attr)}")
            sys.exit(1)

    print(f"\n{'═'*62}")
    print(f"  Part Detector — Template Matching")
    print(f"{'═'*62}")

    t_total = time.time()
    base_img = load_cv2(args.base)
    ref_img  = load_cv2(args.ref)

    # Stage 1: TM
    t1 = time.time()
    boxes, scores, rw_b, rh_b = tm_stage(
        base_img, ref_img,
        wide_thr=args.wide_thr,
        nms_iou=args.nms_iou,
        top_k=args.top_k)
    print(f"[TIME] TM: {time.time()-t1:.1f}s")

    # Smart cliff filter
    c = smart_cliff(scores)
    boxes = boxes[:c]
    scores = scores[:c]

    print(f"[TIME] Total: {time.time()-t_total:.1f}s")

    if not boxes:
        print("\n[WARN] Không tìm thấy match nào.")
        print("  --wide_thr 0.20   (TM threshold thấp hơn)")
        print("  --top_k 20        (gửi nhiều candidates hơn)")
        sys.exit(0)

    print_table(boxes, scores)
    draw_results(base_img, ref_img, boxes, scores, args.output)
    print("[DONE] ✓\n")


if __name__ == "__main__":
    main()
