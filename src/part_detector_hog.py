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
#  STAGE 1 — HOG + SLIDING WINDOW
# ══════════════════════════════════════════════════════════════════════

HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm='L2-Hys',
)


def compute_hog(gray_img):
    """Tính HOG descriptor cho một ảnh grayscale."""
    feat = sk_hog(gray_img, **HOG_PARAMS, feature_vector=True)
    return feat


def find_best_scale_hog(base_e, ref_e, steps=60):
    """
    Tìm scale tốt nhất bằng cách so sánh HOG descriptor
    của ref (đã resize) với patch trung tâm của base.
    Trả về (best_score, best_scale, rw, rh).
    """
    rh0, rw0 = ref_e.shape[:2]
    bh, bw = base_e.shape[:2]
    best = (0.0, 0.25, 20, 20)

    for scale in np.linspace(0.05, 0.85, steps):
        rw = max(16, int(rw0 * scale))
        rh = max(16, int(rh0 * scale))
        if rw >= bw - 1 or rh >= bh - 1:
            continue
        # Cần ít nhất 2 cells mỗi chiều cho HOG
        if rw < 16 or rh < 16:
            continue

        ref_s = cv2.resize(ref_e, (rw, rh), interpolation=cv2.INTER_AREA)

        # Template matching nhanh để tìm vị trí best match cho scale này
        result = cv2.matchTemplate(base_e, ref_s, cv2.TM_CCOEFF_NORMED)
        _, mx, _, max_loc = cv2.minMaxLoc(result)
        px, py = max_loc

        patch = base_e[py:py+rh, px:px+rw]
        if patch.shape[0] != rh or patch.shape[1] != rw:
            continue

        # So sánh HOG
        hog_ref = compute_hog(ref_s)
        hog_patch = compute_hog(patch)

        # Cosine similarity
        dot = np.dot(hog_ref, hog_patch)
        norm = (np.linalg.norm(hog_ref) * np.linalg.norm(hog_patch)) + 1e-8
        sim = dot / norm

        if sim > best[0]:
            best = (sim, scale, rw, rh)

    return best


def hog_sliding_window(base_e, ref_e, ref_hog, win_w, win_h,
                       stride_ratio=0.25, score_thr=0.5):
    """
    Sliding window trên base image, tính HOG similarity với ref.
    stride_ratio: stride = win_size * ratio (nhỏ hơn → chính xác hơn, chậm hơn).
    Trả về list of (x, y, w, h, score).
    """
    bh, bw = base_e.shape[:2]
    stride_x = max(4, int(win_w * stride_ratio))
    stride_y = max(4, int(win_h * stride_ratio))

    ref_norm = np.linalg.norm(ref_hog)
    if ref_norm < 1e-8:
        return []

    hits = []
    for y in range(0, bh - win_h + 1, stride_y):
        for x in range(0, bw - win_w + 1, stride_x):
            patch = base_e[y:y+win_h, x:x+win_w]
            patch_hog = compute_hog(patch)

            dot = np.dot(ref_hog, patch_hog)
            patch_norm = np.linalg.norm(patch_hog)
            if patch_norm < 1e-8:
                continue
            sim = dot / (ref_norm * patch_norm)

            if sim >= score_thr:
                hits.append((x, y, win_w, win_h, float(sim)))

    return hits


def hog_stage(base_img, ref_img, wide_thr=0.50, nms_iou=0.35, top_k=15):
    """
    Stage 1: HOG + multi-scale sliding window → top-K candidates.
    Returns: (boxes_xywh, hog_scores, rw_b, rh_b)
    """
    base_e = enhance(to_gray(base_img))
    ref_e  = enhance(to_gray(ref_img))
    bh, bw = base_e.shape[:2]
    rh0, rw0 = ref_e.shape[:2]

    # Step 1: Tìm best scale
    print("[HOG] Scale sweep...")
    best_score, best_scale, rw_b, rh_b = find_best_scale_hog(base_e, ref_e)
    print(f"[HOG] Best scale={best_scale:.3f}  HOG_sim={best_score:.4f}  size=({rw_b}x{rh_b})")

    if best_score < 0.40:
        print("[WARN] HOG similarity thấp — ref có thể không phù hợp.")

    # Step 2: Multi-scale sliding window quanh best_scale
    low  = max(0.04, best_scale * 0.85)
    high = min(0.90, best_scale * 1.15)
    n_scales = 8

    # Compute ref HOG tại best scale
    ref_best = cv2.resize(ref_e, (rw_b, rh_b), interpolation=cv2.INTER_AREA)
    ref_hog_best = compute_hog(ref_best)

    print(f"[HOG] Scanning {n_scales} scales  [{low:.3f} → {high:.3f}]  thr={wide_thr}")

    all_hits = []
    for scale in np.linspace(low, high, n_scales):
        rw = max(16, int(rw0 * scale))
        rh = max(16, int(rh0 * scale))
        if rw >= bw or rh >= bh:
            continue

        ref_s = cv2.resize(ref_e, (rw, rh), interpolation=cv2.INTER_AREA)
        ref_hog_s = compute_hog(ref_s)

        # Stride tỉ lệ với kích thước window — cân bằng tốc độ/chính xác
        hits = hog_sliding_window(
            base_e, ref_e, ref_hog_s, rw, rh,
            stride_ratio=0.25, score_thr=wide_thr
        )
        all_hits.extend(hits)
        if hits:
            print(f"  scale={scale:.3f}  win=({rw}x{rh})  hits={len(hits)}")

    print(f"[HOG] Raw hits: {len(all_hits)}")

    if not all_hits:
        return [], [], rw_b, rh_b

    boxes  = [[h[0], h[1], h[2], h[3]] for h in all_hits]
    scores = [h[4] for h in all_hits]

    # NMS
    boxes, scores = nms_xywh(boxes, scores, iou_thr=nms_iou)

    # Top-K
    order  = np.argsort(scores)[::-1][:top_k]
    boxes  = [boxes[i]  for i in order]
    scores = [scores[i] for i in order]

    print(f"[HOG] After NMS → {len(boxes)} candidates")
    for i, ((x, y, w, h), s) in enumerate(zip(boxes, scores), 1):
        print(f"         #{i:2d}  hog={s:.3f}  pos=({x},{y})")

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
    ax_r.text(0.5, -0.04, "HOG", transform=ax_r.transAxes,
              ha="center", color="#8b949e", fontsize=9)

    ax_b = fig.add_subplot(gs[1])
    ax_b.imshow(base_rgb); ax_b.axis("off")
    ax_b.set_title(f"Detected Matches  ({len(boxes)} found)  [HOG]",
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
        description="Part Detector — HOG + Sliding Window",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("--base",    required=True)
    p.add_argument("--ref",     required=True)
    p.add_argument("--output",  default="output_detection_hog.png")
    g = p.add_argument_group("Detection")
    g.add_argument("--top_k",    type=int,   default=30,
        help="Số candidates tối đa (default: 30)")
    g.add_argument("--wide_thr", type=float, default=0.50,
        help="HOG cosine similarity threshold (default: 0.50)")
    g.add_argument("--nms_iou",  type=float, default=0.35)
    g.add_argument("--stride",   type=float, default=0.25,
        help="Stride ratio cho sliding window (default: 0.25). "
             "Nhỏ hơn → chính xác hơn, chậm hơn.")
    return p.parse_args()


def main():
    args = parse_args()

    for attr in ("base", "ref"):
        if not Path(getattr(args, attr)).exists():
            print(f"[ERROR] File không tồn tại: {getattr(args, attr)}")
            sys.exit(1)

    print(f"\n{'═'*62}")
    print(f" Technical Drawing Detection — HOG")
    print(f"{'═'*62}")

    t_total = time.time()
    base_img = load_cv2(args.base)
    ref_img  = load_cv2(args.ref)

    # Stage 1: HOG
    t1 = time.time()
    boxes, scores, rw_b, rh_b = hog_stage(
        base_img, ref_img,
        wide_thr=args.wide_thr,
        nms_iou=args.nms_iou,
        top_k=args.top_k)
    print(f"[TIME] HOG: {time.time()-t1:.1f}s")

    # Smart cliff filter
    c = smart_cliff(scores)
    boxes = boxes[:c]
    scores = scores[:c]

    print(f"[TIME] Total: {time.time()-t_total:.1f}s")

    if not boxes:
        print("\n[WARN] Không tìm thấy match nào.")
        print("  --wide_thr 0.40   (HOG threshold thấp hơn)")
        print("  --top_k 20        (gửi nhiều candidates hơn)")
        print("  --stride 0.15     (stride nhỏ hơn, scan kỹ hơn)")
        sys.exit(0)

    print_table(boxes, scores)
    draw_results(base_img, ref_img, boxes, scores, args.output)
    print("[DONE] ✓\n")


if __name__ == "__main__":
    main()
