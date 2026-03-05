"""
Thay thế Template Matching bằng HOG descriptor + multi-scale sliding window.
HOG capture shape/edge distribution → phù hợp cho line-art / bản vẽ kỹ thuật.

Usage:
    python src/part_detector_hog.py --base base.png --ref ref.png
    python src/part_detector_hog.py --base base.png --ref ref.png --no_vlm
    python src/part_detector_hog.py --base base.png --ref ref.png --api_key AIza...
"""

import argparse, sys, time, json, base64, urllib.request, urllib.error, os, re

GEMINI_API_KEY = ""
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage.feature import hog as sk_hog


# ══════════════════════════════════════════════════════════════════════
#  UTILITIES  (giữ nguyên từ part_detector.py)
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

def img_to_b64(img_bgr, quality=90):
    _, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode()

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
#  STAGE 2 — VLM BATCH VERIFICATION  (giữ nguyên từ part_detector.py)
# ══════════════════════════════════════════════════════════════════════

def crop_candidate(base_img, box, rw_b, rh_b, context_mult=2.0, target_size=512):
    bh, bw = base_img.shape[:2]
    x, y, w, h = box
    MX = int(rw_b * context_mult)
    MY = int(rh_b * context_mult)
    x1 = max(0, x - MX); y1 = max(0, y - MY)
    x2 = min(bw, x + w + MX); y2 = min(bh, y + h + MY)

    img = base_img if len(base_img.shape) == 3 else cv2.cvtColor(base_img, cv2.COLOR_GRAY2BGR)
    crop = img[y1:y2, x1:x2].copy()
    bx, by = x - x1, y - y1
    cv2.rectangle(crop, (bx, by), (bx + w, by + h), (0, 0, 255), 3)

    ch, cw = crop.shape[:2]
    scale = target_size / max(ch, cw)
    new_w, new_h = int(cw * scale), int(ch * scale)
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_size, target_size, 3), 255, np.uint8)
    oy, ox = (target_size - new_h) // 2, (target_size - new_w) // 2
    canvas[oy:oy+new_h, ox:ox+new_w] = resized
    return canvas


def prepare_ref_image(ref_img, target_size=512):
    img = ref_img if len(ref_img.shape) == 3 else cv2.cvtColor(ref_img, cv2.COLOR_GRAY2BGR)
    rh, rw = img.shape[:2]
    scale = target_size / max(rh, rw)
    new_w, new_h = int(rw * scale), int(rh * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_size, target_size, 3), 255, np.uint8)
    oy, ox = (target_size - new_h) // 2, (target_size - new_w) // 2
    canvas[oy:oy+new_h, ox:ox+new_w] = resized
    return canvas


def call_vlm_single(ref_b64, cand_b64, cand_id, ref_description, api_key,
                    positive_b64=None, negative_b64=None):
    system_prompt = f"""You are a strict reviewer of technical/mechanical engineering drawings.
You will receive a REFERENCE part image and a CANDIDATE region image.
The reference part is: "{ref_description}"
Decide if the candidate (inside RED BOX) is the SAME component as the reference.

Rules:
- KEEP only if it is truly the same component (different view/scale/mirror is OK)
- REMOVE if: different component, sub-part, table/text/BOM, empty space, or just similar shape but different function
- A simple rectangle or block without the reference's distinctive features → REMOVE

Reply ONLY with JSON (reason under 15 words):
{{"id": N, "keep": true, "reason": "same part from side view"}}
or
{{"id": N, "keep": false, "reason": "different component"}}"""

    contents = []

    if positive_b64:
        contents.append({
            "role": "user",
            "parts": [
                {"inline_data": {"mime_type": "image/jpeg", "data": ref_b64}},
                {"inline_data": {"mime_type": "image/jpeg", "data": positive_b64}},
                {"text": "Is this candidate the same component as the reference?"}
            ]
        })
        contents.append({
            "role": "model",
            "parts": [{"text": '{"id": 0, "keep": true, "reason": "same component, matching features"}'}]
        })

    if negative_b64:
        contents.append({
            "role": "user",
            "parts": [
                {"inline_data": {"mime_type": "image/jpeg", "data": ref_b64}},
                {"inline_data": {"mime_type": "image/jpeg", "data": negative_b64}},
                {"text": "Is this candidate the same component as the reference?"}
            ]
        })
        contents.append({
            "role": "model",
            "parts": [{"text": '{"id": 0, "keep": false, "reason": "different component, not matching"}'}]
        })

    contents.append({
        "role": "user",
        "parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": ref_b64}},
            {"inline_data": {"mime_type": "image/jpeg", "data": cand_b64}},
            {"text": f"Is candidate #{cand_id} the same component as the reference?"}
        ]
    })

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"maxOutputTokens": 1024, "temperature": 0.1},
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key={api_key}"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read())

    candidate = result.get('candidates', [{}])[0]
    parts = candidate.get('content', {}).get('parts', [])
    text = ""
    for part in parts:
        if 'text' in part and not part.get('thought'):
            text += part['text']
    text = text.strip()

    if not text:
        raw = json.dumps(candidate, ensure_ascii=False)[:300]
        raise ValueError(f"Empty response. finishReason={candidate.get('finishReason','?')} raw={raw}")

    start = text.find('{')
    if start == -1:
        raise ValueError(f"No JSON found: {text[:200]}")

    json_str = text[start:]
    end = json_str.rfind('}')
    if end != -1:
        json_str = json_str[:end+1]
    else:
        if json_str.count('"') % 2 == 1:
            json_str += '"}'
        else:
            json_str += '}'

    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError:
        keep_val = re.search(r'"keep"\s*:\s*(true|false)', text, re.IGNORECASE)
        reason_val = re.search(r'"reason"\s*:\s*"([^"]*)', text)
        parsed = {
            "id": cand_id,
            "keep": keep_val.group(1).lower() == "true" if keep_val else False,
            "reason": reason_val.group(1) if reason_val else "",
        }
        return parsed

    parsed.setdefault("id", cand_id)
    parsed.setdefault("keep", False)
    parsed.setdefault("reason", "")
    return parsed


def describe_reference(ref_b64, api_key):
    prompt = """This image is a REFERENCE PART extracted from a technical/mechanical engineering drawing.

Describe this component in ONE short sentence (max 20 words).
Focus on: what type of mechanical component is this? (e.g. "cross-section of a wheel showing rim, spokes and hub", "threaded hole with center crosshair mark", "hexagonal bolt head", "bearing housing")

Reply with ONLY the description text, nothing else."""

    payload = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": ref_b64}},
            {"text": prompt}
        ]}],
        "generationConfig": {"maxOutputTokens": 100, "temperature": 0.1}
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read())

    parts = result.get('candidates', [{}])[0].get('content', {}).get('parts', [])
    text = ""
    for part in parts:
        if 'text' in part and not part.get('thought'):
            text += part['text']
    return text.strip() or "mechanical component"


def vlm_stage(base_img, ref_img, boxes, scores, rw_b, rh_b,
              api_key, min_confidence=0.60, save_grid_path=None):
    if not boxes: return [], [], []

    n = len(boxes)

    ref_resized = prepare_ref_image(ref_img)
    ref_b64 = img_to_b64(ref_resized, quality=92)

    print(f"\n[VLM] Step 1: Analyzing reference part...")
    try:
        ref_desc = describe_reference(ref_b64, api_key)
    except Exception as e:
        print(f"[VLM] Failed to describe ref: {e}")
        ref_desc = "mechanical component"
    print(f'[VLM] Reference = "{ref_desc}"')

    print(f"[VLM] Step 2: Building few-shot examples...")
    pos_img = crop_candidate(base_img, boxes[0], rw_b, rh_b)
    positive_b64 = img_to_b64(pos_img, quality=92)

    neg_idx = len(boxes) - 1
    neg_img = crop_candidate(base_img, boxes[neg_idx], rw_b, rh_b)
    negative_b64 = img_to_b64(neg_img, quality=92)
    print(f"[VLM] Positive example: #{1} (score={scores[0]:.3f})")
    print(f"[VLM] Negative example: #{neg_idx+1} (score={scores[neg_idx]:.3f})")

    print(f"[VLM] Step 3: Verifying {n} candidates...\n")

    if save_grid_path:
        debug_dir = Path(save_grid_path).parent / "vlm_debug"
        debug_dir.mkdir(exist_ok=True)
        cv2.imwrite(str(debug_dir / "ref.jpg"), ref_resized)
        cv2.imwrite(str(debug_dir / "fewshot_positive.jpg"), pos_img)
        cv2.imwrite(str(debug_dir / "fewshot_negative.jpg"), neg_img)

    vlm_results = []
    print(f"  {'#':>3}  {'verdict':>8}  reason")
    print("  " + "─" * 62)

    verified_boxes = []
    verified_scores = []

    for i, ((x, y, w, h), hog_score) in enumerate(zip(boxes, scores)):
        cand_id = i + 1
        cand_img = crop_candidate(base_img, [x, y, w, h], rw_b, rh_b)
        cand_b64 = img_to_b64(cand_img, quality=92)

        if save_grid_path:
            cv2.imwrite(str(debug_dir / f"cand_{cand_id:02d}.jpg"), cand_img)

        try:
            item = call_vlm_single(
                ref_b64, cand_b64, cand_id, ref_desc, api_key,
                positive_b64=positive_b64,
                negative_b64=negative_b64,
            )
        except urllib.error.HTTPError as e:
            print(f"  #{cand_id:>2}  ERROR   HTTP {e.code}")
            try: e.read()
            except: pass
            continue
        except Exception as e:
            print(f"  #{cand_id:>2}  ERROR   {e}")
            continue

        vlm_results.append(item)
        keep = item.get('keep', False)
        reason = item.get('reason', '')
        sym = "✓ KEEP " if keep else "✗ REMOVE"
        print(f"  #{cand_id:>2}  {sym}  {reason}")

        if keep:
            verified_boxes.append(boxes[i])
            verified_scores.append(hog_score)

    print(f"\n[VLM] Accepted: {len(verified_boxes)} / {n}")
    return verified_boxes, verified_scores, vlm_results


# ══════════════════════════════════════════════════════════════════════
#  VISUALIZATION  (giữ nguyên)
# ══════════════════════════════════════════════════════════════════════

def draw_results(base_img, ref_img, boxes, scores, output_path, vlm_results=None):
    base_rgb = cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB)
    ref_rgb  = cv2.cvtColor(ref_img,  cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(18, 9), facecolor="#0d1117")
    gs  = fig.add_gridspec(1, 2, width_ratios=[1, 3], wspace=0.04)

    ax_r = fig.add_subplot(gs[0])
    ax_r.imshow(ref_rgb); ax_r.axis("off")
    ax_r.set_title("Reference Part", color="#58a6ff", fontsize=12, fontweight="bold", pad=8)
    for sp in ax_r.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#58a6ff"); sp.set_linewidth(2)
    stage = "HOG + VLM" if vlm_results else "HOG only"
    ax_r.text(0.5, -0.04, stage, transform=ax_r.transAxes,
              ha="center", color="#8b949e", fontsize=9)

    ax_b = fig.add_subplot(gs[1])
    ax_b.imshow(base_rgb); ax_b.axis("off")
    ax_b.set_title(f"Detected Matches  ({len(boxes)} found)  [{stage}]",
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


def print_table(boxes, scores, vlm_results=None):
    reasons = {}
    if vlm_results:
        for item in vlm_results:
            if item.get('keep'):
                reasons[item['id']-1] = item.get('reason','')
    print("\n" + "═"*76)
    print(f"  {'#':<4} {'Score':>7}   {'x':>5} {'y':>5}   {'w':>4} {'h':>4}   VLM reason")
    print("─"*76)
    for i,((x,y,w,h),s) in enumerate(
            sorted(zip(boxes,scores),key=lambda t:t[1],reverse=True),1):
        print(f"  {i:<4} {s:>7.4f}   {x:>5} {y:>5}   {w:>4} {h:>4}   {reasons.get(i-1,'')}")
    print("═"*76 + "\n")


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Part Detector v7 — HOG + Sliding Window + VLM Verify",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("--base",    required=True)
    p.add_argument("--ref",     required=True)
    p.add_argument("--output",  default="output_detection_hog.png")
    p.add_argument("--api_key", default=None,
        help="Google Gemini API key (hoặc env GEMINI_API_KEY)")
    g = p.add_argument_group("Detection")
    g.add_argument("--top_k",    type=int,   default=15,
        help="Số candidates từ HOG gửi VLM (default: 15)")
    g.add_argument("--wide_thr", type=float, default=0.50,
        help="HOG cosine similarity threshold (default: 0.50)")
    g.add_argument("--nms_iou",  type=float, default=0.35)
    g.add_argument("--vlm_conf", type=float, default=0.60,
        help="Min VLM confidence để accept (default: 0.60)")
    g.add_argument("--stride",   type=float, default=0.25,
        help="Stride ratio cho sliding window (default: 0.25). "
             "Nhỏ hơn → chính xác hơn, chậm hơn.")
    g.add_argument("--no_vlm",   action="store_true",
        help="Chỉ HOG, không gọi VLM")
    g.add_argument("--save_grid", action="store_true",
        help="Lưu ref + candidate crops vào vlm_debug/ để debug")
    return p.parse_args()


def main():
    args = parse_args()
    api_key = (
        args.api_key
        or (GEMINI_API_KEY if GEMINI_API_KEY != "YOUR_GEMINI_API_KEY_HERE" else None)
        or os.environ.get("GEMINI_API_KEY")
    )
    if not api_key and not args.no_vlm:
        print("[ERROR] Cần API key:")
        print("  Điền GEMINI_API_KEY ở đầu file part_detector_hog.py")
        print("  hoặc --api_key AIza...")
        print("  hoặc --no_vlm")
        sys.exit(1)

    for attr in ("base", "ref"):
        if not Path(getattr(args, attr)).exists():
            print(f"[ERROR] File không tồn tại: {getattr(args, attr)}")
            sys.exit(1)

    print(f"\n{'═'*62}")
    print(f"  Part Detector v7  —  HOG + {'VLM' if not args.no_vlm else 'only'}")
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

    vlm_results = None

    if args.no_vlm:
        # Smart cliff filter khi không dùng VLM
        def smart_cliff(sc, decay=0.52, min_gap=0.28):
            if not sc: return 0
            above = [s for s in sc if s >= sc[0] * decay]
            for k in range(len(above)-1):
                if (above[k]-above[k+1])/(above[k]+1e-6) >= min_gap:
                    return k+1
            return len(above)
        c = smart_cliff(scores)
        boxes = boxes[:c]
        scores = scores[:c]

    elif boxes:
        # Stage 2: VLM
        grid_path = (Path(args.output).parent / "vlm_grid.jpg") if args.save_grid else None
        t2 = time.time()
        boxes, scores, vlm_results = vlm_stage(
            base_img, ref_img, boxes, scores, rw_b, rh_b,
            api_key=api_key,
            min_confidence=args.vlm_conf,
            save_grid_path=grid_path)
        print(f"[TIME] VLM: {time.time()-t2:.1f}s")

    print(f"[TIME] Total: {time.time()-t_total:.1f}s")

    if not boxes:
        print("\n[WARN] Không tìm thấy match nào.")
        print("  --wide_thr 0.40   (HOG threshold thấp hơn)")
        print("  --vlm_conf 0.45   (VLM confidence thấp hơn)")
        print("  --top_k 20        (gửi nhiều candidates hơn)")
        print("  --stride 0.15     (stride nhỏ hơn, scan kỹ hơn)")
        sys.exit(0)

    print_table(boxes, scores, vlm_results)
    draw_results(base_img, ref_img, boxes, scores, args.output, vlm_results)
    print("[DONE] ✓\n")


if __name__ == "__main__":
    main()
