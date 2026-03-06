import sys, os, time, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cv2
import numpy as np
import gradio as gr

from part_detector_hog import (
    load_cv2, hog_stage, vlm_stage, draw_results, print_table,
)


def detect(
    base_image,
    ref_image,
    wide_thr,
    nms_iou,
    top_k,
    stride,
    no_vlm,
    api_key,
):
    """Run detection pipeline, return result image + logs."""
    if base_image is None or ref_image is None:
        return None, "Please upload both Base image and Reference image."

    # Gradio returns numpy RGB -> convert to BGR for OpenCV
    base_img = cv2.cvtColor(base_image, cv2.COLOR_RGB2BGR)
    ref_img = cv2.cvtColor(ref_image, cv2.COLOR_RGB2BGR)

    # Check API key when using VLM
    effective_key = api_key.strip() if api_key else os.environ.get("GEMINI_API_KEY", "")
    if not no_vlm and not effective_key:
        return None, (
            "[ERROR] Gemini API key required for VLM verification.\n"
            "Enter an API key or enable 'HOG only (skip VLM)'."
        )

    logs = []

    def log(msg):
        logs.append(msg)

    t_total = time.time()

    # Stage 1: HOG
    log(f"[HOG] Starting detection...")
    log(f"  wide_thr={wide_thr}, nms_iou={nms_iou}, top_k={top_k}, stride={stride}")
    t1 = time.time()
    boxes, scores, rw_b, rh_b = hog_stage(
        base_img, ref_img,
        wide_thr=wide_thr,
        nms_iou=nms_iou,
        top_k=int(top_k),
    )
    log(f"[HOG] Done — {len(boxes)} candidates ({time.time()-t1:.1f}s)")

    vlm_results = None

    if no_vlm:
        # Smart cliff filter
        def smart_cliff(sc, decay=0.52, min_gap=0.28):
            if not sc:
                return 0
            above = [s for s in sc if s >= sc[0] * decay]
            for k in range(len(above) - 1):
                if (above[k] - above[k + 1]) / (above[k] + 1e-6) >= min_gap:
                    return k + 1
            return len(above)

        c = smart_cliff(scores)
        boxes = boxes[:c]
        scores = scores[:c]
        log(f"[HOG] After cliff filter -> {len(boxes)} matches")

    elif boxes:
        # Stage 2: VLM
        log(f"[VLM] Verifying {len(boxes)} candidates...")
        t2 = time.time()
        boxes, scores, vlm_results = vlm_stage(
            base_img, ref_img, boxes, scores, rw_b, rh_b,
            api_key=effective_key,
        )
        log(f"[VLM] Done — {len(boxes)} verified ({time.time()-t2:.1f}s)")

    log(f"[TOTAL] {time.time()-t_total:.1f}s")

    if not boxes:
        log("\n[WARN] No matches found.")
        log("  Try lowering wide_thr or increasing top_k.")
        return None, "\n".join(logs)

    # Result table
    log(f"\n{'='*60}")
    log(f"  {'#':<4} {'Score':>7}   {'x':>5} {'y':>5}   {'w':>4} {'h':>4}")
    log("-" * 60)
    for i, ((x, y, w, h), s) in enumerate(
        sorted(zip(boxes, scores), key=lambda t: t[1], reverse=True), 1
    ):
        log(f"  {i:<4} {s:>7.4f}   {x:>5} {y:>5}   {w:>4} {h:>4}")
    log("=" * 60)

    # Draw results
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        output_path = f.name

    draw_results(base_img, ref_img, boxes, scores, output_path, vlm_results)

    # Read back result image -> RGB for Gradio
    result_img = cv2.imread(output_path)
    result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
    os.unlink(output_path)

    return result_rgb, "\n".join(logs)


# -- Gradio UI ---------------------------------------------------------------

with gr.Blocks(title="Part Detector HOG") as demo:
    gr.Markdown(
        "# Technical Drawing Detection\n"
        "Upload a **Base image** (full drawing) and a **Reference image** (part to find), "
        "adjust parameters, then click **Detect**."
    )

    with gr.Row():
        with gr.Column(scale=1):
            base_input = gr.Image(
                label="Base Image (full drawing)",
                type="numpy",
                height=300,
            )
        with gr.Column(scale=1):
            ref_input = gr.Image(
                label="Reference Image (part to find)",
                type="numpy",
                height=300,
            )

    with gr.Accordion("Detection Parameters", open=True):
        with gr.Row():
            wide_thr = gr.Slider(
                minimum=0.1, maximum=0.95, value=0.50, step=0.05,
                label="HOG Threshold (wide_thr)",
                info="HOG cosine similarity threshold. Lower = more candidates.",
            )
            nms_iou = gr.Slider(
                minimum=0.1, maximum=0.8, value=0.35, step=0.05,
                label="NMS IoU",
                info="IoU threshold for Non-Max Suppression.",
            )
        with gr.Row():
            top_k = gr.Slider(
                minimum=5, maximum=50, value=30, step=1,
                label="Top K",
                info="Max number of HOG candidates sent to VLM.",
            )
            stride = gr.Slider(
                minimum=0.05, maximum=0.5, value=0.25, step=0.05,
                label="Stride Ratio",
                info="Stride = window_size * ratio. Smaller = more precise but slower.",
            )

    with gr.Accordion("VLM Settings", open=False):
        with gr.Row():
            no_vlm = gr.Checkbox(
                label="HOG only (skip VLM)",
                value=False,
                info="Skip VLM verification, use HOG results only.",
            )
            api_key = gr.Textbox(
                label="Gemini API Key",
                type="password",
                placeholder="AIza... (or set env GEMINI_API_KEY)",
                info="Leave empty if GEMINI_API_KEY env var is set.",
            )

    detect_btn = gr.Button("Detect", variant="primary", size="lg")

    with gr.Row():
        result_output = gr.Image(label="Detection Result", height=500)

    log_output = gr.Textbox(
        label="Logs",
        lines=12,
        max_lines=30,
        interactive=False,
    )

    detect_btn.click(
        fn=detect,
        inputs=[base_input, ref_input, wide_thr, nms_iou, top_k, stride, no_vlm, api_key],
        outputs=[result_output, log_output],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
