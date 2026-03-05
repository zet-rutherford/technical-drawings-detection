# Technical Drawing Part Detector

Tìm các chi tiết (part) giống nhau trong bản vẽ kỹ thuật cơ khí.

## Cài đặt

```bash
pip install opencv-python-headless scikit-image matplotlib numpy
```

## Sử dụng

Có 2 phiên bản:

| File | Stage 1 | Mô tả |
|------|---------|-------|
| `part_detector.py` | Template Matching | Nhanh, ổn định |
| `part_detector_hog.py` | HOG + Sliding Window | Nhận dạng shape tốt hơn cho line art |

### Template Matching (part_detector.py)

```bash
# Đầy đủ: TM + VLM verify
python src/part_detector.py --base img_infer/base2.png --ref img_infer/ref2_1.png

# Chỉ TM, không cần API key
python src/part_detector.py --base img_infer/base2.png --ref img_infer/ref2_1.png --no_vlm
```

**Tham số:**

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `--base` | (bắt buộc) | Ảnh bản vẽ gốc |
| `--ref` | (bắt buộc) | Ảnh chi tiết cần tìm |
| `--output` | `output_detection.png` | Đường dẫn ảnh kết quả |
| `--api_key` | env `GEMINI_API_KEY` | Google Gemini API key |
| `--top_sift` | 15 | Số candidates gửi VLM |
| `--wide_thr` | 0.25 | TM score threshold |
| `--nms_iou` | 0.35 | IoU threshold cho NMS |
| `--no_vlm` | false | Bỏ qua VLM, chỉ dùng TM |
| `--save_grid` | false | Lưu debug images vào `vlm_debug/` |

### HOG + Sliding Window (part_detector_hog.py)

```bash
# Đầy đủ: HOG + VLM verify
python src/part_detector_hog.py --base img_infer/base2.png --ref img_infer/ref2_1.png

# Chỉ HOG, không cần API key
python src/part_detector_hog.py --base img_infer/base2.png --ref img_infer/ref2_1.png --no_vlm

# Tùy chỉnh stride (nhỏ hơn = chính xác hơn, chậm hơn)
python src/part_detector_hog.py --base img_infer/base2.png --ref img_infer/ref2_1.png --stride 0.15
```

**Tham số:**

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `--base` | (bắt buộc) | Ảnh bản vẽ gốc |
| `--ref` | (bắt buộc) | Ảnh chi tiết cần tìm |
| `--output` | `output_detection_hog.png` | Đường dẫn ảnh kết quả |
| `--api_key` | env `GEMINI_API_KEY` | Google Gemini API key |
| `--top_k` | 15 | Số candidates gửi VLM |
| `--wide_thr` | 0.50 | HOG cosine similarity threshold |
| `--stride` | 0.25 | Stride ratio cho sliding window |
| `--nms_iou` | 0.35 | IoU threshold cho NMS |
| `--no_vlm` | false | Bỏ qua VLM, chỉ dùng HOG |
| `--save_grid` | false | Lưu debug images vào `vlm_debug/` |

### Debug

Thêm `--save_grid` để lưu ảnh crop từng candidate vào `vlm_debug/`:

```bash
python src/part_detector.py --base img_infer/base2.png --ref img_infer/ref2_1.png --save_grid
```

### API Key

Cung cấp Gemini API key bằng 1 trong 3 cách:

```bash
# 1. Qua argument
python src/part_detector.py --base ... --ref ... --api_key AIza...

# 2. Qua environment variable
export GEMINI_API_KEY=AIza...

# 3. Sửa trực tiếp trong file .py
GEMINI_API_KEY = "AIza..."
```
