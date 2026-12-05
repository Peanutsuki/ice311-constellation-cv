import os
import base64
import cv2
import numpy as np
import pandas as pd
import gradio as gr
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_WEIGHTS = os.path.join(BASE_DIR, "best.pt")
DRIVE_WEIGHTS = "/content/drive/MyDrive/ICE311_Constellation_Project/05_Trained_Models/YOLOv8s_DIP_v3_General/weights/best.pt"
DEFAULT_WEIGHTS = LOCAL_WEIGHTS if os.path.exists(LOCAL_WEIGHTS) else DRIVE_WEIGHTS
WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS", DEFAULT_WEIGHTS)
model = YOLO(WEIGHTS_PATH)

def np_to_base64_img(img_array, is_rgb=True):
    if img_array is None:
        return ""
    bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR) if (is_rgb and img_array.ndim == 3) else img_array
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

def detect_terrestrial_horizon(img_bgr):
    """
    Automatically detects dense terrestrial foreground (trees, buildings, mountains)
    in the lower 45% of an image using horizontal Sobel edge density.
    Returns the y-coordinate cutoff (or full height if no terrestrial horizon exists).
    """
    h, w, _ = img_bgr.shape
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edge_mag = sobel_x + sobel_y

    # Scan bottom 45% of image in horizontal strips
    start_y = int(h * 0.55)
    row_energy = edge_mag.mean(axis=1)
    sky_baseline = np.median(row_energy[:start_y]) + 1e-5

    cutoff_y = h
    for y in range(start_y, h - 10):
        # Sustained high structural edge density (>2.8x sky baseline) indicates trees/terrain
        if np.mean(row_energy[y:y+10]) > sky_baseline * 2.8:
            cutoff_y = y
            break
    return cutoff_y

def apply_adaptive_dip_v3(img_bgr, kernel_size=19, clahe_clip=2.5, manual_floor=0):
    """
    General-Purpose 4-Stage Digital Image Processing Pipeline:
      1. 3x3 Median Filtering (removes high-ISO impulse sensor noise)
      2. Morphological White Top-Hat (subtracts broad urban skyglow gradients)
      3. Otsu's Automatic Statistical Thresholding (self-calibrates per image)
      4. CLAHE Local Contrast Enhancement (boosts faint constellation stars)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)

    k = max(3, int(kernel_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    tophat = cv2.morphologyEx(denoised, cv2.MORPH_TOPHAT, kernel)

    if manual_floor > 0:
        floor_val = int(manual_floor)
    else:
        otsu_val, _ = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        floor_val = int(np.clip(otsu_val * 0.45, 10, 55))

    _, floor_cleaned = cv2.threshold(tophat, floor_val, 255, cv2.THRESH_TOZERO)
    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
    enhanced = clahe.apply(floor_cleaned)
    return tophat, enhanced, cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), floor_val

def draw_star_skeleton(canvas_rgb, dip_gray, box, max_stars=8):
    x1, y1, x2, y2 = map(int, box)
    h, w = dip_gray.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    roi = dip_gray[y1:y2, x1:x2]
    if roi.size == 0:
        return

    thresh_val = max(45, int(np.percentile(roi, 97.5)))
    _, star_mask = cv2.threshold(roi, thresh_val, 255, cv2.THRESH_BINARY)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(star_mask)

    stars = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if 1 <= area <= 200:
            cx, cy = int(centroids[i][0] + x1), int(centroids[i][1] + y1)
            peak_intensity = int(roi[int(centroids[i][1]), int(centroids[i][0])])
            stars.append((peak_intensity, cx, cy))

    stars.sort(reverse=True, key=lambda s: s[0])
    pts = [(s[1], s[2]) for s in stars[:max_stars]]

    if len(pts) >= 2:
        visited = {0}
        while len(visited) < len(pts):
            best_edge = None
            best_dist = float("inf")
            for u in visited:
                for v in range(len(pts)):
                    if v not in visited:
                        dist = (pts[u][0] - pts[v][0])**2 + (pts[u][1] - pts[v][1])**2
                        if dist < best_dist:
                            best_dist = dist
                            best_edge = (u, v)
            if best_edge:
                u, v = best_edge
                visited.add(v)
                cv2.line(canvas_rgb, pts[u], pts[v], (0, 229, 255), 2, cv2.LINE_AA)

    for (px, py) in pts:
        cv2.circle(canvas_rgb, (px, py), 4, (255, 215, 0), -1, cv2.LINE_AA)

def run_aspect_preserved_inference(dip_bgr, conf_thresh):
    """Preserves true celestial geometry via square padding and evaluates multi-scale views."""
    h, w, _ = dip_bgr.shape
    side = max(h, w)
    sq_canvas = np.zeros((side, side, 3), dtype=np.uint8)
    off_x = (side - w) // 2
    off_y = (side - h) // 2
    sq_canvas[off_y:off_y + h, off_x:off_x + w] = dip_bgr

    all_boxes = []
    for scale in [1.0, 1.5]:
        if scale == 1.0:
            canvas, pad = sq_canvas, 0
        else:
            new_side = int(side * scale)
            canvas = np.zeros((new_side, new_side, 3), dtype=np.uint8)
            pad = (new_side - side) // 2
            canvas[pad:pad + side, pad:pad + side] = sq_canvas

        res = model.predict(source=canvas, conf=float(conf_thresh), verbose=False)[0]
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            ox1 = np.clip(x1 - pad - off_x, 0, w)
            oy1 = np.clip(y1 - pad - off_y, 0, h)
            ox2 = np.clip(x2 - pad - off_x, 0, w)
            oy2 = np.clip(y2 - pad - off_y, 0, h)
            if (ox2 - ox1) > 15 and (oy2 - oy1) > 15:
                all_boxes.append([ox1, oy1, ox2, oy2, float(box.conf[0]), int(box.cls[0])])

    if not all_boxes:
        return []
    boxes_xywh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in all_boxes]
    scores = [b[4] for b in all_boxes]
    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, float(conf_thresh), 0.45)
    return [all_boxes[i] for i in indices.flatten()] if len(indices) > 0 else []

def analyze_night_sky(input_rgb, conf_thresh=0.25, auto_horizon=True, kernel_size=19, manual_floor=0, show_skeleton=True):
    if input_rgb is None:
        return "<p style='color:#aaa;'>Upload an image and click <b>Analyze Sky Image</b>.</p>", pd.DataFrame()

    orig_h, orig_w, _ = input_rgb.shape
    full_bgr = cv2.cvtColor(input_rgb, cv2.COLOR_RGB2BGR)

    sky_h = detect_terrestrial_horizon(full_bgr) if auto_horizon else orig_h
    sky_bgr = full_bgr[:max(64, sky_h), :, :]

    tophat_gray, dip_gray, dip_bgr, used_floor = apply_adaptive_dip_v3(
        sky_bgr, kernel_size=kernel_size, clahe_clip=2.5, manual_floor=manual_floor
    )

    merged_boxes = run_aspect_preserved_inference(dip_bgr, conf_thresh)
    annotated_rgb = input_rgb.copy()

    if sky_h < orig_h:
        cv2.line(annotated_rgb, (0, sky_h), (orig_w, sky_h), (180, 180, 180), 2, cv2.LINE_AA)

    detections = []
    for (x1, y1, x2, y2, conf, cls_id) in merged_boxes:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cls_name = model.names[cls_id]

        if show_skeleton and cls_name.lower() != "moon":
            draw_star_skeleton(annotated_rgb, dip_gray, (x1, y1, x2, y2))

        cv2.rectangle(annotated_rgb, (x1, y1), (x2, y2), (46, 204, 113), 3)
        cv2.putText(annotated_rgb, f"{cls_name} ({conf:.2f})", (x1, max(y1 - 10, 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (46, 204, 113), 2, cv2.LINE_AA)

        detections.append({
            "Detected Class": cls_name,
            "Confidence": round(conf, 4),
            "Bounding Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})"
        })

    b64_tophat = np_to_base64_img(tophat_gray, is_rgb=False)
    b64_dip = np_to_base64_img(dip_gray, is_rgb=False)
    b64_final = np_to_base64_img(annotated_rgb, is_rgb=True)

    visual_html = f"""
    <div style="display:flex; flex-direction:column; gap:14px;">
      <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px;">
        <div style="background:#161b22; padding:10px; border-radius:8px; border:1px solid #30363d;">
          <div style="color:#58a6ff; font-weight:600; margin-bottom:6px; font-size:13px;">Stage 2: White Top-Hat (Skyglow Removed)</div>
          <img src="{b64_tophat}" style="width:100%; border-radius:6px; display:block;" />
        </div>
        <div style="background:#161b22; padding:10px; border-radius:8px; border:1px solid #30363d;">
          <div style="color:#58a6ff; font-weight:600; margin-bottom:6px; font-size:13px;">Stage 4: Adaptive Otsu DIP Star Field (Floor={used_floor})</div>
          <img src="{b64_dip}" style="width:100%; border-radius:6px; display:block;" />
        </div>
      </div>
      <div style="background:#161b22; padding:12px; border-radius:8px; border:1px solid #2ea043;">
        <div style="color:#3fb950; font-weight:700; margin-bottom:8px; font-size:14px;">Final Constellation Detection & Asterism Overlay</div>
        <img src="{b64_final}" style="width:100%; max-height:620px; object-fit:contain; border-radius:6px; display:block; background:#0d1117;" />
      </div>
    </div>
    """

    df_out = pd.DataFrame(detections) if detections else pd.DataFrame(
        [{"Detected Class": "No constellations detected above threshold", "Confidence": 0.0, "Bounding Box (x1, y1, x2, y2)": "-"}]
    )
    return visual_html, df_out

with gr.Blocks(title="ICE 311 Constellation Vision System") as demo:
    gr.Markdown(
        "# ICE 311: Hybrid DIP & YOLOv8 Constellation Recognition System\n"
        "Upload any night-sky image. Our **Image-Adaptive DIP Pipeline (Median Filter + Morphological White Top-Hat + Otsu Thresholding + CLAHE)** "
        "automatically suppresses light pollution and terrestrial horizons before running multi-scale constellation detection."
    )
    with gr.Row():
        with gr.Column(scale=1):
            in_img = gr.Image(type="numpy", label="1. Upload Night-Sky Image")
            conf_slider = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Detection Confidence Threshold")
            auto_horizon_chk = gr.Checkbox(value=True, label="Auto-Mask Terrestrial Horizon / Foreground")
            skel_check = gr.Checkbox(value=True, label="Overlay DIP Star-Centroid Asterism Skeleton")
            with gr.Accordion("Advanced DIP Parameters (Optional Override)", open=False):
                kernel_slider = gr.Slider(7, 29, value=19, step=2, label="Top-Hat Structuring Element Size (px)")
                floor_slider = gr.Slider(0, 80, value=0, step=2, label="Manual Noise-Floor Override (0 = Auto Otsu)")
            run_btn = gr.Button("Analyze Sky Image", variant="primary")
        with gr.Column(scale=2):
            out_visuals = gr.HTML(value="<div style='padding:24px; text-align:center; color:#8b949e; border:1px dashed #30363d; border-radius:8px;'>Upload any night-sky image on the left and click <b>Analyze Sky Image</b>.</div>")
            out_table = gr.Dataframe(label="Detected Celestial Objects")

    run_btn.click(
        fn=analyze_night_sky,
        inputs=[in_img, conf_slider, auto_horizon_chk, kernel_slider, floor_slider, skel_check],
        outputs=[out_visuals, out_table]
    )

if __name__ == "__main__":
    demo.launch(share=False, theme=gr.themes.Soft())
