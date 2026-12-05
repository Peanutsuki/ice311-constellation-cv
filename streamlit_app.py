import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="ICE 311 Constellation Vision System", layout="wide")

@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(base_dir, "best.pt")
    return YOLO(weights_path)

model = load_model()

def apply_celestial_dip_v2(img_bgr, kernel_size=15, clahe_clip=2.5, noise_floor=12, suppress_faint_stars=False):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    k = max(3, int(kernel_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    tophat = cv2.morphologyEx(denoised, cv2.MORPH_TOPHAT, kernel)

    effective_floor = max(int(noise_floor), 38) if suppress_faint_stars else int(noise_floor)
    _, floor_cleaned = cv2.threshold(tophat, effective_floor, 255, cv2.THRESH_TOZERO)

    if suppress_faint_stars:
        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        floor_cleaned = cv2.morphologyEx(floor_cleaned, cv2.MORPH_OPEN, open_k)

    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
    enhanced = clahe.apply(floor_cleaned)
    return tophat, enhanced, cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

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
        if 1 <= area <= 150:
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

def run_multiscale_inference(dip_bgr, conf_thresh, use_multiscale):
    h, w, _ = dip_bgr.shape
    scales = [1.0, 1.75, 2.4] if use_multiscale else [1.0]
    all_boxes = []

    for scale in scales:
        if scale == 1.0:
            canvas = dip_bgr
            pad_x, pad_y = 0, 0
        else:
            new_w, new_h = int(w * scale), int(h * scale)
            canvas = np.zeros((new_h, new_w, 3), dtype=np.uint8)
            pad_x = (new_w - w) // 2
            pad_y = (new_h - h) // 2
            canvas[pad_y:pad_y + h, pad_x:pad_x + w] = dip_bgr

        res = model.predict(source=canvas, conf=float(conf_thresh), verbose=False)[0]
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            ox1 = np.clip(x1 - pad_x, 0, w)
            oy1 = np.clip(y1 - pad_y, 0, h)
            ox2 = np.clip(x2 - pad_x, 0, w)
            oy2 = np.clip(y2 - pad_y, 0, h)
            if (ox2 - ox1) > 15 and (oy2 - oy1) > 15:
                all_boxes.append([ox1, oy1, ox2, oy2, float(box.conf[0]), int(box.cls[0])])

    if not all_boxes:
        return []

    boxes_xywh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in all_boxes]
    scores = [b[4] for b in all_boxes]
    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, float(conf_thresh), 0.45)
    if len(indices) == 0:
        return []
    return [all_boxes[i] for i in indices.flatten()]

st.title("ICE 311: Skyglow-Resilient Constellation Recognition System")
st.markdown(
    "Hybrid Digital Image Processing (**Median Filter + Morphological White Top-Hat + Noise-Floor CLAHE**) "
    "paired with **YOLOv8s** and **Connected-Component Asterism Skeleton Overlay**."
)

with st.sidebar:
    st.header("DIP & Inference Controls")
    astro_mode = st.checkbox("Real-World Astrophotography Mode", value=True,
                             help="Enables multi-scale FOV padding and bright-star isolation for zoomed-in photos.")
    crop_pct = st.slider("Crop Bottom Horizon / Trees (%)", 0, 50, 25, step=5)
    conf_thresh = st.slider("Confidence Threshold", 0.10, 0.90, 0.25, step=0.05)
    kernel_size = st.slider("Top-Hat Structuring Element (px)", 7, 25, 15, step=2)
    noise_floor = st.slider("Background Noise-Floor Threshold", 0, 60, 35, step=5)
    show_skel = st.checkbox("Overlay DIP Star-Centroid Skeleton", value=True)

uploaded_file = st.file_uploader("Upload a Night-Sky Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")
    input_rgb = np.array(pil_img)

    orig_h, orig_w, _ = input_rgb.shape
    sky_h = int(orig_h * (1.0 - crop_pct / 100.0))
    sky_rgb = input_rgb[:max(64, sky_h), :, :]
    sky_bgr = cv2.cvtColor(sky_rgb, cv2.COLOR_RGB2BGR)

    tophat_gray, dip_gray, dip_bgr = apply_celestial_dip_v2(
        sky_bgr, kernel_size=kernel_size, clahe_clip=2.5,
        noise_floor=noise_floor, suppress_faint_stars=astro_mode
    )

    merged_boxes = run_multiscale_inference(dip_bgr, conf_thresh, use_multiscale=astro_mode)
    annotated_rgb = input_rgb.copy()

    if crop_pct > 0:
        cv2.line(annotated_rgb, (0, sky_h), (orig_w, sky_h), (180, 180, 180), 2, cv2.LINE_AA)

    detections = []
    for (x1, y1, x2, y2, conf, cls_id) in merged_boxes:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cls_name = model.names[cls_id]

        if show_skel and cls_name.lower() != "moon":
            draw_star_skeleton(annotated_rgb, dip_gray, (x1, y1, x2, y2))

        cv2.rectangle(annotated_rgb, (x1, y1), (x2, y2), (46, 204, 113), 3)
        cv2.putText(annotated_rgb, f"{cls_name} ({conf:.2f})", (x1, max(y1 - 10, 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (46, 204, 113), 2, cv2.LINE_AA)

        detections.append({
            "Detected Class": cls_name,
            "Confidence": round(conf, 4),
            "Bounding Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})"
        })

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Stage 2: White Top-Hat (Skyglow Removed)")
        st.image(tophat_gray, use_container_width=True)
    with col2:
        st.subheader("Stage 4: Normalized DIP Star Field")
        st.image(dip_gray, use_container_width=True)

    st.subheader("Final Constellation Detection & Asterism Overlay")
    st.image(annotated_rgb, use_container_width=True)

    st.subheader("Detection Log")
    if detections:
        st.dataframe(pd.DataFrame(detections), use_container_width=True)
    else:
        st.info("No constellations detected above the current confidence threshold. Try adjusting the Confidence Threshold or Horizon Crop slider in the sidebar.")
