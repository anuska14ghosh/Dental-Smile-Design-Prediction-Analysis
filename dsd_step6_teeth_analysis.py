# dsd_step6_teeth_analysis.py
import mediapipe as mp
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ---------- Utility helpers ----------
def show(img, title=""):
    """Show an RGB image using matplotlib."""
    plt.figure(figsize=(6,6))
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")
    plt.show()

def get_face_landmarks(img_bgr):
    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(static_image_mode=True,
                               max_num_faces=1,
                               refine_landmarks=True,
                               min_detection_confidence=0.5) as face_mesh:
        res = face_mesh.process(img_bgr)
    return res.multi_face_landmarks[0] if res and res.multi_face_landmarks else None

# ---------- Load image ----------
image_path = r"C:\Users\HP\OneDrive\Documents\CS Imperatives college\CS Imperatives\AI in Healthcare(IV year)\(Anuska) App of AI in Dentistry\SmileShe.jpg"
pil_img = Image.open(image_path)
img_rgb = np.array(pil_img)
img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
h, w = img_rgb.shape[:2]

# ---------- Get landmarks ----------
landmarks = get_face_landmarks(img_bgr)
if landmarks is None:
    raise RuntimeError("No face landmarks detected.")

# ---------- Build a reliable teeth mask (refined) ----------
# Use inner lip + small area below upper lip to include exposed teeth
inner_lip_indices = [78,95,88,178,87,14,317,402,324,308]  # refined set
upper_lip_indices = [61,40,37,0,267,270,291]
lower_lip_indices = [61,146,91,181,84,17,314,405,321,375,291]

def landmark_points(indices):
    pts=[]
    for idx in indices:
        lm = landmarks.landmark[idx]
        pts.append((int(lm.x*w), int(lm.y*h)))
    return np.array(pts, dtype=np.int32)

inner_pts = landmark_points(inner_lip_indices)
outer_pts = landmark_points(upper_lip_indices + lower_lip_indices)

# Create mask by filling polygon of inner lips and some margin above
mask = np.zeros((h,w), dtype=np.uint8)
cv2.fillPoly(mask, [inner_pts], 255)

# Expand mask slightly downward/upward to capture crowns
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9))
mask = cv2.dilate(mask, kernel, iterations=2)
mask = cv2.erode(mask, kernel, iterations=1)

# Optional: restrict mask to mouth ROI bounding box (tighten)
x_min = max(inner_pts[:,0].min()-20, 0)
x_max = min(inner_pts[:,0].max()+20, w)
y_min = max(inner_pts[:,1].min()-30, 0)
y_max = min(inner_pts[:,1].max()+50, h)
mouth_roi_mask = np.zeros_like(mask)
mouth_roi_mask[y_min:y_max, x_min:x_max] = mask[y_min:y_max, x_min:x_max]
mask = mouth_roi_mask

# Extract teeth region for visualization
teeth_region = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)

# ---------- Find tooth contours and bounding boxes ----------
contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# Keep only large contours (filter noise)
contours = [c for c in contours if cv2.contourArea(c) > 300]  # threshold may be tuned

# Create output image for drawing
out = img_rgb.copy()
overlay = out.copy()
boxes = []

for c in contours:
    x,y,ww,hh = cv2.boundingRect(c)
    boxes.append((x,y,ww,hh))
# Sort boxes left->right
boxes = sorted(boxes, key=lambda b: b[0])

# If too few boxes detected, attempt splitting by vertical slices:
if len(boxes) < 4:
    # Try vertical projection to split into 6 approximate teeth zones
    slice_w = max((x_max - x_min)//6, 10)
    boxes = []
    for i in range(6):
        sx = x_min + i*slice_w
        boxes.append((sx, y_min, slice_w, y_max-y_min))

# Draw boxes and compute metrics
tooth_metrics = []
for i, (x,y,ww,hh) in enumerate(boxes):
    cx = x + ww//2
    cy = y + hh//2
    # draw
    cv2.rectangle(overlay, (x,y), (x+ww,y+hh), (0,255,0), 2)
    cv2.putText(overlay, str(i+1), (x+4,y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    tooth_metrics.append({
        "index": i+1,
        "x": x, "y": y, "w": ww, "h": hh, "cx": cx, "cy": cy
    })

# ---------- Midline estimation ----------
# Use nose tip (1) and inner lip center to compute facial midline (image pixels)
nose_idx = 1
inner_top = np.array(landmarks.landmark[13]) if hasattr(landmarks.landmark[13], 'x') else None
# compute inner mouth center as average of inner lip points
inner_centroid = np.mean(inner_pts, axis=0).astype(int)
# nose point:
nose_pt = (int(landmarks.landmark[nose_idx].x * w), int(landmarks.landmark[nose_idx].y * h))
# midline = line from nose_pt to inner_centroid
mid_x1, mid_y1 = nose_pt
mid_x2, mid_y2 = inner_centroid

cv2.line(overlay, (mid_x1, mid_y1), (mid_x2, mid_y2), (255,0,255), 2)
cv2.circle(overlay, tuple(nose_pt), 4, (255,0,255), -1)
cv2.circle(overlay, tuple(inner_centroid), 4, (255,0,255), -1)

# ---------- Compute tooth widths/heights and ratios ----------
print("\n--- Tooth Measurements (pixels) ---")
for m in tooth_metrics:
    w_px = m["w"]
    h_px = m["h"]
    ratio = w_px / (h_px+1e-6)
    m["ratio"] = ratio
    print(f"Tooth {m['index']}: width={w_px}px height={h_px}px W/H={ratio:.2f}")

# Compute midline deviation: find central tooth center vs midline
if len(tooth_metrics) > 0:
    # approximate central tooth as middle index
    mid_index = len(tooth_metrics)//2
    central = tooth_metrics[mid_index]
    central_cx = central['cx']
    # compute distance between central cx and midline x at that y
    # parametric line: x(t) = mid_x1 + t*(mid_x2-mid_x1), choose t so y matches central cy
    if mid_y2 != mid_y1:
        t = (central['cy'] - mid_y1) / (mid_y2 - mid_y1)
        midline_x_at_cy = int(mid_x1 + t*(mid_x2 - mid_x1))
    else:
        midline_x_at_cy = mid_x1
    deviation_px = central_cx - midline_x_at_cy
    print(f"\nMidline: central tooth cx={central_cx}px, midline x@that_y={midline_x_at_cy}px, deviation={deviation_px}px")
else:
    print("Not enough teeth metrics to compute midline.")

# ---------- Golden proportion comparison ----------
# Simple check: compute ratios of sequential visible tooth widths
print("\n--- Golden-proportion-like checks (adjacent width ratios) ---")
for i in range(len(tooth_metrics)-1):
    r = tooth_metrics[i]['w'] / max(1, tooth_metrics[i+1]['w'])
    print(f"Tooth {tooth_metrics[i]['index']} / Tooth {tooth_metrics[i+1]['index']} = {r:.2f}")

# ---------- Create a simple veneer overlay (white rounded rectangles) ----------
veneer_img = overlay.copy()
alpha = 0.5
for m in tooth_metrics:
    x,y,ww,hh = m['x'], m['y'], m['w'], m['h']
    # compute rounded rectangle by drawing filled rectangle and blurring edges
    v = np.zeros_like(veneer_img, dtype=np.uint8)
    cv2.rectangle(v, (x+2,y+2), (x+ww-3, y+hh-3), (255,255,255), -1)
    veneer_img = cv2.addWeighted(veneer_img, 1.0, v, alpha, 0)

# ---------- Visualize results ----------
show(teeth_region, title="Teeth region (mask applied)")
show(overlay, title="Detected tooth boxes & midline")
show(veneer_img, title="Simple veneer overlay (preview)")

# ---------- Save outputs for your research folder (optional) ----------
cv2.imwrite("teeth_region.png", cv2.cvtColor(teeth_region, cv2.COLOR_RGB2BGR))
cv2.imwrite("detected_boxes_midline.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
cv2.imwrite("veneer_preview.png", cv2.cvtColor(veneer_img, cv2.COLOR_RGB2BGR))

print("\nSaved images: teeth_region.png, detected_boxes_midline.png, veneer_preview.png")
