import mediapipe as mp
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Load image
image_path = r"C:\Users\HP\OneDrive\Documents\CS Imperatives college\CS Imperatives\AI in Healthcare(IV year)\(Anuska) App of AI in Dentistry\SmileShe.jpg"
pil_img = Image.open(image_path)
img = np.array(pil_img)

img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

results = face_mesh.process(img_bgr)

if not results.multi_face_landmarks:
    print("No face detected!")
else:
    face_landmarks = results.multi_face_landmarks[0]
    h, w, _ = img.shape

    # Lip landmark indices
    outer_lip = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    inner_lip = [78, 95, 88, 178, 87, 14, 317, 402, 317, 324, 308]
    lip_indices = outer_lip + inner_lip

    # Extract lip points
    lip_points = []
    for idx in lip_indices:
        x = int(face_landmarks.landmark[idx].x * w)
        y = int(face_landmarks.landmark[idx].y * h)
        lip_points.append((x, y))

    # Convert to numpy array
    lip_np = np.array(lip_points)

    # Get bounding box around lips
    x_min = max(np.min(lip_np[:, 0]) - 20, 0)
    x_max = min(np.max(lip_np[:, 0]) + 20, w)
    y_min = max(np.min(lip_np[:, 1]) - 20, 0)
    y_max = min(np.max(lip_np[:, 1]) + 20, h)

    mouth_roi = img[y_min:y_max, x_min:x_max]

    # Show cropped mouth region
    plt.figure(figsize=(5, 5))
    plt.imshow(mouth_roi)
    plt.title("Mouth Region (ROI)")
    plt.axis("off")
    plt.show()
