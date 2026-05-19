import mediapipe as mp
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Load image using PIL
image_path = r"C:\Users\HP\OneDrive\Documents\CS Imperatives college\CS Imperatives\AI in Healthcare(IV year)\(Anuska) App of AI in Dentistry\SmileShe.jpg"
pil_img = Image.open(image_path)
img = np.array(pil_img)

# Convert RGB to BGR for MediaPipe
img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# Initialize MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

results = face_mesh.process(img_bgr)

# Check detection
if not results.multi_face_landmarks:
    print("No face detected!")
else:
    face_landmarks = results.multi_face_landmarks[0]
    h, w, _ = img.shape

    # Correct MediaPipe lip landmark indices
    outer_lip_indices = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    inner_lip_indices = [78, 95, 88, 178, 87, 14, 317, 402, 317, 324, 308]

    lip_points = []

    # Collect all lip points
    for idx in outer_lip_indices + inner_lip_indices:
        x = int(face_landmarks.landmark[idx].x * w)
        y = int(face_landmarks.landmark[idx].y * h)
        lip_points.append((x, y))

    # draw
    img_copy = img.copy()
    for (x, y) in lip_points:
        cv2.circle(img_copy, (x, y), 2, (255, 0, 0), -1)

    plt.figure(figsize=(8, 8))
    plt.imshow(img_copy)
    plt.title("Corrected Lip Landmarks")
    plt.axis("off")
    plt.show()
