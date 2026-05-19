import mediapipe as mp
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ---- Load Image using PIL (safer for OneDrive paths) ----
image_path = r"C:\Users\HP\OneDrive\Documents\CS Imperatives college\CS Imperatives\AI in Healthcare(IV year)\(Anuska) App of AI in Dentistry\SmileShe.jpg"

pil_img = Image.open(image_path)
img = np.array(pil_img)

# Convert RGB to BGR for MediaPipe
img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# ---- Initialize MediaPipe FaceMesh ----
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True,
                                  max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5)

results = face_mesh.process(img_bgr)

# ---- If face detected ----
if not results.multi_face_landmarks:
    print("No face landmarks detected!")
else:
    landmarks = results.multi_face_landmarks[0]

    h, w, _ = img_bgr.shape

    # Collect lip landmark points
    lip_indices = list(range(61, 88))  # MediaPipe lip region

    lip_points = []

    for i in lip_indices:
        x = int(landmarks.landmark[i].x * w)
        y = int(landmarks.landmark[i].y * h)
        lip_points.append((x, y))

    # ---- Visualize lip points ----
    img_copy = img.copy()

    for (x, y) in lip_points:
        cv2.circle(img_copy, (x, y), 2, (255, 0, 0), -1)

    plt.figure(figsize=(8, 8))
    plt.imshow(img_copy)
    plt.title("Detected Lip Landmarks")
    plt.axis("off")
    plt.show()
