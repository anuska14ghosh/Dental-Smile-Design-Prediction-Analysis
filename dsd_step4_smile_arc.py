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

    # --- Upper lip landmark indices ---
    upper_lip_indices = [61, 40, 37, 0, 267, 270, 291]

    upper_points = []
    for idx in upper_lip_indices:
        x = int(face_landmarks.landmark[idx].x * w)
        y = int(face_landmarks.landmark[idx].y * h)
        upper_points.append((x, y))

    upper_points = np.array(upper_points)

    # Fit a polynomial curve (2nd degree)
    xs = upper_points[:, 0]
    ys = upper_points[:, 1]

    # Fit curve: y = ax^2 + bx + c
    curve = np.polyfit(xs, ys, 2)
    poly = np.poly1d(curve)

    # Generate curve line
    x_curve = np.linspace(xs.min(), xs.max(), 300)
    y_curve = poly(x_curve)

    # Draw on image
    img_copy = img.copy()

    # Plot curve line
    for x_val, y_val in zip(x_curve.astype(int), y_curve.astype(int)):
        cv2.circle(img_copy, (x_val, y_val), 1, (0, 255, 0), -1)  # green arc

    # Plot upper lip points
    for (x, y) in upper_points:
        cv2.circle(img_copy, (x, y), 3, (255, 0, 0), -1)  # blue points

    plt.figure(figsize=(8, 8))
    plt.imshow(img_copy)
    plt.title("Smile Arc Detection")
    plt.axis("off")
    plt.show()

    # Print curvature info
    print("Smile Arc Curve Equation (y = ax^2 + bx + c):")
    print(curve)

