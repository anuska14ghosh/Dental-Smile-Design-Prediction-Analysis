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

# Initialize MediaPipe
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

    # Teeth indices - inner lip region approximates teeth visibility
    teeth_indices = [78, 95, 88, 178, 87, 14, 317, 402, 317, 324, 308]

    teeth_points = []
    for idx in teeth_indices:
        x = int(face_landmarks.landmark[idx].x * w)
        y = int(face_landmarks.landmark[idx].y * h)
        teeth_points.append((x, y))

    teeth_np = np.array(teeth_points)

    # Create tooth mask
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [teeth_np], 255)

    # Extract teeth region
    teeth_region = cv2.bitwise_and(img, img, mask=mask)

    # Display teeth region
    plt.figure(figsize=(6, 6))
    plt.imshow(teeth_region)
    plt.title("Teeth Segmented")
    plt.axis("off")
    plt.show()
