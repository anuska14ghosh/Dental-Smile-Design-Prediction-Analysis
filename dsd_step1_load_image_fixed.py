import numpy as np
import cv2
import matplotlib.pyplot as plt

# Same path — we know it exists
image_path = r"C:\Users\HP\OneDrive\Documents\CS Imperatives college\CS Imperatives\AI in Healthcare(IV year)\(Anuska) App of AI in Dentistry\SmileShe.jpg"

# Try alternative load method
img_bytes = np.fromfile(image_path, dtype=np.uint8)
img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

if img is None:
    print("OpenCV still cannot load image!")
else:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.title("Loaded Smile Image (Fixed Method)")
    plt.axis("off")
    plt.show()
