import cv2
import matplotlib.pyplot as plt

# Correct Windows path (RAW string)
image_path = r"C:\Users\HP\OneDrive\Documents\CS Imperatives college\CS Imperatives\AI in Healthcare(IV year)\(Anuska) App of AI in Dentistry\SmileShe.jpg"

# Load the image
img = cv2.imread(image_path)

if img is None:
    print("Image NOT found. Check the file path!")
else:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(img_rgb)
    plt.title("Loaded Smile Image")
    plt.axis("off")
    plt.show()
