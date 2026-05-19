from PIL import Image
import matplotlib.pyplot as plt

image_path = r"C:\Users\HP\OneDrive\Documents\CS Imperatives college\CS Imperatives\AI in Healthcare(IV year)\(Anuska) App of AI in Dentistry\SmileShe.jpg"

try:
    img = Image.open(image_path)
    plt.imshow(img)
    plt.title("Loaded Smile Image (PIL Method)")
    plt.axis("off")
    plt.show()
except Exception as e:
    print("Error loading image:", e)
