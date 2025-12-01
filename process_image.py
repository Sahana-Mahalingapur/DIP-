import cv2
import numpy as np
from skimage import filters, img_as_ubyte
import os
import sys

# -----------------------------
# Make output folders
# -----------------------------
os.makedirs("outputs/filters", exist_ok=True)
os.makedirs("outputs/edges", exist_ok=True)

# -----------------------------
# Ask for image path
# -----------------------------
image_path = input("Enter input image path: ")

img = cv2.imread(image_path)
if img is None:
    print("Error: Could not open image!")
    sys.exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -----------------------------
# Helper to normalize
# -----------------------------
def to_uint8(img):
    img = img.astype(np.float32)
    img -= img.min()
    if img.max() > 0:
        img = img / img.max() * 255
    return img.astype(np.uint8)

# -----------------------------
# FILTERING
# -----------------------------
filters_dict = {
    "gaussian": cv2.GaussianBlur(gray, (5, 5), 1),
    "median": cv2.medianBlur(gray, 5),
    "bilateral": cv2.bilateralFilter(gray, 9, 75, 75),
    "box": cv2.blur(gray, (5, 5)),
}

# Sharpen filter
kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])
filters_dict["sharpen"] = cv2.filter2D(gray, -1, kernel)

# Save filtered images
for name, result in filters_dict.items():
    cv2.imwrite(f"outputs/filters/{name}.png", result)

# -----------------------------
# EDGE DETECTION
# -----------------------------
edges_dict = {}

edges_dict["canny"] = cv2.Canny(gray, 50, 150)

# Sobel
sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
edges_dict["sobel"] = to_uint8(np.hypot(sx, sy))

# Scharr
sx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
sy = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
edges_dict["scharr"] = to_uint8(np.hypot(sx, sy))

# Prewitt
edges_dict["prewitt"] = img_as_ubyte(filters.prewitt(gray))

# Roberts
edges_dict["roberts"] = img_as_ubyte(filters.roberts(gray))

# Laplacian
lap = cv2.Laplacian(gray, cv2.CV_64F)
edges_dict["laplacian"] = to_uint8(np.abs(lap))

# LoG
blur = cv2.GaussianBlur(gray, (5, 5), 1)
lap2 = cv2.Laplacian(blur, cv2.CV_64F)
edges_dict["log"] = to_uint8(np.abs(lap2))

# Save edge images
for name, result in edges_dict.items():
    cv2.imwrite(f"outputs/edges/{name}.png", result)

print("Processing complete! Check the 'outputs' folder.")

# -----------------------------
# Correct main block
# -----------------------------
if __name__ == "__main__":
    pass