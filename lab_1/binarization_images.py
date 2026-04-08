import cv2
import os
import numpy as np
from skimage.filters import threshold_niblack, threshold_sauvola

INPUT_DIR = "fingerprints"
OUTPUT_DIR = "binarization"

os.makedirs(OUTPUT_DIR, exist_ok=True)

GLOBAL_T = 120
LABEL_HEIGHT = 40
FONT = cv2.FONT_HERSHEY_SIMPLEX

def add_label(img, text):
    """Add label below an image"""
    h, w = img.shape
    canvas = np.zeros((h + LABEL_HEIGHT, w), dtype=np.uint8)
    canvas[:h, :] = img

    text_size = cv2.getTextSize(text, FONT, 0.6, 1)[0]
    text_x = (w - text_size[0]) // 2
    text_y = h + 25

    cv2.putText(
        canvas,
        text,
        (text_x, text_y),
        FONT,
        0.6,
        255,
        1,
        cv2.LINE_AA
    )

    return canvas

for file in os.listdir(INPUT_DIR):
    if not file.endswith(".png"):
        continue

    img_path = os.path.join(INPUT_DIR, file)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256, 288))

    # 1. Global Thresholding
    _, global_bin = cv2.threshold(img, GLOBAL_T, 255, cv2.THRESH_BINARY)

    # 2. Mean Adaptive Thresholding
    mean_bin = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        15, 5
    )

    # 3. Gaussian Adaptive Thresholding
    gaussian_bin = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15, 5
    )

    # 4. Otsu's Method
    _, otsu_bin = cv2.threshold(
        img, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 5. Niblack's Method
    niblack_thresh = threshold_niblack(img, window_size=25, k=0.8)
    niblack_bin = (img > niblack_thresh).astype(np.uint8) * 255

    # 6. Sauvola's Method
    sauvola_thresh = threshold_sauvola(img, window_size=25)
    sauvola_bin = (img > sauvola_thresh).astype(np.uint8) * 255

    # Add labels below each image
    global_l   = add_label(global_bin, "Global Thresholding")
    mean_l     = add_label(mean_bin, "Mean Adaptive")
    gaussian_l = add_label(gaussian_bin, "Gaussian Adaptive")
    otsu_l     = add_label(otsu_bin, "Otsu")
    niblack_l  = add_label(niblack_bin, "Niblack")
    sauvola_l  = add_label(sauvola_bin, "Sauvola")

    # Stack images (2 rows × 3 columns)
    top_row = np.hstack([global_l, mean_l, gaussian_l])
    bottom_row = np.hstack([otsu_l, niblack_l, sauvola_l])
    combined = np.vstack([top_row, bottom_row])

    out_name = file.replace(".png", "_binarization.png")
    cv2.imwrite(os.path.join(OUTPUT_DIR, out_name), combined)

print("Comparison images with labels generated.")
