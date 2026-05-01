import numpy as np
import cv2
import os

def save_debug(save_dir, subfolder, filename, img):
    if save_dir is None:
        return
    path = os.path.join(save_dir, subfolder)
    os.makedirs(path, exist_ok=True)
    cv2.imwrite(os.path.join(path, filename), img)


def segment_leaf(img, name="sample", save_dir=None):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    white_ratio = np.mean(thresh == 255)
    if white_ratio > 0.6:
        thresh = cv2.bitwise_not(thresh)

    save_debug(save_dir, "segment", f"{name}_thresh.png", thresh)

    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    save_debug(save_dir, "segment", f"{name}_clean.png", mask)

    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        full_mask = np.ones(img.shape[:2], dtype=np.uint8) * 255
        return img, full_mask, img, img, 0.0, 1

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    cnt = contours[0]

    area = cv2.contourArea(cnt)
    img_area = img.shape[0] * img.shape[1]
    fill_ratio = area / (img_area + 1e-6)

    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [cnt], -1, 255, -1)

    x, y, w, h = cv2.boundingRect(cnt)

    crop = img[y:y+h, x:x+w]
    crop_mask = clean_mask[y:y+h, x:x+w]

    overlay = crop.copy()
    overlay[crop_mask == 0] = (0,0,0)

    save_debug(save_dir, "segment", f"{name}_final.png", crop_mask)

    return crop, crop_mask, img, overlay, float(fill_ratio), 0