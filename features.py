import cv2
import numpy as np
import os

from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.morphology import skeletonize


def save_debug(save_dir, subfolder, filename, img):
    if save_dir is None:
        return
    path = os.path.join(save_dir, subfolder)
    os.makedirs(path, exist_ok=True)
    cv2.imwrite(os.path.join(path, filename), img)


def draw_shape(img, mask):
    vis = img.copy()

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return vis

    cnt = max(contours, key=cv2.contourArea)

    # contour
    cv2.drawContours(vis, [cnt], -1, (0,255,0), 2)

    # convex hull
    hull = cv2.convexHull(cnt)
    cv2.drawContours(vis, [hull], -1, (255,0,0), 2)

    # bounding box
    x,y,w,h = cv2.boundingRect(cnt)
    cv2.rectangle(vis, (x,y), (x+w,y+h), (0,0,255), 2)

    return vis


def draw_venation(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 30, 100)

    skeleton = skeletonize(edges > 0)

    vis = img.copy()
    vis[skeleton] = (0,255,255)

    return vis


def draw_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    vis = img.copy()
    vis[edges > 0] = (255,255,0)

    return vis


def draw_texture(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_norm = (lbp / lbp.max() * 255).astype(np.uint8)

    vis = cv2.applyColorMap(lbp_norm, cv2.COLORMAP_JET)
    return vis


def draw_combined(img, mask):
    vis = img.copy()

    # shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        cv2.drawContours(vis, [cnt], -1, (0,255,0), 2)

    # edges
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    vis[edges > 0] = (255,255,0)

    # venation
    skeleton = skeletonize(edges > 0)
    vis[skeleton] = (0,0,255)

    return vis


#todo: fix
def shape_features(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {}

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    x, y, w, h = cv2.boundingRect(cnt)

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)

    compactness = (perimeter ** 2) / (area + 1e-6)
    solidity = area / (hull_area + 1e-6)
    extent = area / (w * h + 1e-6)
    aspect_ratio = w / (h + 1e-6)

    eccentricity = 0
    if len(cnt) >= 5:
        ellipse = cv2.fitEllipse(cnt)
        (_, _), (MA, ma), _ = ellipse
        eccentricity = MA / (ma + 1e-6)

    hu = cv2.HuMoments(cv2.moments(cnt)).flatten()

    return {
        "area": area,
        "perimeter": perimeter,
        "compactness": compactness,
        "solidity": solidity,
        "extent": extent,
        "aspect_ratio": aspect_ratio,
        "eccentricity": eccentricity,
        **{f"hu_{i}": hu[i] for i in range(len(hu))}
    }


def colour_features(img, mask):
    pixels = img[mask == 255]

    if len(pixels) == 0:
        return {}

    mean = np.mean(pixels, axis=0)
    std = np.std(pixels, axis=0)

    return {
        "mean_r": mean[2],
        "mean_g": mean[1],
        "mean_b": mean[0],
        "std_r": std[2],
        "std_g": std[1],
        "std_b": std[0],
    }


def glcm_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = (gray / 16).astype("uint8")

    glcm = graycomatrix(gray, [1], [0], 16, symmetric=True, normed=True)

    return {
        "contrast": graycoprops(glcm, 'contrast')[0,0],
        "homogeneity": graycoprops(glcm, 'homogeneity')[0,0],
        "energy": graycoprops(glcm, 'energy')[0,0],
        "correlation": graycoprops(glcm, 'correlation')[0,0],
    }


def lbp_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0,10))
    hist = hist / (hist.sum() + 1e-6)

    return {f"lbp_{i}": hist[i] for i in range(len(hist))}


def venation_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    skeleton = skeletonize(edges > 0)

    return {
        "vein_density": np.sum(skeleton) / (gray.size + 1e-6)
    }

def extract_features(img, mask, name="sample", save_dir=None):

    masked = cv2.bitwise_and(img, img, mask=mask)
    save_debug(save_dir, "features", f"{name}_shape.png", draw_shape(img, mask))
    save_debug(save_dir, "features", f"{name}_venation.png", draw_venation(img))
    save_debug(save_dir, "features", f"{name}_edges.png", draw_edges(img))
    save_debug(save_dir, "features", f"{name}_texture.png", draw_texture(img))
    save_debug(save_dir, "features", f"{name}_combined.png", draw_combined(img, mask))

    f = {}

    f.update(shape_features(mask))
    f.update(colour_features(masked, mask))
    f.update(glcm_features(masked))
    f.update(lbp_features(masked))
    f.update(venation_features(masked))

    return f