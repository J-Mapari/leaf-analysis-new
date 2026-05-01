import os
import cv2
import numpy as np
import pandas as pd

from pipeline.segment import segment_leaf
from pipeline.features import extract_features
from pipeline.metadata import parse_xml


def process(folder, output_root):
    split_name = os.path.basename(folder)

    split_dir = os.path.join(output_root, split_name)
    seg_dir = os.path.join(split_dir, "segmentations")
    fallback_dir = os.path.join(split_dir, "fallback")
    debug_dir = os.path.join(split_dir, "debug")

    os.makedirs(split_dir, exist_ok=True)
    os.makedirs(seg_dir, exist_ok=True)
    os.makedirs(fallback_dir, exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)

    rows = []

    files = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]

    for i, file in enumerate(files):
        base = file.rsplit(".", 1)[0]

        img_path = os.path.join(folder, file)
        xml_path = os.path.join(folder, base + ".xml")

        if not os.path.exists(xml_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        print(f"[{split_name}] {i+1}/{len(files)} → {file}")

        crop, mask, contour, overlay, quality, failed = segment_leaf(
            img, base, save_dir=debug_dir
        )

        if crop is None:
            continue

        if failed:
            # rare case only
            full_mask = np.ones(img.shape[:2], dtype=np.uint8) * 255

            feats = extract_features(
                img, full_mask, base + "_fallback", save_dir=debug_dir
            )

            seg_mode = "fallback"

            cv2.imwrite(
                os.path.join(fallback_dir, f"{base}.png"),
                img
            )

        else:
            feats = extract_features(
                crop, mask, base, save_dir=debug_dir
            )

            seg_mode = "segmented"

            cv2.imwrite(
                os.path.join(seg_dir, f"{base}.png"),
                overlay
            )

        meta = parse_xml(xml_path)
        if meta is None:
            continue

        rows.append({
            "image": file,
            "seg_failed": int(failed),
            "seg_quality": float(quality),
            "seg_mode": seg_mode,
            **meta,
            **feats
        })

    df = pd.DataFrame(rows)

    csv_path = os.path.join(split_dir, f"{split_name}.csv")
    backup_path = os.path.join(split_dir, f"{split_name}_backup.csv")

    df.to_csv(csv_path, index=False)
    df.to_csv(backup_path, index=False)

    print(f"\nSaved: {csv_path}")
    print("Total samples:", len(df))
    if len(df) > 0:
        print("Fallback count:", int((df["seg_failed"] == 1).sum()))


if __name__ == "__main__":
    OUTPUT_ROOT = "outputs"

    process("data/train", OUTPUT_ROOT)

    process("data/test", OUTPUT_ROOT)