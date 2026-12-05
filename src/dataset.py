"""E2-4: recorta cada caja YOLO y escribe data/splits/manifest.csv.

group_id = imagen original (todos sus recortes van a la misma partición).
Solo las clases de CLASSES; Person y forklift no son prendas. No se descarta nada por tamaño:
ancho y alto quedan en el manifiesto y el filtro se aplica al entrenar.
"""
import sys
from pathlib import Path

import cv2
import pandas as pd
import yaml

CLASSES = ["helmet", "no_helmet", "vest", "no_vest", "boots", "no_boots",
           "gloves", "no_gloves", "goggles", "no_goggle"]


def build(root="data/raw/construction-ppe", out="data/processed", manifest="data/splits/manifest.csv"):
    root, out = Path(root), Path(out)
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    rows, skipped = [], {"imagen_ilegible": 0, "caja_degenerada": 0}
    for split in ("train", "val"):
        for lab in sorted((root / "labels" / split).glob("*.txt")):
            img_path = next((root / "images" / split).glob(lab.stem + ".*"))
            img = cv2.imread(str(img_path))
            if img is None:
                skipped["imagen_ilegible"] += 1
                continue
            H, W = img.shape[:2]
            for i, ln in enumerate(l for l in lab.read_text().splitlines() if l.strip()):
                c, cx, cy, w, h = ln.split()
                label = names[int(c)]
                if label not in CLASSES:
                    continue
                cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                x1, y1 = max(0, round(cx - w / 2)), max(0, round(cy - h / 2))
                x2, y2 = min(W, round(cx + w / 2)), min(H, round(cy + h / 2))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    skipped["caja_degenerada"] += 1
                    continue
                dst = out / split / label / f"{lab.stem}_{i}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), img[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append(dict(image_path=dst.as_posix(), label=label, group_id=lab.stem,
                                 split=split, x1=x1, y1=y1, x2=x2, y2=y2,
                                 ancho=x2 - x1, alto=y2 - y1))
    df = pd.DataFrame(rows)
    Path(manifest).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest, index=False)
    return df, skipped


def leaky_groups(df):
    """group_id presentes en más de una partición (debe ser lista vacía)."""
    n = df.groupby("group_id")["split"].nunique()
    return list(n[n > 1].index)


if __name__ == "__main__":
    df, skipped = build(*sys.argv[1:])
    print(df.groupby(["label", "split"]).size().unstack(fill_value=0).loc[CLASSES])
    print("recortes:", len(df), "| grupos:", df.group_id.nunique(), "| omitidos:", skipped)
