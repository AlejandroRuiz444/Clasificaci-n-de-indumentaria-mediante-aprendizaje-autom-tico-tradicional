"""E2-3: conteos reales del dataset (cajas, imágenes y tamaño de caja por clase y partición)."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/construction-ppe")
names = yaml.safe_load((ROOT / "data.yaml").read_text())["names"]

boxes = Counter()  # (split, clase) -> cajas
imgs = defaultdict(set)  # (split, clase) -> imágenes distintas
minside = defaultdict(list)  # clase -> lado menor en px
bad = 0
for split in ("train", "val"):
    for lab in sorted((ROOT / "labels" / split).glob("*.txt")):
        img = next((ROOT / "images" / split).glob(lab.stem + ".*"), None)
        if img is None:
            bad += 1
            continue
        W, H = Image.open(img).size
        for ln in lab.read_text().split("\n"):
            p = ln.split()
            if not p:
                continue
            if len(p) != 5:  # formato YOLO de cajas: clase cx cy w h
                bad += 1
                continue
            c = names[int(p[0])]
            boxes[(split, c)] += 1
            imgs[(split, c)].add(lab.stem)
            minside[c].append(min(float(p[3]) * W, float(p[4]) * H))

rows = ["| clase | cajas train | cajas val | imgs train | imgs val | lado menor mediana (px) | % con lado menor < 24 px |", "|---|---|---|---|---|---|---|"]
for c in names.values():
    m = np.array(minside[c]) if minside[c] else np.array([0.0])
    rows.append(f"| {c} | {boxes[('train', c)]} | {boxes[('val', c)]} | {len(imgs[('train', c)])} | {len(imgs[('val', c)])} | {np.median(m):.0f} | {100 * (m < 24).mean():.0f} |")
rows.append(f"| **total** | {sum(v for (s, _), v in boxes.items() if s == 'train')} | {sum(v for (s, _), v in boxes.items() if s == 'val')} | | | | |")
print("\n".join(rows))
print("líneas o imágenes anómalas:", bad)

# duplicados exactos por sha256 (manifest.jsonl del dataset)
man = [json.loads(x) for x in (ROOT / "manifest.jsonl").read_text().splitlines() if x.strip()]
by_hash = defaultdict(list)
for m in man:
    by_hash[m["sha256"]].append((m["split"], m["file"]))
dup = {h: v for h, v in by_hash.items() if len(v) > 1}
cross = {h: v for h, v in dup.items() if len({s for s, _ in v}) > 1}
print(f"imágenes en manifest: {len(man)} | hashes repetidos: {len(dup)} | repetidos entre train y val: {len(cross)}")
