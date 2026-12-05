"""Anotación manual de zonas en fotogramas de video (Examen 3). Escribe/añade filas a un CSV.

Uso: python scripts/anotar_video.py RUTA_CLIP.mp4 anotaciones.csv [segundos_entre_fotogramas=2]

Por cada fotograma muestreado y por cada persona:
  1. Dibuja la caja de la PERSONA (ENTER confirma; ESC o caja vacía = no hay más personas en este fotograma).
  2. Dibuja la caja de la CABEZA, el TORSO y cada BOTA (ENTER confirma; ESC = esa zona no se ve / no hay más).
     Después de cada caja pulsa la clase: cabeza h=helmet n=no_helmet | torso v=vest n=no_vest | pies b=boots n=no_boots.
Si el fotograma no tiene personas (p. ej. pantalla final de la app), deja la primera caja vacía.
Los fotogramas ya anotados en el CSV se saltan, así que se puede continuar otro día.
"""
import csv
import sys
from pathlib import Path

import cv2

ZONAS = [("head", {"h": "helmet", "n": "no_helmet"}), ("torso", {"v": "vest", "n": "no_vest"}), ("feet", {"b": "boots", "n": "no_boots"})]
COLS = ["clip", "frame", "persona", "zona", "clase", "x1", "y1", "x2", "y2", "px1", "py1", "px2", "py2"]


def caja(img, texto):
    v = img.copy()
    cv2.putText(v, texto, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    x, y, w, h = cv2.selectROI("anotar", v, showCrosshair=False)
    return (x, y, x + w, y + h) if w > 1 and h > 1 else None


def clase(img, opciones):
    v = img.copy()
    cv2.putText(v, "clase: " + " ".join(f"{k}={c}" for k, c in opciones.items()), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.imshow("anotar", v)
    while True:
        k = chr(cv2.waitKey(0) & 0xFF)
        if k in opciones:
            return opciones[k]


def main(clip, salida, cada=2.0):
    clip, salida = Path(clip), Path(salida)
    hechos = set()
    if salida.exists():
        with open(salida, newline="", encoding="utf-8") as f:
            hechos = {(r["clip"], int(r["frame"])) for r in csv.DictReader(f)}
    nuevo = not salida.exists()
    cap = cv2.VideoCapture(str(clip))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    with open(salida, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(COLS)
        for fr in range(0, n, max(1, int(round(fps * cada)))):
            if (clip.name, fr) in hechos:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            ok, img = cap.read()
            if not ok:
                break
            p = 0
            while (pb := caja(img, f"{clip.name} fotograma {fr}: PERSONA {p + 1} (ESC = no hay mas)")) is not None:
                for zona, ops in ZONAS:
                    while (zb := caja(img, f"persona {p + 1}: {zona.upper()} (ESC = no se ve / no hay mas)")) is not None:
                        w.writerow([clip.name, fr, p, zona, clase(img, ops), *zb, *pb])
                        f.flush()
                        if zona != "feet":
                            break
                p += 1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 2.0)
