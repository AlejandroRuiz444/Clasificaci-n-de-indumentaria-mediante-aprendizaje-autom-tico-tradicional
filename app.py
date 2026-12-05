"""Plataforma web (Streamlit) del proyecto. Uso: streamlit run app.py

Pestañas: 1) analizar foto o video (Examen 3: YOLOX + zonas + SVM), 2) clasificar un recorte (Examen 2),
3) resultados del proyecto. Es un prototipo académico: la apariencia de una prenda no certifica protección ni cumplimiento de normas.
"""
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import predict as P
from src.detector import PersonDetector
from src import zones_pose as ZP
from src.pose import PoseEstimator
from src.video import SVM_V2, annotate
from src.zones import load_props

ROOT = Path(__file__).parent
st.set_page_config(page_title="Inspección de indumentaria", page_icon="🦺", layout="wide")


@st.cache_resource
def modelos():
    return PersonDetector(), P.load(SVM_V2), load_props(), PoseEstimator(), ZP.load()


def leer(img_bytes):
    return cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)


def bgr2rgb(a):
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


st.title("🦺 Inspección de indumentaria de seguridad")
st.caption("Prototipo académico · Visión por Computador UTP 2026-2. Reconoce la *apariencia* de casco, chaleco y botas "
           "(y su ausencia). **No certifica** protección ni cumplimiento de normas.")

t_img, t_rec, t_res = st.tabs(["📷 Analizar foto o video", "✂️ Clasificar un recorte", "📊 Resultados"])

# ---------- Examen 3: foto o video ----------
with t_img:
    st.markdown("**Cómo funciona:** YOLOX localiza a cada persona → RTMPose da sus puntos del cuerpo → se derivan zonas que siguen la postura (cabeza, torso y una por bota) → "
                "el SVM del Examen 2 clasifica cada zona. Verde = lleva la prenda, rojo = no la lleva (`no_*`).")
    up = st.file_uploader("Sube una foto o un video corto", type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])
    if up is not None:
        det_model, saved, props, pose, par = modelos()
        T = {"clasificador": []}
        if up.type.startswith("image"):
            frame = leer(up.getvalue())
            t = time.perf_counter()
            det = det_model.detect(frame)
            t_det = (time.perf_counter() - t) * 1000
            out = annotate(frame.copy(), det, saved, props, T, pose, par)
            c1, c2 = st.columns(2)
            c1.image(bgr2rgb(frame), caption="Original", width='stretch')
            c2.image(bgr2rgb(out), caption=f"{len(det)} persona(s) detectada(s)", width='stretch')
            st.info(f"Detector: {t_det:.0f} ms · clasificador: {sum(T['clasificador']):.0f} ms en total "
                    f"({len(T['clasificador'])} zonas)")
            if len(det) == 0:
                st.warning("No se detectó ninguna persona. Prueba con una foto donde el cuerpo se vea completo.")
        else:
            paso = st.slider("Procesar 1 de cada N fotogramas (más alto = más rápido)", 1, 10, 3)
            if st.button("Procesar video", type="primary"):
                with tempfile.TemporaryDirectory() as d:
                    src, dst = Path(d) / "in.mp4", Path(d) / "out.mp4"
                    src.write_bytes(up.getvalue())
                    cap = cv2.VideoCapture(str(src))
                    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                    fps, W, H = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(3)), int(cap.get(4))
                    # mp4v no se reproduce en el navegador; se guarda y se ofrece descarga + vista de fotogramas
                    w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
                    bar, last, n, muestras = st.progress(0.0), np.zeros((0, 5)), 0, []
                    t0 = time.perf_counter()
                    while True:
                        ok, fr = cap.read()
                        if not ok:
                            break
                        if n % paso == 0:
                            last = det_model.detect(fr)
                        fr = annotate(fr, last, saved, props, T, pose, par)
                        w.write(fr)
                        if n % max(1, n_tot // 4) == 0 and len(muestras) < 4:
                            muestras.append(bgr2rgb(fr))
                        n += 1
                        bar.progress(min(1.0, n / n_tot))
                    cap.release()
                    w.release()
                    seg = time.perf_counter() - t0
                    st.success(f"{n} fotogramas en {seg:.1f} s ({n / seg:.1f} fps)")
                    st.image(muestras, caption=[f"muestra {i + 1}" for i in range(len(muestras))], width=300)
                    st.download_button("⬇️ Descargar video anotado", dst.read_bytes(), "video_anotado.mp4", "video/mp4")

# ---------- Examen 2: recorte ----------
with t_rec:
    st.markdown("Sube el **recorte de una sola prenda** (casco, chaleco, botas, guantes o gafas, o su ausencia). "
                "Clasifica el SVM del Examen 2 (HOG + HSV).")
    up2 = st.file_uploader("Recorte", type=["jpg", "jpeg", "png"], key="rec")
    if up2 is not None:
        saved = P.load()  # SVM original del Examen 2
        img = leer(up2.getvalue())
        label, scores = P.predict(saved, img)
        c1, c2 = st.columns([1, 2])
        c1.image(bgr2rgb(img), caption="Recorte", width='stretch')
        c2.metric("Categoría predicha", label)
        df = pd.DataFrame({"clase": scores.keys(), "puntuación": scores.values()}).sort_values("puntuación", ascending=False)
        c2.bar_chart(df, x="clase", y="puntuación")
        c2.caption("Puntuaciones de decisión del SVM, no probabilidades calibradas.")

# ---------- Resultados ----------
with t_res:
    m = json.loads((ROOT / "results/metrics/metrics.json").read_text(encoding="utf-8"))
    cmp_ = json.loads((ROOT / "results/metrics/compare.json").read_text(encoding="utf-8"))
    st.subheader("Examen 2 · clasificador sobre recortes (test, 2 407 recortes)")
    a, b = st.columns(2)
    a.metric("Accuracy", f"{m['accuracy']:.3f}")
    b.metric("macro-F1", f"{m['macro_f1']:.3f}")
    rep = json.loads((ROOT / "results/metrics/classification_report.json").read_text(encoding="utf-8"))
    filas = {k: v for k, v in rep.items() if isinstance(v, dict) and k not in ("macro avg", "weighted avg")}
    st.dataframe(pd.DataFrame(filas).T[["precision", "recall", "f1-score", "support"]].round(3), width='stretch')
    c1, c2 = st.columns(2)
    c1.image(str(ROOT / "results/figures/confusion_matrix.png"), caption="Matriz de confusión (test)")
    c2.image(str(ROOT / "results/figures/examples_errors.png"), caption="Ejemplos de errores")
    st.subheader("Examen 3 · regiones manuales vs automáticas")
    v2 = json.loads((ROOT / "results/metrics/compare_v2.json").read_text(encoding="utf-8"))["ablaciones"]
    t = pd.DataFrame({"macro-F1": {"Manuales (cajas anotadas)": cmp_["manual_todos"]["macro_f1"]} | {k: v["macro_f1"] for k, v in v2.items()}}).round(3)
    st.dataframe(t, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.image(str(ROOT / "results/figures/confusion_manual.png"), caption="Regiones manuales (0,875)")
    c2.image(str(ROOT / "results/figures/confusion_auto.png"), caption="v1: zonas fijas (0,634)")
    c3.image(str(ROOT / "results/figures/confusion_auto_v2.png"), caption="v2: zonas por pose + SVM reentrenado (0,802)")
    with st.expander("Datos completos de la comparación (compare.json)"):
        st.json(cmp_)
    st.warning("La comparación del Examen 3 se hizo sobre imágenes `val` del dataset con cajas anotadas por Ultralytics, "
               "no sobre videos propios anotados a mano.")
