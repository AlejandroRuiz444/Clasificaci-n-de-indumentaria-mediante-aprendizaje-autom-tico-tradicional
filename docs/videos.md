# Videos de prueba

**Los videos NO están en el repo** (`data/videos/` está en `.gitignore`): proceden de TikTok, no tienen licencia libre verificada y muestran personas identificables. Se usan **solo para evaluación interna**, sin redistribuirlos; en el repo solo se publican las anotaciones (`data/splits/anotaciones_video.csv`) y las métricas.

| Archivo | Descripción | Origen | Licencia | Rol |
|---|---|---|---|---|
| `Clip1.mp4` (576×1024, 26 s) | Tres obreros posando en una oficina, con casco y chaleco | TikTok, usuario visible en la marca de agua: `inside_spencer` (enlace no registrado) | **No verificada** (derechos del autor) | prueba |
| `Clip2.mp4` (478×850, 15 s) | Obreros trepando una columna de varilla, con arnés, vistos desde abajo | TikTok, usuario visible en la marca de agua: `celaquehn` (enlace no registrado) | **No verificada** | ajuste |
| `Clip3.mp4` (478×850, 10 s) | Obreros vaciando concreto y alisando piso, con casco, chaleco y botas | TikTok, usuario ilegible en la marca de agua (completar) | **No verificada** | prueba |
| `Clip4.mp4` (478×850, 18 s) | Un parque con gente trotando | TikTok | **No verificada** | **descartado**: no hay obra ni equipo de seguridad |

## Limitaciones (decirlas en el informe)
- Son 3 clips útiles, no 5: 1 de ajuste y 2 de prueba. Escenas distintas pero pocas personas, y el Clip 1 es una escena posada.
- Son videos verticales de baja resolución: las personas lejanas salen pequeñas.
- La licencia no está verificada. Preguntar al profesor si el uso interno es aceptable antes de entregar.

## Cómo reproducir la anotación y la comparación
```bash
python scripts/anotar_video.py data/videos/Clip3.mp4 data/splits/anotaciones_video.csv   # a mano, cada 2 s (reanudable)
python -m src.compare_video data/videos data/splits/anotaciones_video.csv                # manual vs automático
```
Anotadores y fecha: **a completar por quienes anoten** (no se registra aquí lo que no se ha hecho).
