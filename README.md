# Frida Kahlo: Vida y Obra — Video Vertical (9:16)

Proyecto reproducible para generar un video vertical estilo **Reel / TikTok / YouTube Short** (`1080×1920`, `30 fps`, ~1 minuto) dedicado a la vida y obra de **Frida Kahlo (1907–1954)**.

![Portada del video](output/cover.jpg)

## Qué incluye este repositorio

- **`output/frida_kahlo_vida_y_obra.mp4`**: Video vertical listo para publicar (`1080×1920`, H.264 + AAC estéreo).
- **`output/frida_kahlo_vida_y_obra.srt`**: Subtítulos en español sincronizados con precisión de palabra.
- **`output/cover.jpg`**: Portada vertical en alta resolución para Reels / Shorts / TikTok.
- **`assets/scenes/`**: Seis ilustraciones originales en formato `9:16` inspiradas en el modernismo y arte popular mexicano.
- **`script.json`**: Guion narrativo, encabezados de capítulos y parámetros de movimiento cinematográfico (*Ken Burns*).
- **`build_video.py`**: Pipeline completo en Python que genera:
  1. Narración en español de México con voz neuronal (`es-MX-DaliaNeural` vía `edge-tts`) y marcas de tiempo por palabra.
  2. Banda sonora original sintetizada (guitarra acústica estilo bolero/valseado mexicano + colchón armónico cálido) con atenuación automática (*ducking*) durante la locución.
  3. Composición cinematográfica cuadro por cuadro (`Ken Burns`, fundidos cruzados, tarjetas de capítulo, subtítulos con resaltado de palabra activa, barra de progreso y cita final).

## Estructura narrativa (6 escenas)

| # | Capítulo | Época / Tema | Narración |
|---|---|---|---|
| 01 | **La Casa Azul** | 1907 | En 1907, en la Casa Azul de Coyoacán, nació Magdalena Carmen Frida Kahlo: una artista destinada a transformar el dolor en arte inmortal. |
| 02 | **El accidente y el espejo** | 1925 | A los dieciocho años, un grave accidente de autobús la dejó postrada. Con un espejo sobre su cama, comenzó a pintarse a sí misma: su propia realidad. |
| 03 | **Pasión y raíces populares** | México | Su matrimonio con el muralista Diego Rivera marcó su vida de pasión y tormenta, mientras abrazaba con orgullo las raíces indígenas y el folclore mexicano. |
| 04 | **El universo simbólico** | Su obra | Sus autorretratos mezclaron simbolismo, naturaleza y emoción cruda. Obras como Las Dos Fridas y La Columna Rota convirtieron la vulnerabilidad en fuerza. |
| 05 | **Ícono de autenticidad** | Identidad | Con sus trenzas, flores y trajes tehuanos, Frida desafió los cánones de belleza y género, volviéndose símbolo de autenticidad, rebeldía y libertad. |
| 06 | **¡Viva la Vida!** | 1954 | Antes de morir en 1954, pintó sandías vibrantes con un mensaje eterno: Viva la Vida. Hoy, Frida Kahlo sigue inspirando al mundo entero. |

> *«Pies, ¿para qué los quiero si tengo alas pa' volar?»* — Frida Kahlo (1907–1954)

## Cómo regenerar o personalizar el video

### Requisitos

- Python 3.10+
- `ffmpeg` instalado en el sistema
- Fuentes Noto (`fonts-noto-core` en Ubuntu/Debian)

### Instalación y ejecución

```bash
pip install -r requirements.txt
python3 build_video.py
```

Puedes editar textos, voz, velocidad o movimientos de cámara directamente en [`script.json`](script.json) y volver a ejecutar `python3 build_video.py`.
