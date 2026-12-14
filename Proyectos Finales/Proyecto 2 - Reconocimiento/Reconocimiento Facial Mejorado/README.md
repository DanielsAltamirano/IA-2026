# 👤 Proyecto: Reconocimiento Facial Mejorado

Aplicación de escritorio con interfaz gráfica moderna para detección y reconocimiento facial en tiempo real, impulsada por **YuNet + SFace (Deep Learning en OpenCV)** como motor principal y modelos clásicos (**LBPH, Eigenfaces y Fisherfaces**) bajo demanda.

---

## ✨ Novedades y Mejoras Implementadas

- **Motor principal `YuNet + SFace` (rasgos faciales 128D)**: detecta 5 puntos clave del rostro (ojos, nariz, boca), alinea la cara a `112×112` y compara embeddings geométricos por similitud coseno. Resiste **cambios de iluminación, lentes y barba** mucho mejor que los métodos basados en píxeles.
- **Actualizaciones instantáneas y cero congelamientos**:
  - Caché incremental de embeddings (`embeddings_sface.npz`): activar o desactivar una persona tarda **< 0.1 s**, y registrar una nueva toma ~1–2 s.
  - Entrenamiento **bajo demanda** de un solo modelo cuando cambias a `LBPH`, `Eigenfaces` o `Fisherfaces`.
  - Borrado de carpetas (`shutil.rmtree`), lectura de miniaturas y recarga de modelos en hilos secundarios sin bloquear la ventana ni el video.
- **Mejoras en modelos clásicos**: normalización fotométrica (División Gaussiana / Retinex + `CLAHE`) y máscara elíptica suave para reducir sensibilidad a sombras y fondo.
- **Detección multifacial en vivo**: identifica varios rostros simultáneamente (verde `Nombre · %` para reconocidos, rojo `Desconocido` para no reconocidos) con contador en pantalla y suavizado temporal de 5 frames.
- **Gestión completa por nombre**: captura guiada en 4 etapas (60/120/200 fotos con filtro de nitidez Laplaciano), switch de **Activar / Desactivar** sin borrar fotos y botón **Eliminar** con confirmación.

---

## 📋 Requisitos e Instalación

Requiere Python 3.10+ (probado en Python 3.12) y los paquetes de `requirements.txt`:

```bash
pip install -r requirements.txt
```

> **Nota:** Los modelos ONNX oficiales (`face_detection_yunet_2023mar.onnx` y `face_recognition_sface_2021dec.onnx`) ya se encuentran incluidos dentro de `data/`.

---

## 🚀 Cómo Ejecutar

### Opción 1: Aplicación gráfica (recomendada)
Haz doble clic en `ejecutar_app.bat` o ejecuta:

```bash
python app_reconocimiento.py
```

### Opción 2: Scripts originales de consola (respaldo)
Se conservan intactos los tres scripts originales:
1. `python 1_capturar_rostros.py`
2. `python 2_entrenar_modelo.py`
3. `python 3_reconocimiento.py`

---

## 📁 Estructura del Proyecto

- `app_reconocimiento.py`: Interfaz gráfica principal (`CustomTkinter` + `Pillow`).
- `motor_facial.py`: Motor de dataset, `YuNet + SFace`, modelos clásicos bajo demanda y rastreo temporal.
- `ejecutar_app.bat`: Lanzador directo para Windows.
- `requirements.txt`: Dependencias del entorno.
- `embeddings_sface.npz`: Caché de centroides y prototipos faciales de `SFace`.
- `usuarios_config.json`: Usuarios desactivados y firmas de actualización por modelo.
- `data/`: Modelos ONNX (`YuNet` y `SFace`) y clasificadores Haar Cascade.
- `dataset/`: Carpetas por persona con sus muestras faciales.
- `Guia_Presentacion_Reconocimiento_Facial.pdf`: Guía condensada de estudio y defensa oral.
