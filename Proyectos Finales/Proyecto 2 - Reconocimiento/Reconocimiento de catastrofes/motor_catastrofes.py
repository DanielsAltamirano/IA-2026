from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELOS_DIR = BASE_DIR / "modelos"
RESULTADOS_DIR = BASE_DIR / "resultados"
LABELS_PATH = MODELOS_DIR / "labels.json"
METRICAS_PATH = MODELOS_DIR / "metricas_modelos.json"

EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

CLASES_ORDENADAS: Tuple[str, ...] = (
    "incendio",
    "inundacion",
    "normal",
    "terremoto",
    "tornado",
    "tsunami",
)

CLASES_CATASTROFES: Dict[str, Dict[str, object]] = {
    "incendio": {
        "nombre": "Incendio",
        "severidad": "Alerta Crítica",
        "es_catastrofe": True,
        "color_rgb": (255, 69, 58),
        "color_hex": ("#D70015", "#FF453A"),
        "descripcion": "Fuego activo, llamas o humo denso",
    },
    "inundacion": {
        "nombre": "Inundación",
        "severidad": "Alerta Alta",
        "es_catastrofe": True,
        "color_rgb": (50, 173, 230),
        "color_hex": ("#0077B6", "#32ADE6"),
        "descripcion": "Calles, viviendas o zonas anegadas",
    },
    "normal": {
        "nombre": "Sin catástrofe",
        "severidad": "Escena Segura",
        "es_catastrofe": False,
        "color_rgb": (48, 209, 88),
        "color_hex": ("#248A3D", "#30D158"),
        "descripcion": "Escena cotidiana o entorno estable",
    },
    "terremoto": {
        "nombre": "Terremoto",
        "severidad": "Alerta Crítica",
        "es_catastrofe": True,
        "color_rgb": (255, 159, 10),
        "color_hex": ("#B25000", "#FF9F0A"),
        "descripcion": "Colapso estructural, grietas o escombros",
    },
    "tornado": {
        "nombre": "Tornado",
        "severidad": "Alerta Crítica",
        "es_catastrofe": True,
        "color_rgb": (191, 90, 242),
        "color_hex": ("#8944AB", "#BF5AF2"),
        "descripcion": "Vórtice embudo o tormenta rotatoria",
    },
    "tsunami": {
        "nombre": "Tsunami",
        "severidad": "Alerta Crítica",
        "es_catastrofe": True,
        "color_rgb": (10, 132, 255),
        "color_hex": ("#005BB5", "#0A84FF"),
        "descripcion": "Ola gigante rompiendo sobre costa o ciudad",
    },
}

CONFIG_MODELOS: Dict[str, Dict[str, object]] = {
    "CNN Propia": {
        "img_size": (96, 96),
        "keras_path": MODELOS_DIR / "modelo_cnn_catastrofes.keras",
        "tflite_path": MODELOS_DIR / "modelo_cnn_catastrofes.tflite",
        "descripcion": "CNN propia desde cero (96×96×3 · 4 bloques Conv2D + GAP/GMP + Dense 128)",
    },
}


@dataclass
class ClaseInfo:
    clave: str
    nombre: str
    conteo: int
    primera_foto: Optional[Path]
    color_hex: Tuple[str, str]


@dataclass
class ResultadoCatastrofe:
    clave: str
    nombre: str
    severidad: str
    confianza: float
    confianza_pct: int
    es_catastrofe: bool
    reconocido: bool
    color_rgb: Tuple[int, int, int]
    color_hex: Tuple[str, str]
    probabilidades: Dict[str, float]
    latencia_ms: float
    modelo: str


def leer_bgr_utf8(ruta: Path) -> Optional[np.ndarray]:
    """Lee una imagen de disco tolerando rutas Unicode o sincronizadas en Drive."""
    if not ruta.exists():
        return None
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
    except OSError:
        return None
    if datos.size == 0:
        return None
    return cv.imdecode(datos, cv.IMREAD_COLOR)


def guardar_bytes_atomico(ruta: Path, contenido: bytes) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(ruta.suffix + ".tmp")
    tmp.write_bytes(contenido)
    os.replace(tmp, ruta)


def guardar_json_atomico(ruta: Path, datos: object) -> None:
    texto = json.dumps(datos, ensure_ascii=False, indent=2)
    guardar_bytes_atomico(ruta, texto.encode("utf-8"))


def guardar_jpg_utf8(ruta: Path, img_bgr: np.ndarray, calidad: int = 88) -> bool:
    ok, buf = cv.imencode(".jpg", img_bgr, [int(cv.IMWRITE_JPEG_QUALITY), calidad])
    if not ok:
        return False
    guardar_bytes_atomico(ruta, buf.tobytes())
    return True


def redimensionar_max_lado(img_bgr: np.ndarray, max_lado: int = 320) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if max(h, w) <= max_lado:
        return img_bgr
    escala = max_lado / float(max(h, w))
    nw = max(1, int(round(w * escala)))
    nh = max(1, int(round(h * escala)))
    return cv.resize(img_bgr, (nw, nh), interpolation=cv.INTER_AREA)


def construir_cnn_propia(
    num_clases: int = len(CLASES_ORDENADAS),
    img_size: Tuple[int, int] = (96, 96),
) -> keras.Model:
    """Arquitectura CNN 100% propia (familia facial/CNNriesgo) para fotograma completo RGB."""
    entrada = keras.Input(shape=(img_size[0], img_size[1], 3), dtype="float32", name="fotograma")
    x = layers.Rescaling(1.0 / 255.0, name="normalizacion_0_1")(entrada)
    reg = keras.regularizers.l2(1e-4)

    # Bloques 1 y 2
    for idx, filtros in enumerate((32, 64), start=1):
        x = layers.Conv2D(
            filtros, kernel_size=(3, 3), padding="same", use_bias=False,
            kernel_regularizer=reg, name=f"conv_{idx}",
        )(x)
        x = layers.BatchNormalization(momentum=0.90, name=f"bn_{idx}")(x)
        x = layers.LeakyReLU(negative_slope=0.1, name=f"lrelu_{idx}")(x)
        x = layers.MaxPooling2D((2, 2), padding="same", name=f"pool_{idx}")(x)

    # Bloque 3 (doble convolución 128 para rasgos compuestos de escena)
    for sub in ("3a", "3b"):
        x = layers.Conv2D(
            128, kernel_size=(3, 3), padding="same", use_bias=False,
            kernel_regularizer=reg, name=f"conv_{sub}",
        )(x)
        x = layers.BatchNormalization(momentum=0.90, name=f"bn_{sub}")(x)
        x = layers.LeakyReLU(negative_slope=0.1, name=f"lrelu_{sub}")(x)
    x = layers.MaxPooling2D((2, 2), padding="same", name="pool_3")(x)

    # Bloque 4
    x = layers.Conv2D(
        192, kernel_size=(3, 3), padding="same", use_bias=False,
        kernel_regularizer=reg, name="conv_4",
    )(x)
    x = layers.BatchNormalization(momentum=0.90, name="bn_4")(x)
    x = layers.LeakyReLU(negative_slope=0.1, name="lrelu_4")(x)
    x = layers.MaxPooling2D((2, 2), padding="same", name="pool_4")(x)

    # Agregación global invariante a posición (evita el cuello de botella de Flatten)
    gap = layers.GlobalAveragePooling2D(name="gap")(x)
    gmp = layers.GlobalMaxPooling2D(name="gmp")(x)
    x = layers.Concatenate(name="fusion_global")([gap, gmp])

    x = layers.Dropout(0.35, name="drop_1")(x)
    x = layers.Dense(
        128, activation="linear", kernel_regularizer=reg, name="embedding_escena"
    )(x)
    x = layers.LeakyReLU(negative_slope=0.1, name="lrelu_densa")(x)
    x = layers.Dropout(0.30, name="drop_2")(x)
    salida = layers.Dense(num_clases, activation="softmax", name="salida_softmax")(x)
    return keras.Model(inputs=entrada, outputs=salida, name="cnn_catastrofes_propia")


def _evaluar_tflite_muestra(
    tflite_bytes: bytes, x_val: np.ndarray, y_val: np.ndarray
) -> float:
    interp = tf.lite.Interpreter(model_content=tflite_bytes, num_threads=4)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    n = min(len(x_val), 100)
    aciertos = 0
    for i in range(n):
        muestra = x_val[i : i + 1].astype(np.float32)
        interp.set_tensor(in_det["index"], muestra)
        interp.invoke()
        pred = int(np.argmax(interp.get_tensor(out_det["index"])[0]))
        if pred == int(y_val[i]):
            aciertos += 1
    return aciertos / max(1, n)


def exportar_a_tflite(
    modelo: keras.Model,
    tflite_path: Path,
    img_size: Tuple[int, int],
    x_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Path:
    """Exporta un modelo Keras a TFLite float32 optimizado para delegado CPU XNNPACK."""
    del img_size, x_val, y_val
    convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    bytes_tflite = convertidor.convert()
    guardar_bytes_atomico(tflite_path, bytes_tflite)
    return tflite_path


def cargar_arrays_dataset(
    dataset_dir: Path,
    img_size: Tuple[int, int],
    clases: Sequence[str] = CLASES_ORDENADAS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Carga y redimensiona en memoria las imágenes RGB de todas las clases."""
    imagenes: List[np.ndarray] = []
    etiquetas: List[int] = []

    for idx_clase, clave in enumerate(clases):
        carpeta = dataset_dir / clave
        if not carpeta.exists():
            continue
        archivos = sorted(
            p for p in carpeta.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONES_IMAGEN
        )
        for ruta in archivos:
            bgr = leer_bgr_utf8(ruta)
            if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
                continue
            redim = cv.resize(bgr, (img_size[1], img_size[0]), interpolation=cv.INTER_AREA)
            rgb = cv.cvtColor(redim, cv.COLOR_BGR2RGB)
            imagenes.append(rgb)
            etiquetas.append(idx_clase)

    if not imagenes:
        raise RuntimeError(f"No se encontraron imágenes válidas en {dataset_dir}")

    return np.asarray(imagenes, dtype=np.uint8), np.asarray(etiquetas, dtype=np.int32)


def _augment_batch(
    img: tf.Tensor, label: tf.Tensor, img_size: Tuple[int, int], num_clases: int
) -> Tuple[tf.Tensor, tf.Tensor]:
    img = tf.cast(img, tf.float32)
    img = tf.image.random_flip_left_right(img)
    escala_pad = (int(round(img_size[0] * 1.10)), int(round(img_size[1] * 1.10)))
    img = tf.image.resize(img, escala_pad, method="bilinear")
    img = tf.image.random_crop(img, size=[img_size[0], img_size[1], 3])
    img = tf.image.random_brightness(img, max_delta=14.0)
    img = tf.image.random_contrast(img, lower=0.88, upper=1.12)
    img = tf.image.random_saturation(img, lower=0.88, upper=1.15)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, tf.one_hot(label, depth=num_clases)


def crear_datasets_tf(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 32,
    num_clases: int = len(CLASES_ORDENADAS),
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    img_size = (int(x_train.shape[1]), int(x_train.shape[2]))
    rotador = layers.RandomRotation(0.025, fill_mode="reflect", seed=42)
    ds_train = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(min(len(x_train), 2000), seed=42, reshuffle_each_iteration=True)
        .map(
            lambda im, lb: _augment_batch(im, lb, img_size, num_clases),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .batch(batch_size)
        .map(
            lambda bx, by: (tf.clip_by_value(rotador(bx, training=True), 0.0, 255.0), by),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=num_clases)
    ds_val = (
        tf.data.Dataset.from_tensor_slices((x_val.astype(np.float32), y_val_oh))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return ds_train, ds_val


def calcular_pesos_clase(y_train: np.ndarray, num_clases: int) -> Dict[int, float]:
    presentes = np.unique(y_train)
    pesos = compute_class_weight(class_weight="balanced", classes=presentes, y=y_train)
    return {int(c): float(w) for c, w in zip(presentes, pesos)}


class _CallbackProgreso(keras.callbacks.Callback):
    def __init__(
        self,
        total_epocas: int,
        offset_epocas: int,
        etiqueta_fase: str,
        callback: Optional[Callable[[float, str], None]],
    ) -> None:
        super().__init__()
        self.total_epocas = max(1, total_epocas)
        self.offset_epocas = offset_epocas
        self.etiqueta_fase = etiqueta_fase
        self.callback = callback

    def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
        if not self.callback:
            return
        logs = logs or {}
        actual = self.offset_epocas + epoch + 1
        frac = min(0.95, actual / self.total_epocas)
        val_acc = float(logs.get("val_accuracy", 0.0)) * 100.0
        acc = float(logs.get("accuracy", 0.0)) * 100.0
        self.callback(
            frac,
            f"{self.etiqueta_fase} · Época {actual}/{self.total_epocas} "
            f"(entreno {acc:.1f}% · val {val_acc:.1f}%)",
        )


def entrenar_y_exportar_modelo(
    tipo_modelo: str = "CNN Propia",
    dataset_dir: Path = DATASET_DIR,
    callback_progreso: Optional[Callable[[float, str], None]] = None,
    epocas_rapidas: bool = False,
) -> Dict[str, object]:
    """Entrena la CNN propia desde cero, la exporta a .keras/.tflite y devuelve métricas."""
    if tipo_modelo not in CONFIG_MODELOS:
        raise ValueError(f"Modelo desconocido: {tipo_modelo}")

    cfg = CONFIG_MODELOS[tipo_modelo]
    img_size: Tuple[int, int] = cfg["img_size"]  # type: ignore[assignment]
    keras_path: Path = cfg["keras_path"]  # type: ignore[assignment]
    tflite_path: Path = cfg["tflite_path"]  # type: ignore[assignment]

    if callback_progreso:
        callback_progreso(0.05, f"Cargando dataset ({img_size[0]}×{img_size[1]})...")

    keras.utils.set_random_seed(42)
    x_all, y_all = cargar_arrays_dataset(dataset_dir, img_size=img_size)
    x_train, x_temp, y_train, y_temp = train_test_split(
        x_all, y_all, test_size=0.25, random_state=42, stratify=y_all
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    ds_train, ds_val = crear_datasets_tf(x_train, y_train, x_val, y_val, batch_size=32)
    pesos_clase = calcular_pesos_clase(y_train, len(CLASES_ORDENADAS))

    inicio = time.perf_counter()
    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    ep_propia = 28 if epocas_rapidas else 70
    modelo = construir_cnn_propia(len(CLASES_ORDENADAS), img_size=img_size)
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    cb_propia = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
        _CallbackProgreso(ep_propia, 0, "CNN Propia", callback_progreso),
    ]
    hist = modelo.fit(
        ds_train,
        validation_data=ds_val,
        epochs=ep_propia,
        class_weight=pesos_clase,
        callbacks=cb_propia,
        verbose=0 if callback_progreso else 1,
    )

    tiempo_entrenamiento = time.perf_counter() - inicio

    if callback_progreso:
        callback_progreso(0.96, "Evaluando y exportando CNN Propia a TFLite...")

    y_test_oh = keras.utils.to_categorical(y_test, num_classes=len(CLASES_ORDENADAS))
    loss_test, acc_test = modelo.evaluate(x_test.astype(np.float32), y_test_oh, verbose=0)

    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_keras = keras_path.with_suffix(".tmp.keras")
    modelo.save(tmp_keras)
    os.replace(tmp_keras, keras_path)
    exportar_a_tflite(modelo, tflite_path, img_size, x_val=x_val, y_val=y_val)

    latencia_ms = medir_latencia_tflite(tflite_path, img_size)
    gestor = GestorDatasetCatastrofes(dataset_dir)
    resumen = {
        "modelo": tipo_modelo,
        "img_size": list(img_size),
        "test_accuracy": round(float(acc_test), 4),
        "test_loss": round(float(loss_test), 4),
        "epocas_entrenadas": int(len(hist.history.get("loss", []))),
        "tiempo_entrenamiento_s": round(tiempo_entrenamiento, 2),
        "latencia_tflite_ms": round(latencia_ms, 2),
        "parametros": int(modelo.count_params()),
        "peso_tflite_mb": round(tflite_path.stat().st_size / (1024 * 1024), 2),
        "total_imagenes": int(len(x_all)),
        "firma_dataset": gestor.firma_dataset(),
        "actualizado_utc": datetime.now(timezone.utc).isoformat(),
    }

    metricas_totales: Dict[str, object] = {
        "clases": list(CLASES_ORDENADAS),
        "modelos": {tipo_modelo: resumen},
    }
    guardar_json_atomico(METRICAS_PATH, metricas_totales)

    if callback_progreso:
        callback_progreso(1.0, f"{tipo_modelo} lista · Test {acc_test * 100:.1f}%")

    return resumen


def medir_latencia_tflite(tflite_path: Path, img_size: Tuple[int, int], repeticiones: int = 25) -> float:
    """Mide la latencia promedio por fotograma en CPU con TensorFlow Lite."""
    interp = tf.lite.Interpreter(model_content=tflite_path.read_bytes(), num_threads=4)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    muestra = np.random.uniform(0, 255, size=(1, img_size[0], img_size[1], 3)).astype(np.float32)

    for _ in range(3):
        interp.set_tensor(in_det["index"], muestra)
        interp.invoke()

    tiempos: List[float] = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], muestra)
        interp.invoke()
        tiempos.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(tiempos))


class GestorDatasetCatastrofes:
    """Administra las 6 carpetas de catástrofes e inserción segura de nuevas muestras."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        for clave in CLASES_ORDENADAS:
            (self.dataset_dir / clave).mkdir(parents=True, exist_ok=True)

    def listar_clases(self) -> List[ClaseInfo]:
        resultado: List[ClaseInfo] = []
        for clave in CLASES_ORDENADAS:
            carpeta = self.dataset_dir / clave
            archivos = sorted(
                p for p in carpeta.iterdir()
                if p.is_file() and p.suffix.lower() in EXTENSIONES_IMAGEN
            ) if carpeta.exists() else []
            meta = CLASES_CATASTROFES[clave]
            resultado.append(
                ClaseInfo(
                    clave=clave,
                    nombre=str(meta["nombre"]),
                    conteo=len(archivos),
                    primera_foto=archivos[0] if archivos else None,
                    color_hex=meta["color_hex"],  # type: ignore[arg-type]
                )
            )
        return resultado

    def total_imagenes(self) -> int:
        return sum(c.conteo for c in self.listar_clases())

    def firma_dataset(self) -> str:
        hasher = hashlib.sha256()
        for clave in CLASES_ORDENADAS:
            carpeta = self.dataset_dir / clave
            archivos = sorted(
                p for p in carpeta.iterdir()
                if p.is_file() and p.suffix.lower() in EXTENSIONES_IMAGEN
            ) if carpeta.exists() else []
            hasher.update(f"{clave}:{len(archivos)}".encode("utf-8"))
            if archivos:
                st_ultimo = archivos[-1].stat()
                hasher.update(f"{archivos[-1].name}:{st_ultimo.st_mtime_ns}".encode("utf-8"))
        return hasher.hexdigest()[:16]

    def _siguiente_ruta(self, clave_clase: str, prefijo: str = "extra") -> Path:
        carpeta = self.dataset_dir / clave_clase
        carpeta.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        idx = 1
        while True:
            candidato = carpeta / f"{clave_clase}_{prefijo}_{ts}_{idx:03d}.jpg"
            if not candidato.exists():
                return candidato
            idx += 1

    def agregar_imagenes_desde_rutas(
        self, clave_clase: str, rutas: Sequence[Path]
    ) -> Tuple[int, int]:
        if clave_clase not in CLASES_CATASTROFES:
            raise ValueError(f"Clase inválida: {clave_clase}")
        agregadas = 0
        omitidas = 0
        for ruta in rutas:
            bgr = leer_bgr_utf8(Path(ruta))
            if bgr is None or bgr.ndim != 3 or min(bgr.shape[:2]) < 64:
                omitidas += 1
                continue
            normalizada = redimensionar_max_lado(bgr, 320)
            destino = self._siguiente_ruta(clave_clase, prefijo="import")
            if guardar_jpg_utf8(destino, normalizada):
                agregadas += 1
            else:
                omitidas += 1
        return agregadas, omitidas

    def guardar_fotograma_en_clase(self, clave_clase: str, frame_bgr: np.ndarray) -> Path:
        if clave_clase not in CLASES_CATASTROFES:
            raise ValueError(f"Clase inválida: {clave_clase}")
        normalizada = redimensionar_max_lado(frame_bgr, 320)
        destino = self._siguiente_ruta(clave_clase, prefijo="captura")
        if not guardar_jpg_utf8(destino, normalizada):
            raise OSError("No se pudo codificar el fotograma en JPEG.")
        return destino


class SuavizadorTemporalEMA:
    """Estabiliza predicciones fotograma a fotograma mediante EMA e histéresis suave."""

    def __init__(self, alpha: float = 0.35, umbral: float = 0.55) -> None:
        self.alpha = float(np.clip(alpha, 0.10, 0.95))
        self.umbral = float(np.clip(umbral, 0.25, 0.95))
        self._ema: Optional[np.ndarray] = None
        self._ultima_clave: Optional[str] = None
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._ema = None
            self._ultima_clave = None

    def configurar(self, alpha: Optional[float] = None, umbral: Optional[float] = None) -> None:
        with self._lock:
            if alpha is not None:
                self.alpha = float(np.clip(alpha, 0.10, 0.95))
            if umbral is not None:
                self.umbral = float(np.clip(umbral, 0.25, 0.95))

    def actualizar(
        self, probs_crudas: np.ndarray, latencia_ms: float, modelo: str
    ) -> ResultadoCatastrofe:
        with self._lock:
            if self._ema is None or self._ema.shape != probs_crudas.shape:
                self._ema = probs_crudas.astype(np.float32).copy()
            else:
                self._ema = (
                    self.alpha * probs_crudas + (1.0 - self.alpha) * self._ema
                ).astype(np.float32)

            probs = self._ema.copy()
            idx_max = int(np.argmax(probs))
            clave_max = CLASES_ORDENADAS[idx_max]
            conf_max = float(probs[idx_max])

            # Histéresis ligera para evitar parpadeos en el borde entre dos clases
            if self._ultima_clave in CLASES_ORDENADAS and self._ultima_clave != clave_max:
                idx_prev = CLASES_ORDENADAS.index(self._ultima_clave)
                conf_prev = float(probs[idx_prev])
                if conf_prev >= self.umbral and (conf_max - conf_prev) < 0.04:
                    idx_max = idx_prev
                    clave_max = self._ultima_clave
                    conf_max = conf_prev

            self._ultima_clave = clave_max
            umbral_activo = self.umbral

        meta = CLASES_CATASTROFES[clave_max]
        reconocido = conf_max >= umbral_activo
        es_catastrofe = bool(meta["es_catastrofe"]) and reconocido
        dist = {clave: float(probs[i]) for i, clave in enumerate(CLASES_ORDENADAS)}

        return ResultadoCatastrofe(
            clave=clave_max,
            nombre=str(meta["nombre"]),
            severidad=str(meta["severidad"]) if reconocido else "Confianza Baja",
            confianza=conf_max,
            confianza_pct=int(round(conf_max * 100.0)),
            es_catastrofe=es_catastrofe,
            reconocido=reconocido,
            color_rgb=meta["color_rgb"],  # type: ignore[arg-type]
            color_hex=meta["color_hex"],  # type: ignore[arg-type]
            probabilidades=dist,
            latencia_ms=latencia_ms,
            modelo=modelo,
        )


class MotorCatastrofes:
    """Motor de inferencia optimizado (TFLite en 4 hilos con respaldo Keras)."""

    def __init__(self, base_dir: Path = BASE_DIR, modelo_inicial: str = "CNN Propia") -> None:
        self.base_dir = base_dir
        self.gestor = GestorDatasetCatastrofes(base_dir / "dataset")
        self.suavizador = SuavizadorTemporalEMA()
        self._lock = threading.RLock()

        self.tipo_modelo = modelo_inicial if modelo_inicial in CONFIG_MODELOS else "CNN Propia"
        self._interpreter: Optional[tf.lite.Interpreter] = None
        self._in_index: int = 0
        self._out_index: int = 0
        self._modelo_keras: Optional[keras.Model] = None
        self._img_size: Tuple[int, int] = CONFIG_MODELOS[self.tipo_modelo]["img_size"]  # type: ignore[assignment]
        self.modelo_listo = False
        self.mensaje_estado = "Cargando modelo..."

        self.cargar_modelo(self.tipo_modelo)

    def _cargar_backend(self, tipo_modelo: str) -> Tuple[Optional[tf.lite.Interpreter], int, int, Optional[keras.Model]]:
        cfg = CONFIG_MODELOS[tipo_modelo]
        tflite_path: Path = cfg["tflite_path"]  # type: ignore[assignment]
        keras_path: Path = cfg["keras_path"]  # type: ignore[assignment]

        if tflite_path.exists():
            interp = tf.lite.Interpreter(model_content=tflite_path.read_bytes(), num_threads=4)
            interp.allocate_tensors()
            in_idx = int(interp.get_input_details()[0]["index"])
            out_idx = int(interp.get_output_details()[0]["index"])
            return interp, in_idx, out_idx, None

        if keras_path.exists():
            modelo_k = keras.models.load_model(keras_path, compile=False)
            return None, 0, 0, modelo_k

        return None, 0, 0, None

    def cargar_modelo(self, tipo_modelo: str) -> bool:
        if tipo_modelo not in CONFIG_MODELOS:
            return False
        interp, in_idx, out_idx, modelo_k = self._cargar_backend(tipo_modelo)
        img_size: Tuple[int, int] = CONFIG_MODELOS[tipo_modelo]["img_size"]  # type: ignore[assignment]

        with self._lock:
            self.tipo_modelo = tipo_modelo
            self._img_size = img_size
            self._interpreter = interp
            self._in_index = in_idx
            self._out_index = out_idx
            self._modelo_keras = modelo_k
            self.modelo_listo = (interp is not None) or (modelo_k is not None)
            if interp is not None:
                self.mensaje_estado = f"{tipo_modelo} (TFLite listo)"
            elif modelo_k is not None:
                self.mensaje_estado = f"{tipo_modelo} (Keras listo)"
            else:
                self.mensaje_estado = f"{tipo_modelo} no entrenado aún"

        self.suavizador.reset()
        return self.modelo_listo

    def leer_metricas(self) -> Dict[str, Dict[str, object]]:
        if not METRICAS_PATH.exists():
            return {}
        try:
            data = json.loads(METRICAS_PATH.read_text(encoding="utf-8"))
            modelos = data.get("modelos")
            return modelos if isinstance(modelos, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def predecir_frame_bgr(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Clasifica el fotograma completo sin recortes devolviendo probabilidades y ms."""
        with self._lock:
            interp = self._interpreter
            in_idx = self._in_index
            out_idx = self._out_index
            modelo_k = self._modelo_keras
            img_size = self._img_size

        if interp is None and modelo_k is None:
            return np.full(len(CLASES_ORDENADAS), 1.0 / len(CLASES_ORDENADAS), dtype=np.float32), 0.0

        t0 = time.perf_counter()
        redim = cv.resize(frame_bgr, (img_size[1], img_size[0]), interpolation=cv.INTER_AREA)
        rgb = cv.cvtColor(redim, cv.COLOR_BGR2RGB)
        tensor = np.expand_dims(rgb.astype(np.float32), axis=0)

        with self._lock:
            if interp is not None:
                interp.set_tensor(in_idx, tensor)
                interp.invoke()
                probs = interp.get_tensor(out_idx)[0].astype(np.float32).copy()
            elif modelo_k is not None:
                probs = modelo_k(tensor, training=False).numpy()[0].astype(np.float32)
            else:
                probs = np.full(len(CLASES_ORDENADAS), 1.0 / len(CLASES_ORDENADAS), dtype=np.float32)

        latencia_ms = (time.perf_counter() - t0) * 1000.0
        return probs, latencia_ms

    def analizar_frame_sincrono(self, frame_bgr: np.ndarray) -> ResultadoCatastrofe:
        probs, lat_ms = self.predecir_frame_bgr(frame_bgr)
        return self.suavizador.actualizar(probs, lat_ms, self.tipo_modelo)

    def reentrenar_modelo(
        self,
        tipo_modelo: Optional[str] = None,
        callback_progreso: Optional[Callable[[float, str], None]] = None,
        epocas_rapidas: bool = True,
    ) -> Dict[str, object]:
        objetivo = tipo_modelo or self.tipo_modelo
        resumen = entrenar_y_exportar_modelo(
            tipo_modelo=objetivo,
            dataset_dir=self.gestor.dataset_dir,
            callback_progreso=callback_progreso,
            epocas_rapidas=epocas_rapidas,
        )
        self.cargar_modelo(objetivo)
        return resumen


class WorkerInferenciaAsync:
    """Ejecuta la CNN en un hilo secundario con ranura única para no frenar el video."""

    def __init__(self, motor: MotorCatastrofes) -> None:
        self.motor = motor
        self._lock = threading.Lock()
        self._evento = threading.Event()
        self._detener = False
        self._frame_pendiente: Optional[np.ndarray] = None
        self._ultimo_resultado: Optional[ResultadoCatastrofe] = None
        self._generacion = 0
        self._hilo = threading.Thread(target=self._loop, name="CNNInferenciaWorker", daemon=True)
        self._hilo.start()

    def enviar_frame(self, frame_bgr: np.ndarray) -> None:
        if self._detener or not self.motor.modelo_listo:
            return
        with self._lock:
            self._frame_pendiente = frame_bgr
        self._evento.set()

    def obtener_ultimo_resultado(self) -> Optional[ResultadoCatastrofe]:
        with self._lock:
            return self._ultimo_resultado

    def reiniciar_estado(self) -> None:
        with self._lock:
            self._generacion += 1
            self._frame_pendiente = None
            self._ultimo_resultado = None
        self.motor.suavizador.reset()

    def detener(self) -> None:
        self._detener = True
        self._evento.set()
        if self._hilo.is_alive():
            self._hilo.join(timeout=1.5)

    def _loop(self) -> None:
        while not self._detener:
            self._evento.wait(timeout=0.25)
            self._evento.clear()
            if self._detener:
                break

            with self._lock:
                frame = self._frame_pendiente
                self._frame_pendiente = None
                gen_inicio = self._generacion

            if frame is None:
                continue

            try:
                probs, lat_ms = self.motor.predecir_frame_bgr(frame)
                with self._lock:
                    if gen_inicio != self._generacion:
                        continue
                resultado = self.motor.suavizador.actualizar(probs, lat_ms, self.motor.tipo_modelo)
                with self._lock:
                    if gen_inicio == self._generacion:
                        self._ultimo_resultado = resultado
            except Exception:
                continue
