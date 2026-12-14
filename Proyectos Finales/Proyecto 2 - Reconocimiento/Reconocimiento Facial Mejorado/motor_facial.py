from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
TAMANO_ROSTRO_CNN = (64, 64)
TAMANO_ROSTRO_CLASICO = (100, 100)
UMBRAL_NITIDEZ = 35.0
PREPROC_VERSION = "cnn_propia_v3"
EXTENSIONES_IMAGEN = (".jpg", ".jpeg", ".png")

# Nombres reservados en Windows que no pueden usarse como carpeta
NOMBRES_RESERVADOS = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}

CONFIG_MODELOS: Dict[str, Dict[str, object]] = {
    "CNN": {
        "archivo": "modelo_cnn_propia.keras",
        "meta": "modelo_cnn_meta.json",
        "es_probabilidad": True,
        "umbral_default": 0.75,
        "umbral_min": 0.50,
        "umbral_max": 0.95,
        "descripcion": "CNN propia desde cero (Keras)",
    },
    "LBPH": {
        "archivo": "modeloLBPH.xml",
        "es_probabilidad": False,
        "umbral_default": 72.0,
        "umbral_min": 35.0,
        "umbral_max": 120.0,
        "descripcion": "Histogramas binarios locales",
    },
    "Eigenfaces": {
        "archivo": "modeloEigenface.xml",
        "es_probabilidad": False,
        "umbral_default": 4200.0,
        "umbral_min": 1500.0,
        "umbral_max": 7500.0,
        "descripcion": "PCA (80 componentes)",
    },
    "Fisherfaces": {
        "archivo": "modeloFisherface.xml",
        "es_probabilidad": False,
        "umbral_default": 900.0,
        "umbral_min": 200.0,
        "umbral_max": 2500.0,
        "descripcion": "LDA (requiere ≥2 personas)",
    },
}

_CLAHE = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_MASCARAS_CACHE: Dict[Tuple[int, int], np.ndarray] = {}
_TF_LOCK = threading.Lock()
_TF_CACHE: Optional[Tuple[object, object]] = None


def _importar_tf():
    """Importa TensorFlow/Keras de forma diferida para que la ventana arranque rápido."""
    global _TF_CACHE
    if _TF_CACHE is not None:
        return _TF_CACHE
    with _TF_LOCK:
        if _TF_CACHE is None:
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            import tensorflow as tf  # type: ignore
            from tensorflow import keras  # type: ignore
            _TF_CACHE = (tf, keras)
    return _TF_CACHE


def _obtener_mascara_eliptica(tamano: Tuple[int, int]) -> np.ndarray:
    """Genera máscara ovalada suave para atenuar fondo y centrar el foco en los rasgos."""
    if tamano in _MASCARAS_CACHE:
        return _MASCARAS_CACHE[tamano]
    w, h = tamano
    mascara = np.zeros((h, w), dtype=np.float32)
    cv.ellipse(mascara, (w // 2, h // 2), (int(w * 0.40), int(h * 0.46)), 0, 0, 360, 1.0, -1)
    k = 11 if w <= 64 else 15
    sigma = 3.5 if w <= 64 else 5.0
    mascara = cv.GaussianBlur(mascara, (k, k), sigmaX=sigma, sigmaY=sigma)
    _MASCARAS_CACHE[tamano] = mascara
    return mascara


def leer_gris_utf8(ruta: Path) -> Optional[np.ndarray]:
    """Lee una imagen en escala de grises soportando tildes o ñ en Windows."""
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
        if datos.size == 0:
            return None
        return cv.imdecode(datos, cv.IMREAD_GRAYSCALE)
    except OSError:
        return None


def guardar_jpg_utf8(ruta: Path, imagen: np.ndarray) -> bool:
    """Codifica y guarda una imagen JPG evitando fallos de OpenCV con rutas UTF-8."""
    try:
        ok, buffer = cv.imencode(".jpg", imagen)
        if not ok:
            return False
        buffer.tofile(str(ruta))
        return True
    except OSError:
        return False


def calcular_nitidez(roi_gris: np.ndarray) -> float:
    """Estima qué tan nítido está el recorte facial usando la varianza del Laplaciano."""
    if roi_gris is None or roi_gris.size == 0:
        return 0.0
    return float(cv.Laplacian(roi_gris, cv.CV_64F).var())


def preprocesar_rostro(
    roi_gris: np.ndarray, tamano: Tuple[int, int] = TAMANO_ROSTRO_CLASICO
) -> np.ndarray:
    """Normaliza iluminación (Retinex + CLAHE) y aplica máscara elíptica."""
    if roi_gris.shape[:2] != (tamano[1], tamano[0]):
        roi_gris = cv.resize(roi_gris, tamano, interpolation=cv.INTER_CUBIC)

    # División Gaussiana (Retinex simple) para atenuar sombras e iluminación desigual
    sigma = 10.0 if tamano[0] <= 64 else 15.0
    img_f = roi_gris.astype(np.float32) + 1.0
    iluminacion = cv.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma) + 1.0
    retinex = np.log(img_f) - np.log(iluminacion)
    norm = cv.normalize(retinex, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    ecualizada = _CLAHE.apply(norm)
    mascara = _obtener_mascara_eliptica(tamano)
    return (ecualizada.astype(np.float32) * mascara).clip(0, 255).astype(np.uint8)


def normalizar_l2(vec: np.ndarray) -> np.ndarray:
    norma = float(np.linalg.norm(vec))
    if norma <= 1e-8:
        return vec.astype(np.float32)
    return (vec / norma).astype(np.float32)


def calcular_confianza_pct(
    puntaje: float, umbral: float, reconocido: bool, es_probabilidad: bool
) -> int:
    """Convierte probabilidad Softmax o distancia clásica en porcentaje orientativo (0-99%)."""
    if es_probabilidad:
        if reconocido:
            rango = max(1.0 - umbral, 0.05)
            pct = 60.0 + ((puntaje - umbral) / rango) * 39.0
            return int(round(max(60.0, min(99.0, pct))))
        if umbral <= 0:
            return 0
        pct = (max(0.0, min(puntaje, umbral * 0.92)) / umbral) * 49.0
        return int(round(max(0.0, min(49.0, pct))))

    if umbral <= 0:
        return 0
    if reconocido:
        pct = 99.0 - (puntaje / umbral) * 44.0
        return int(round(max(55.0, min(99.0, pct))))
    rango_extra = max(umbral * 0.8, 1.0)
    pct = 49.0 - ((puntaje - umbral) / rango_extra) * 49.0
    return int(round(max(0.0, min(49.0, pct))))


@dataclass
class PersonaInfo:
    nombre: str
    total_fotos: int
    activo: bool
    ruta_miniatura: Optional[Path]


@dataclass
class ResultadoRostro:
    x: int
    y: int
    w: int
    h: int
    nombre: str
    reconocido: bool
    puntaje: float
    confianza_pct: int


@dataclass
class ResumenEntrenamiento:
    exito: bool
    mensaje: str
    personas_activas: int
    total_imagenes: int
    modelos_entrenados: List[str]
    tiempo_seg: float


class GestorDataset:
    """Administra las carpetas en dataset/ y el estado activo/desactivado en usuarios_config.json."""

    def __init__(self, base_dir: Path = BASE_DIR) -> None:
        self.base_dir = Path(base_dir)
        self.dataset_dir = self.base_dir / "dataset"
        self.config_path = self.base_dir / "usuarios_config.json"
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _leer_config(self) -> Dict[str, object]:
        base = {"desactivados": [], "preproc_version": "", "firmas_modelos": {}}
        if not self.config_path.exists():
            return base
        try:
            with self.config_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return base
            desact = data.get("desactivados", [])
            firmas = data.get("firmas_modelos", {})
            return {
                "desactivados": [str(x) for x in desact] if isinstance(desact, list) else [],
                "preproc_version": str(data.get("preproc_version", "")),
                "firmas_modelos": {str(k): str(v) for k, v in firmas.items()}
                if isinstance(firmas, dict)
                else {},
            }
        except (OSError, json.JSONDecodeError):
            return base

    def _guardar_config(self, config: Dict[str, object]) -> None:
        with self.config_path.open("w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=4)

    def obtener_preproc_version(self) -> str:
        with self._lock:
            return str(self._leer_config().get("preproc_version", ""))

    def obtener_firma_modelo(self, modelo: str) -> str:
        with self._lock:
            firmas = self._leer_config().get("firmas_modelos", {})
            return str(firmas.get(modelo, "")) if isinstance(firmas, dict) else ""

    def guardar_firma_modelo(self, modelo: str, firma: str) -> None:
        with self._lock:
            cfg = self._leer_config()
            firmas = dict(cfg.get("firmas_modelos", {}))  # type: ignore[arg-type]
            firmas[modelo] = firma
            cfg["firmas_modelos"] = firmas
            cfg["preproc_version"] = PREPROC_VERSION
            self._guardar_config(cfg)

    def validar_nombre(self, nombre: str) -> Tuple[bool, str]:
        """Valida que el nombre sirva como subcarpeta segura en Windows."""
        limpio = " ".join(nombre.strip().split())
        if not limpio:
            return False, "Escribe un nombre antes de iniciar la captura."
        if len(limpio) > 40:
            return False, "El nombre no debe exceder 40 caracteres."
        if re.search(r'[\\/:*?"<>|]', limpio):
            return False, 'El nombre no puede contener \\ / : * ? " < > |'
        if limpio.endswith(".") or limpio in {".", ".."}:
            return False, "El nombre no puede terminar en punto."
        if limpio.upper() in NOMBRES_RESERVADOS:
            return False, f'"{limpio}" es un nombre reservado del sistema.'
        return True, limpio

    def existe_persona(self, nombre: str) -> Optional[str]:
        """Busca si la persona ya tiene carpeta (sin distinguir mayúsculas en Windows)."""
        objetivo = nombre.strip().casefold()
        with self._lock:
            if not self.dataset_dir.exists():
                return None
            with os.scandir(self.dataset_dir) as it:
                for entrada in it:
                    if entrada.is_dir() and entrada.name.casefold() == objetivo:
                        return entrada.name
        return None

    def _imagenes_en_carpeta(self, carpeta: Path) -> List[Path]:
        if not carpeta.exists():
            return []
        nombres: List[str] = []
        with os.scandir(carpeta) as it:
            for entry in it:
                if entry.is_file() and os.path.splitext(entry.name)[1].lower() in EXTENSIONES_IMAGEN:
                    nombres.append(entry.name)
        nombres.sort(key=str.lower)
        return [carpeta / n for n in nombres]

    def listar_personas(self) -> List[PersonaInfo]:
        """Devuelve todas las personas registradas en dataset/ con conteo y estado."""
        with self._lock:
            cfg = self._leer_config()
            desactivados = {n.casefold() for n in cfg["desactivados"]}  # type: ignore[union-attr]
            personas: List[PersonaInfo] = []

            if not self.dataset_dir.exists():
                return personas

            carpetas = []
            with os.scandir(self.dataset_dir) as it:
                for entry in it:
                    if entry.is_dir():
                        carpetas.append(Path(entry.path))
            carpetas.sort(key=lambda p: p.name.casefold())

            for carpeta in carpetas:
                imgs = self._imagenes_en_carpeta(carpeta)
                miniatura = imgs[0] if imgs else None
                activo = carpeta.name.casefold() not in desactivados
                personas.append(
                    PersonaInfo(
                        nombre=carpeta.name,
                        total_fotos=len(imgs),
                        activo=activo,
                        ruta_miniatura=miniatura,
                    )
                )
            return personas

    def firma_dataset_activo(self) -> str:
        """Firma compacta del conjunto de personas activas y su cantidad de fotos."""
        personas = self.listar_personas()
        partes = [
            f"{p.nombre}={p.total_fotos}"
            for p in personas
            if p.activo and p.total_fotos > 0
        ]
        crudo = "|".join(partes)
        return hashlib.sha1(crudo.encode("utf-8")).hexdigest()[:12]

    def _siguiente_indice(self, carpeta: Path) -> int:
        imgs = self._imagenes_en_carpeta(carpeta)
        max_idx = 0
        for img in imgs:
            stem = img.stem
            if stem.isdigit():
                max_idx = max(max_idx, int(stem))
        return max(max_idx, len(imgs)) + 1

    def guardar_rostro(self, nombre: str, roi_gris: np.ndarray) -> Path:
        """Guarda un recorte facial de 100x100 en escala de grises dentro de dataset/<Nombre>/."""
        with self._lock:
            existente = self.existe_persona(nombre)
            nombre_carpeta = existente if existente else nombre
            carpeta = self.dataset_dir / nombre_carpeta
            carpeta.mkdir(parents=True, exist_ok=True)

            if roi_gris.ndim == 3:
                roi_gris = cv.cvtColor(roi_gris, cv.COLOR_BGR2GRAY)

            if roi_gris.shape[:2] != TAMANO_ROSTRO_CLASICO:
                img_guardar = cv.resize(roi_gris, TAMANO_ROSTRO_CLASICO, interpolation=cv.INTER_CUBIC)
            else:
                img_guardar = roi_gris

            idx = self._siguiente_indice(carpeta)
            ruta = carpeta / f"{idx:03d}.jpg"
            while ruta.exists():
                idx += 1
                ruta = carpeta / f"{idx:03d}.jpg"

            if not guardar_jpg_utf8(ruta, img_guardar):
                raise IOError(f"No se pudo escribir la imagen en {ruta}")

            self.establecer_activo(nombre_carpeta, True)
            return ruta

    def establecer_activo(self, nombre: str, activo: bool) -> None:
        """Activa o desactiva a una persona para el entrenamiento sin borrar sus imágenes."""
        with self._lock:
            cfg = self._leer_config()
            lista = [x for x in cfg["desactivados"] if x.casefold() != nombre.casefold()]  # type: ignore[union-attr]
            if not activo:
                lista.append(nombre)
            cfg["desactivados"] = sorted(lista, key=str.casefold)
            self._guardar_config(cfg)

    def eliminar_persona(self, nombre: str) -> bool:
        """Elimina definitivamente la carpeta dataset/<Nombre>/ y limpia su configuración."""
        with self._lock:
            real = self.existe_persona(nombre) or nombre
            carpeta = self.dataset_dir / real
            eliminado = False
            if carpeta.exists() and carpeta.is_dir():
                shutil.rmtree(carpeta)
                eliminado = True

            cfg = self._leer_config()
            desact = cfg["desactivados"]  # type: ignore[assignment]
            nueva_lista = [x for x in desact if x.casefold() != real.casefold()]
            if len(nueva_lista) != len(desact):
                cfg["desactivados"] = nueva_lista
                self._guardar_config(cfg)
            return eliminado


class RastreadorTemporal:
    """Suaviza etiquetas entre frames consecutivos para evitar parpadeos por ruido."""

    def __init__(self, ventana: int = 5, ttl_seg: float = 0.8) -> None:
        self.ventana = ventana
        self.ttl_seg = ttl_seg
        self._siguiente_id = 1
        self._pistas: Dict[int, Dict[str, object]] = {}

    def reiniciar(self) -> None:
        self._pistas.clear()

    def suavizar(self, detecciones: List[ResultadoRostro]) -> List[ResultadoRostro]:
        ahora = time.monotonic()
        expirados = [
            pid for pid, info in self._pistas.items()
            if ahora - float(info["ultimo_visto"]) > self.ttl_seg
        ]
        for pid in expirados:
            del self._pistas[pid]

        usados = set()
        salida: List[ResultadoRostro] = []

        for det in detecciones:
            cx = det.x + det.w * 0.5
            cy = det.y + det.h * 0.5
            max_dist = max(det.w, det.h) * 0.65

            mejor_id = None
            mejor_dist = float("inf")
            for pid, info in self._pistas.items():
                if pid in usados:
                    continue
                px, py = info["centro"]  # type: ignore[misc]
                d = float(np.hypot(cx - px, cy - py))
                if d < max_dist and d < mejor_dist:
                    mejor_dist = d
                    mejor_id = pid

            if mejor_id is None:
                mejor_id = self._siguiente_id
                self._siguiente_id += 1
                self._pistas[mejor_id] = {
                    "centro": (cx, cy),
                    "ultimo_visto": ahora,
                    "historial": deque(maxlen=self.ventana),
                }

            usados.add(mejor_id)
            pista = self._pistas[mejor_id]
            pista["centro"] = (cx, cy)
            pista["ultimo_visto"] = ahora
            hist: deque = pista["historial"]  # type: ignore[assignment]
            hist.append((det.nombre, det.reconocido, det.puntaje, det.confianza_pct))

            conteo = Counter((item[0], item[1]) for item in hist)
            (nombre_est, rec_est), _ = conteo.most_common(1)[0]
            coincidencias = [item for item in hist if item[0] == nombre_est and item[1] == rec_est]
            puntaje_prom = float(np.mean([item[2] for item in coincidencias]))
            conf_prom = int(round(np.mean([item[3] for item in coincidencias])))

            salida.append(
                ResultadoRostro(
                    x=det.x,
                    y=det.y,
                    w=det.w,
                    h=det.h,
                    nombre=nombre_est,
                    reconocido=rec_est,
                    puntaje=puntaje_prom,
                    confianza_pct=conf_prom,
                )
            )

        return salida


class MotorReconocimiento:
    """Coordina Haar Cascades, CNN propia desde cero (Keras) y modelos clásicos bajo demanda."""

    def __init__(self, base_dir: Path = BASE_DIR, cargar_en_inicio: bool = True) -> None:
        self.base_dir = Path(base_dir)
        self.gestor = GestorDataset(self.base_dir)
        self.labels_path = self.base_dir / "labels.json"
        self.cnn_meta_path = self.base_dir / str(CONFIG_MODELOS["CNN"]["meta"])
        self._lock = threading.RLock()

        self.tipo_modelo = "CNN"
        self.umbrales: Dict[str, float] = {
            k: float(v["umbral_default"]) for k, v in CONFIG_MODELOS.items()
        }

        # Estado de los modelos en memoria
        self.labels: Dict[int, str] = {}
        self.reconocedor_clasico = None
        self.cnn_dual = None
        self.cnn_labels: Dict[int, str] = {}
        self.cnn_centroides: Dict[str, np.ndarray] = {}
        self.cnn_umbrales_emb: Dict[str, float] = {}
        self.cnn_media_global: Optional[np.ndarray] = None
        self.metricas_cnn: Dict[str, object] = {}

        self.rastreador = RastreadorTemporal()
        self._ultimos_resultados: List[ResultadoRostro] = []
        self.face_cascade = self._cargar_haar()

        if cargar_en_inicio:
            self.cargar_modelo_activo()

    def _cargar_haar(self) -> cv.CascadeClassifier:
        candidatos = [
            self.base_dir / "data" / "haarcascade_frontalface_alt.xml",
            self.base_dir / "data" / "haarcascade_frontalface_default.xml",
        ]
        for ruta in candidatos:
            if ruta.exists():
                clf = cv.CascadeClassifier(str(ruta))
                if not clf.empty():
                    return clf
        raise FileNotFoundError(
            "No se encontró un clasificador Haar válido dentro de la carpeta 'data/'."
        )

    def _crear_reconocedor_clasico(self, tipo: str):
        if tipo == "LBPH":
            return cv.face.LBPHFaceRecognizer_create()
        if tipo == "Eigenfaces":
            return cv.face.EigenFaceRecognizer_create(num_components=80)
        if tipo == "Fisherfaces":
            return cv.face.FisherFaceRecognizer_create()
        raise ValueError(f"Modelo clásico no soportado: {tipo}")

    def _guardar_archivo_seguro(self, escritor: Callable[[str], None], ruta_destino: Path, suffix: str) -> None:
        """Escribe primero en archivo temporal local para evitar bloqueos al copiar a Google Drive."""
        fd, ruta_tmp = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        try:
            escritor(ruta_tmp)
            shutil.copyfile(ruta_tmp, str(ruta_destino))
        finally:
            if os.path.exists(ruta_tmp):
                os.remove(ruta_tmp)

    def obtener_umbral(self, tipo: Optional[str] = None) -> float:
        clave = tipo or self.tipo_modelo
        return self.umbrales[clave]

    def establecer_umbral(self, valor: float, tipo: Optional[str] = None) -> None:
        clave = tipo or self.tipo_modelo
        with self._lock:
            self.umbrales[clave] = float(valor)
            self.rastreador.reiniciar()

    def necesita_entrenar(self, tipo: Optional[str] = None) -> bool:
        """Comprueba si el modelo seleccionado falta o no refleja las personas activas actuales."""
        clave = tipo or self.tipo_modelo
        activas = [p for p in self.gestor.listar_personas() if p.activo and p.total_fotos > 0]
        if not activas:
            return False
        if clave in ("CNN", "Fisherfaces") and len(activas) < 2:
            return False

        ruta_archivo = self.base_dir / str(CONFIG_MODELOS[clave]["archivo"])
        if not ruta_archivo.exists():
            return True
        if clave == "CNN" and not self.cnn_meta_path.exists():
            return True
        if self.gestor.obtener_preproc_version() != PREPROC_VERSION:
            return True
        return self.gestor.obtener_firma_modelo(clave) != self.gestor.firma_dataset_activo()

    def _construir_cnn_propia(self, n_clases: int):
        """Arquitectura convolucional propia basada en CNNriesgo.ipynb y adaptada a rostros 64x64."""
        _, keras = _importar_tf()
        layers = keras.layers

        entrada = keras.Input(shape=(TAMANO_ROSTRO_CNN[1], TAMANO_ROSTRO_CNN[0], 1), name="entrada_rostro")
        x = layers.Conv2D(24, kernel_size=(3, 3), padding="same")(entrada)
        x = layers.LeakyReLU(negative_slope=0.1)(x)
        x = layers.MaxPooling2D((2, 2), padding="same")(x)

        x = layers.Conv2D(48, kernel_size=(3, 3), padding="same")(x)
        x = layers.LeakyReLU(negative_slope=0.1)(x)
        x = layers.MaxPooling2D((2, 2), padding="same")(x)

        x = layers.Conv2D(64, kernel_size=(3, 3), padding="same")(x)
        x = layers.LeakyReLU(negative_slope=0.1)(x)
        x = layers.MaxPooling2D((2, 2), padding="same")(x)

        x = layers.Flatten()(x)
        x = layers.Dropout(0.35)(x)
        emb = layers.Dense(128, activation="linear", name="embedding_facial")(x)
        x = layers.LeakyReLU(negative_slope=0.1)(emb)
        x = layers.Dropout(0.35)(x)
        salida = layers.Dense(n_clases, activation="softmax", name="salida_softmax")(x)

        modelo = keras.Model(inputs=entrada, outputs=salida, name="cnn_facial_propia")
        modelo.compile(
            loss="categorical_crossentropy",
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            metrics=["accuracy"],
        )
        return modelo

    def _construir_modelo_dual(self, modelo_base):
        tf, keras = _importar_tf()
        if not modelo_base.inputs:
            modelo_base(
                tf.zeros((1, TAMANO_ROSTRO_CNN[1], TAMANO_ROSTRO_CNN[0], 1), dtype=tf.float32),
                training=False,
            )
        return keras.Model(
            inputs=modelo_base.inputs,
            outputs=[
                modelo_base.outputs[0],
                modelo_base.get_layer("embedding_facial").output,
            ],
        )

    def cargar_modelo_activo(self, tipo_forzado: Optional[str] = None) -> bool:
        """Carga modelos desde disco fuera del lock y hace swap atómico de referencias."""
        clave = tipo_forzado or self.tipo_modelo
        activas = [p for p in self.gestor.listar_personas() if p.activo and p.total_fotos > 0]

        if clave == "CNN":
            ruta_keras = self.base_dir / str(CONFIG_MODELOS["CNN"]["archivo"])
            if len(activas) < 2 or not ruta_keras.exists() or not self.cnn_meta_path.exists():
                with self._lock:
                    self.cnn_dual = None
                    self.cnn_labels = {}
                    self.cnn_centroides = {}
                    self.cnn_umbrales_emb = {}
                    self.cnn_media_global = None
                    self.rastreador.reiniciar()
                return False

            try:
                with self.cnn_meta_path.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                cnn_labels = {int(k): str(v) for k, v in meta.get("labels", {}).items()}
                centroides = {
                    str(k): normalizar_l2(np.array(v, dtype=np.float32))
                    for k, v in meta.get("centroides", {}).items()
                }
                umbrales_emb = {str(k): float(v) for k, v in meta.get("umbrales_emb", {}).items()}
                media_raw = meta.get("media_global")
                media_global = np.array(media_raw, dtype=np.float32) if media_raw else None
                metricas = dict(meta.get("metricas", {}))

                _, keras = _importar_tf()
                # Copiamos a local si hace falta para lectura segura de HDF5/Keras en Drive
                modelo_base = keras.models.load_model(str(ruta_keras), compile=False)
                modelo_dual = self._construir_modelo_dual(modelo_base)

                with self._lock:
                    self.cnn_dual = modelo_dual
                    self.cnn_labels = cnn_labels
                    self.cnn_centroides = centroides
                    self.cnn_umbrales_emb = umbrales_emb
                    self.cnn_media_global = media_global
                    self.metricas_cnn = metricas
                    self.rastreador.reiniciar()
                return True
            except Exception:
                with self._lock:
                    self.cnn_dual = None
                    self.cnn_labels = {}
                    self.cnn_media_global = None
                return False

        # Carga de modelo clásico (LBPH / Eigenfaces / Fisherfaces)
        nuevas_labels: Dict[int, str] = {}
        if self.labels_path.exists():
            try:
                with self.labels_path.open("r", encoding="utf-8") as f:
                    crudo = json.load(f)
                nuevas_labels = {int(k): str(v) for k, v in crudo.items()}
            except (OSError, json.JSONDecodeError, ValueError):
                nuevas_labels = {}

        nuevo_rec = None
        ruta_modelo = self.base_dir / str(CONFIG_MODELOS[clave]["archivo"])
        if nuevas_labels and ruta_modelo.exists():
            try:
                rec = self._crear_reconocedor_clasico(clave)
                rec.read(str(ruta_modelo))
                nuevo_rec = rec
            except cv.error:
                nuevo_rec = None

        with self._lock:
            self.labels = nuevas_labels
            self.reconocedor_clasico = nuevo_rec
            self.rastreador.reiniciar()
        return nuevo_rec is not None

    def cambiar_modelo(self, tipo: str) -> Tuple[bool, str, bool]:
        """Cambia el algoritmo activo e indica si requiere entrenamiento en segundo plano."""
        if tipo not in CONFIG_MODELOS:
            return False, f"Modelo desconocido: {tipo}", False

        activas = [p for p in self.gestor.listar_personas() if p.activo and p.total_fotos > 0]
        if tipo in ("CNN", "Fisherfaces") and len(activas) < 2:
            return False, f"{tipo} requiere al menos 2 personas activas.", False

        with self._lock:
            self.tipo_modelo = tipo

        requiere = self.necesita_entrenar(tipo)
        if requiere:
            return True, f"Entrenando {tipo}...", True

        cargado = self.cargar_modelo_activo(tipo)
        if not cargado and activas:
            return True, f"Preparando {tipo}...", True
        return True, f"Modelo activo: {tipo}", False

    def detectar_rostros(self, frame_gris: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detecta rostros con Haar Cascades ordenados de mayor a menor área."""
        caras = self.face_cascade.detectMultiScale(
            frame_gris,
            scaleFactor=1.18,
            minNeighbors=5,
            minSize=(60, 60),
        )
        if len(caras) == 0:
            return []
        lista = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in caras]
        lista.sort(key=lambda r: r[2] * r[3], reverse=True)
        return lista

    def analizar_frame(self, frame_bgr: np.ndarray) -> List[ResultadoRostro]:
        """Detecta y clasifica todos los rostros visibles sin bloquear el hilo de interfaz."""
        frame_gris = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        caras = self.detectar_rostros(frame_gris)
        if not caras:
            self._ultimos_resultados = []
            return []

        if not self._lock.acquire(blocking=False):
            return list(self._ultimos_resultados)

        try:
            tipo = self.tipo_modelo
            umbral = self.umbrales[tipo]
            cnn_dual = self.cnn_dual
            cnn_labels = dict(self.cnn_labels)
            cnn_centroides = dict(self.cnn_centroides)
            cnn_umbrales_emb = dict(self.cnn_umbrales_emb)
            cnn_media_global = self.cnn_media_global
            rec_clasico = self.reconocedor_clasico
            labels_clasico = dict(self.labels)
        finally:
            self._lock.release()

        resultados_crudos: List[ResultadoRostro] = []

        if tipo == "CNN":
            if cnn_dual is None or not cnn_labels:
                for (x, y, w, h) in caras:
                    resultados_crudos.append(ResultadoRostro(x, y, w, h, "Desconocido", False, 0.0, 0))
            else:
                tf, _ = _importar_tf()
                lote = np.stack(
                    [
                        preprocesar_rostro(frame_gris[y:y + h, x:x + w], TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0
                        for (x, y, w, h) in caras
                    ],
                    axis=0,
                )[..., np.newaxis]

                probs_t, embs_t = cnn_dual(tf.constant(lote), training=False)
                probs_np = probs_t.numpy()
                embs_np = embs_t.numpy()

                for idx, (x, y, w, h) in enumerate(caras):
                    probs = probs_np[idx]
                    clase_id = int(np.argmax(probs))
                    prob_max = float(probs[clase_id])
                    nombre_cand = cnn_labels.get(clase_id, "Desconocido")

                    vec_emb = embs_np[idx] - cnn_media_global if cnn_media_global is not None else embs_np[idx]
                    emb = normalizar_l2(vec_emb)
                    centroide = cnn_centroides.get(nombre_cand)
                    umbral_emb = cnn_umbrales_emb.get(nombre_cand, 0.45)
                    sim_emb = float(np.dot(emb, centroide)) if centroide is not None else 0.0

                    # Rechazo dual: exige probabilidad Softmax alta Y similitud en la capa Dense(128)
                    reconocido = (
                        nombre_cand != "Desconocido"
                        and prob_max >= umbral
                        and sim_emb >= umbral_emb
                    )
                    nombre_final = nombre_cand if reconocido else "Desconocido"
                    puntaje_mostrar = prob_max if sim_emb >= umbral_emb else min(prob_max, umbral * 0.6)
                    conf = calcular_confianza_pct(puntaje_mostrar, umbral, reconocido, es_probabilidad=True)
                    resultados_crudos.append(
                        ResultadoRostro(x, y, w, h, nombre_final, reconocido, prob_max, conf)
                    )
        else:
            for (x, y, w, h) in caras:
                if rec_clasico is None or not labels_clasico:
                    resultados_crudos.append(ResultadoRostro(x, y, w, h, "Desconocido", False, 9999.0, 0))
                    continue

                roi = frame_gris[y:y + h, x:x + w]
                rostro_proc = preprocesar_rostro(roi, TAMANO_ROSTRO_CLASICO)
                try:
                    label_id, distancia = rec_clasico.predict(rostro_proc)
                except cv.error:
                    resultados_crudos.append(ResultadoRostro(x, y, w, h, "Desconocido", False, 9999.0, 0))
                    continue

                reconocido = distancia < umbral and label_id in labels_clasico
                nombre_final = labels_clasico[label_id] if reconocido else "Desconocido"
                conf = calcular_confianza_pct(float(distancia), umbral, reconocido, es_probabilidad=False)
                resultados_crudos.append(
                    ResultadoRostro(x, y, w, h, nombre_final, reconocido, float(distancia), conf)
                )

        suavizados = self.rastreador.suavizar(resultados_crudos)
        self._ultimos_resultados = suavizados
        return suavizados

    def _generar_negativos_sinteticos(
        self, bases_por_clase: Dict[int, List[np.ndarray]], n_neg: int, seed: int
    ) -> List[np.ndarray]:
        """Crea ejemplos OOD (ruido y quimeras superiores/oculares) sin alterar la zona de barba."""
        rng = np.random.default_rng(seed)
        w, h = TAMANO_ROSTRO_CNN
        clases_disp = [c for c, lst in bases_por_clase.items() if lst]
        salida: List[np.ndarray] = []

        if len(clases_disp) < 2:
            for _ in range(n_neg):
                ruido = rng.integers(0, 255, size=(h, w), dtype=np.uint8)
                neg_img = preprocesar_rostro(ruido, TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0
                salida.append(neg_img.astype(np.float32))
            return salida

        for _ in range(n_neg):
            r = rng.random()
            if r < 0.12:
                ruido = rng.integers(0, 255, size=(h, w), dtype=np.uint8)
                neg_img = preprocesar_rostro(ruido, TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0
            else:
                c1, c2 = rng.choice(clases_disp, size=2, replace=False)
                im1 = bases_por_clase[int(c1)][int(rng.integers(0, len(bases_por_clase[int(c1)])))]
                im2 = bases_por_clase[int(c2)][int(rng.integers(0, len(bases_por_clase[int(c2)])))]
                if r < 0.45:
                    a = float(rng.uniform(0.35, 0.65))
                    neg_img = a * im1 + (1.0 - a) * im2
                elif r < 0.68:
                    neg_img = im1.copy()
                    corte = int(rng.integers(20, 32))
                    neg_img[:corte, :] = im2[:corte, :]
                elif r < 0.86:
                    neg_img = im1.copy()
                    corte = int(rng.integers(24, 40))
                    neg_img[:, corte:] = im2[:, corte:]
                else:
                    neg_img = im1.copy()
                    neg_img[14:36, 12:52] = im2[14:36, 12:52]
            salida.append(neg_img.astype(np.float32))

        return salida

    def _aumentar_datos_entrenamiento(
        self, imgs_crudas: List[np.ndarray], y_ids: np.ndarray, n_clases: int, seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Genera variaciones (luz, giro, barba/lentes) y clase auxiliar Desconocido para OOD."""
        rng = np.random.default_rng(seed)
        w, h = TAMANO_ROSTRO_CNN
        x_aug: List[np.ndarray] = []
        y_aug: List[int] = []
        bases_por_clase: Dict[int, List[np.ndarray]] = {}

        for img, label in zip(imgs_crudas, y_ids):
            lbl = int(label)
            base_resized = cv.resize(img, TAMANO_ROSTRO_CNN, interpolation=cv.INTER_CUBIC)
            proc_base = preprocesar_rostro(base_resized, TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0
            x_aug.append(proc_base)
            y_aug.append(lbl)
            bases_por_clase.setdefault(lbl, []).append(proc_base)

            for intento in range(2):
                var = base_resized.copy()
                if rng.random() < 0.5:
                    var = cv.flip(var, 1)

                angulo = float(rng.uniform(-10.0, 10.0))
                dx = float(rng.uniform(-3.0, 3.0))
                dy = float(rng.uniform(-3.0, 3.0))
                mat = cv.getRotationMatrix2D((w * 0.5, h * 0.5), angulo, 1.0)
                mat[0, 2] += dx
                mat[1, 2] += dy
                var = cv.warpAffine(var, mat, (w, h), borderMode=cv.BORDER_REFLECT_101)

                # Variación de brillo/contraste antes de Retinex para simular distinta iluminación
                alpha = float(rng.uniform(0.75, 1.30))
                beta = float(rng.uniform(-24.0, 24.0))
                var = np.clip(var.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

                # En la segunda variación simulamos con frecuencia barba o lentes (cutout parcial)
                if intento == 1 and rng.random() < 0.70:
                    if rng.random() < 0.70:
                        y_ini = int(h * rng.uniform(0.66, 0.78))
                        var[y_ini:, :] = int(rng.uniform(15, 45))
                    else:
                        y1 = int(h * 0.30)
                        y2 = int(h * 0.43)
                        var[y1:y2, int(w * 0.15):int(w * 0.85)] = int(rng.uniform(20, 50))

                proc_var = preprocesar_rostro(var, TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0
                x_aug.append(proc_var)
                y_aug.append(lbl)

        negs = self._generar_negativos_sinteticos(
            bases_por_clase, max(160, int(len(imgs_crudas) * 1.1)), seed=seed + 35
        )
        x_aug.extend(negs)
        y_aug.extend([n_clases] * len(negs))

        orden = rng.permutation(len(x_aug))
        x_np = np.array(x_aug, dtype=np.float32)[orden][..., np.newaxis]
        y_np = np.array(y_aug, dtype=np.int32)[orden]
        return x_np, y_np

    def _split_estratificado_seguro(
        self, indices: np.ndarray, y: np.ndarray, test_size: float, seed: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        conteo = Counter(y.tolist())
        usar_strat = len(conteo) >= 2 and min(conteo.values()) >= 2 and int(len(y) * test_size) >= len(conteo)
        return train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            stratify=y if usar_strat else None,
        )

    def _entrenar_cnn(
        self,
        activas: List[PersonaInfo],
        notificar: Callable[[str], None],
        inicio: float,
    ) -> ResumenEntrenamiento:
        tf, keras = _importar_tf()
        notificar("Cargando dataset para CNN propia...")

        imgs_crudas: List[np.ndarray] = []
        y_list: List[int] = []
        label_map: Dict[int, str] = {}

        for label_id, persona in enumerate(activas):
            carpeta = self.gestor.dataset_dir / persona.nombre
            cargadas = 0
            for img_path in self.gestor._imagenes_en_carpeta(carpeta):
                img = leer_gris_utf8(img_path)
                if img is None:
                    continue
                imgs_crudas.append(img)
                y_list.append(label_id)
                cargadas += 1
            if cargadas > 0:
                label_map[label_id] = persona.nombre

        n_clases = len(label_map)
        if n_clases < 2 or len(imgs_crudas) < 20:
            return ResumenEntrenamiento(
                exito=False,
                mensaje="La CNN propia requiere al menos 2 personas activas con suficientes fotos.",
                personas_activas=n_clases,
                total_imagenes=len(imgs_crudas),
                modelos_entrenados=[],
                tiempo_seg=round(time.perf_counter() - inicio, 2),
            )

        y_np = np.array(y_list, dtype=np.int32)
        idx_todos = np.arange(len(imgs_crudas))
        idx_train_val, idx_test = self._split_estratificado_seguro(idx_todos, y_np, 0.20, seed=42)
        idx_train, idx_val = self._split_estratificado_seguro(
            idx_train_val, y_np[idx_train_val], 0.20, seed=13
        )

        notificar("Aplicando aumento de datos (luz/barba/desconocidos)...")
        x_train, y_train_aug = self._aumentar_datos_entrenamiento(
            [imgs_crudas[i] for i in idx_train], y_np[idx_train], n_clases=n_clases, seed=42
        )
        x_val_list: List[np.ndarray] = []
        bases_val: Dict[int, List[np.ndarray]] = {}
        for i in idx_val:
            proc_i = preprocesar_rostro(imgs_crudas[i], TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0
            x_val_list.append(proc_i)
            bases_val.setdefault(int(y_np[i]), []).append(proc_i)

        x_val = np.stack(x_val_list, axis=0)[..., np.newaxis]
        negs_val = self._generar_negativos_sinteticos(
            bases_val, max(24, len(idx_val) // 2), seed=99
        )
        x_val_fit = np.concatenate(
            [x_val, np.array(negs_val, dtype=np.float32)[..., np.newaxis]], axis=0
        )
        x_test = np.stack(
            [preprocesar_rostro(imgs_crudas[i], TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0 for i in idx_test],
            axis=0,
        )[..., np.newaxis]

        n_salidas = n_clases + 1  # última neurona = clase sintética Desconocido
        y_train_oh = keras.utils.to_categorical(y_train_aug, num_classes=n_salidas)
        y_val_fit_ids = np.concatenate(
            [y_np[idx_val], np.full(len(negs_val), n_clases, dtype=np.int32)]
        )
        y_val_fit_oh = keras.utils.to_categorical(y_val_fit_ids, num_classes=n_salidas)
        y_test_oh = keras.utils.to_categorical(y_np[idx_test], num_classes=n_salidas)

        notificar("Entrenando CNN propia desde cero...")
        keras.utils.set_random_seed(42)
        modelo = self._construir_cnn_propia(n_salidas)
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
            ),
        ]
        hist = modelo.fit(
            x_train,
            y_train_oh,
            batch_size=32,
            epochs=22,
            verbose=0,
            validation_data=(x_val_fit, y_val_fit_oh),
            callbacks=callbacks,
        )

        _, test_acc = modelo.evaluate(x_test, y_test_oh, verbose=0)
        val_accs = hist.history.get("val_accuracy", [0.0])
        val_acc = float(max(val_accs)) if val_accs else 0.0
        epocas_reales = len(hist.history.get("loss", []))

        notificar("Calibrando centroides de rechazo...")
        modelo_dual = self._construir_modelo_dual(modelo)
        _, embs_val_t = modelo_dual(tf.constant(x_val), training=False)
        embs_val = embs_val_t.numpy()
        y_val_ids = y_np[idx_val]
        media_global = np.mean(embs_val, axis=0).astype(np.float32)

        centroides: Dict[str, List[float]] = {}
        centroides_np: Dict[str, np.ndarray] = {}
        umbrales_emb: Dict[str, float] = {}
        for cid, nombre in label_map.items():
            embs_c = [embs_val[i] for i in range(len(y_val_ids)) if y_val_ids[i] == cid]
            if not embs_c:
                continue
            mat_c = np.vstack(embs_c).astype(np.float32)
            cent_dir = normalizar_l2(np.mean(mat_c, axis=0) - media_global)
            sims = np.array(
                [float(np.dot(normalizar_l2(e - media_global), cent_dir)) for e in mat_c],
                dtype=np.float32,
            )
            umbral_c = float(np.clip(np.percentile(sims, 5) - 0.24, 0.42, 0.68))
            centroides[nombre] = [float(v) for v in cent_dir.tolist()]
            centroides_np[nombre] = cent_dir
            umbrales_emb[nombre] = umbral_c

        duracion = round(time.perf_counter() - inicio, 2)
        metricas = {
            "val_accuracy": round(val_acc, 4),
            "test_accuracy": round(float(test_acc), 4),
            "epocas": int(epocas_reales),
            "tiempo_seg": duracion,
            "personas_activas": n_clases,
            "total_imagenes": len(imgs_crudas),
        }

        ruta_keras = self.base_dir / str(CONFIG_MODELOS["CNN"]["archivo"])
        self._guardar_archivo_seguro(modelo.save, ruta_keras, ".keras")

        meta_payload = {
            "labels": {str(k): v for k, v in label_map.items()},
            "centroides": centroides,
            "umbrales_emb": umbrales_emb,
            "media_global": [float(v) for v in media_global.tolist()],
            "metricas": metricas,
        }
        with self.cnn_meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta_payload, f, ensure_ascii=False, indent=2)

        self.gestor.guardar_firma_modelo("CNN", self.gestor.firma_dataset_activo())

        with self._lock:
            self.cnn_dual = modelo_dual
            self.cnn_labels = label_map
            self.cnn_centroides = centroides_np
            self.cnn_umbrales_emb = umbrales_emb
            self.cnn_media_global = media_global
            self.metricas_cnn = metricas
            self.rastreador.reiniciar()

        return ResumenEntrenamiento(
            exito=True,
            mensaje=f"CNN lista en {duracion:.1f}s · Test {test_acc:.1%} · {n_clases} activas",
            personas_activas=n_clases,
            total_imagenes=len(imgs_crudas),
            modelos_entrenados=["CNN"],
            tiempo_seg=duracion,
        )

    def entrenar(
        self,
        callback_estado: Optional[Callable[[str], None]] = None,
        solo_modelo: Optional[str] = None,
    ) -> ResumenEntrenamiento:
        """Entrena únicamente el modelo indicado (o el activo) para mantener actualizaciones ágiles."""
        inicio = time.perf_counter()
        modelo_obj = solo_modelo or self.tipo_modelo

        def notificar(msg: str) -> None:
            if callback_estado:
                callback_estado(msg)

        personas = self.gestor.listar_personas()
        activas = [p for p in personas if p.activo and p.total_fotos > 0]

        if not activas:
            with self._lock:
                if modelo_obj == "CNN":
                    for r in (
                        self.base_dir / str(CONFIG_MODELOS["CNN"]["archivo"]),
                        self.cnn_meta_path,
                    ):
                        if r.exists():
                            r.unlink()
                    self.cnn_dual = None
                    self.cnn_labels = {}
                    self.cnn_centroides = {}
                    self.cnn_umbrales_emb = {}
                    self.cnn_media_global = None
                    self.metricas_cnn = {}
                else:
                    with self.labels_path.open("w", encoding="utf-8") as f:
                        json.dump({}, f, ensure_ascii=False, indent=4)
                    ruta_xml = self.base_dir / str(CONFIG_MODELOS[modelo_obj]["archivo"])
                    if ruta_xml.exists():
                        ruta_xml.unlink()
                    self.labels = {}
                    self.reconocedor_clasico = None
                self.rastreador.reiniciar()
                self.gestor.guardar_firma_modelo(modelo_obj, self.gestor.firma_dataset_activo())

            return ResumenEntrenamiento(
                exito=True,
                mensaje="Sin personas activas. Todos los rostros saldrán como Desconocido.",
                personas_activas=0,
                total_imagenes=0,
                modelos_entrenados=[],
                tiempo_seg=round(time.perf_counter() - inicio, 2),
            )

        if modelo_obj in ("CNN", "Fisherfaces") and len(activas) < 2:
            modelo_obj = "LBPH"
            with self._lock:
                self.tipo_modelo = "LBPH"

        if modelo_obj == "CNN":
            return self._entrenar_cnn(activas, notificar, inicio)

        # Entrenamiento bajo demanda de un solo modelo clásico (LBPH / Eigenfaces / Fisherfaces)
        notificar(f"Leyendo imágenes para {modelo_obj}...")
        faces_data: List[np.ndarray] = []
        labels_list: List[int] = []
        label_map: Dict[int, str] = {}

        for label_id, persona in enumerate(activas):
            carpeta = self.gestor.dataset_dir / persona.nombre
            cargadas = 0
            for img_path in self.gestor._imagenes_en_carpeta(carpeta):
                img = leer_gris_utf8(img_path)
                if img is None:
                    continue
                faces_data.append(preprocesar_rostro(img, TAMANO_ROSTRO_CLASICO))
                labels_list.append(label_id)
                cargadas += 1
            if cargadas > 0:
                label_map[label_id] = persona.nombre

        if not faces_data:
            return ResumenEntrenamiento(
                exito=False,
                mensaje="No se encontraron imágenes válidas en las carpetas activas.",
                personas_activas=0,
                total_imagenes=0,
                modelos_entrenados=[],
                tiempo_seg=round(time.perf_counter() - inicio, 2),
            )

        y_np = np.array(labels_list, dtype=np.int32)
        notificar(f"Entrenando modelo {modelo_obj}...")
        rec = self._crear_reconocedor_clasico(modelo_obj)
        rec.train(faces_data, y_np)

        ruta_destino = self.base_dir / str(CONFIG_MODELOS[modelo_obj]["archivo"])
        self._guardar_archivo_seguro(rec.write, ruta_destino, ".xml")

        with self.labels_path.open("w", encoding="utf-8") as f:
            json.dump(label_map, f, ensure_ascii=False, indent=4)

        self.gestor.guardar_firma_modelo(modelo_obj, self.gestor.firma_dataset_activo())
        if self.tipo_modelo == modelo_obj:
            self.cargar_modelo_activo(modelo_obj)

        duracion = round(time.perf_counter() - inicio, 2)
        return ResumenEntrenamiento(
            exito=True,
            mensaje=f"{modelo_obj} listo en {duracion:.1f}s · {len(label_map)} activas · {len(faces_data)} muestras",
            personas_activas=len(label_map),
            total_imagenes=len(faces_data),
            modelos_entrenados=[modelo_obj],
            tiempo_seg=duracion,
        )
