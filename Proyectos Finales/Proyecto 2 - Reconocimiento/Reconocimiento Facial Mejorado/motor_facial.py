from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
from collections import Counter, deque
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
TAMANO_ROSTRO_CNN = (96, 96)
TAMANO_CAPTURA = (160, 160)
TAMANO_ROSTRO_CLASICO = (100, 100)
UMBRAL_NITIDEZ = 35.0
PREPROC_VERSION = "cnn_propia_v4"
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
        "umbral_default": 0.68,
        "umbral_min": 0.45,
        "umbral_max": 0.95,
        "descripcion": "CNN propia desde cero 96×96 (Keras)",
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
    cv.ellipse(mascara, (w // 2, h // 2), (int(w * 0.41), int(h * 0.47)), 0, 0, 360, 1.0, -1)
    k = 11 if w <= 64 else (13 if w <= 96 else 15)
    sigma = 3.5 if w <= 64 else (4.2 if w <= 96 else 5.0)
    mascara = cv.GaussianBlur(mascara, (k, k), sigmaX=sigma, sigmaY=sigma)
    _MASCARAS_CACHE[tamano] = mascara
    return mascara


def enumerar_camaras_windows() -> List[Tuple[int, str]]:
    """Lista las cámaras activas en Windows usando Media Foundation (incluye cámara virtual del teléfono)."""
    camaras: List[Tuple[int, str]] = []
    if os.name == "nt":
        try:
            ole32 = ctypes.windll.ole32
            mfplat = ctypes.windll.mfplat
            mf = ctypes.windll.mf
            ole32.CoInitializeEx(None, 2)
            mfplat.MFStartup(0x00020070, 0)

            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD),
                    ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

                @classmethod
                def from_str(cls, texto: str) -> "_GUID":
                    g = cls()
                    ole32.IIDFromString(texto, ctypes.byref(g))
                    return g

            attr_src = _GUID.from_str("{c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3}")
            attr_vidcap = _GUID.from_str("{8ac3587a-4ae7-42d8-99e0-0a6013eef90f}")
            attr_name = _GUID.from_str("{60d0e559-52f8-4fa2-bbce-acdb34a8ec01}")

            attrs = ctypes.c_void_p()
            if mfplat.MFCreateAttributes(ctypes.byref(attrs), 1) == 0 and attrs:
                vtbl = ctypes.cast(
                    ctypes.cast(attrs, ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                set_guid = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID)
                )(vtbl[24])
                set_guid(attrs, ctypes.byref(attr_src), ctypes.byref(attr_vidcap))

                devs = ctypes.POINTER(ctypes.c_void_p)()
                count = wintypes.UINT(0)
                if mf.MFEnumDeviceSources(attrs, ctypes.byref(devs), ctypes.byref(count)) == 0:
                    for i in range(count.value):
                        ptr = devs[i]
                        v = ctypes.cast(
                            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0],
                            ctypes.POINTER(ctypes.c_void_p),
                        )
                        get_str = ctypes.WINFUNCTYPE(
                            ctypes.c_long,
                            ctypes.c_void_p,
                            ctypes.POINTER(_GUID),
                            ctypes.POINTER(ctypes.c_wchar_p),
                            ctypes.POINTER(wintypes.UINT),
                        )(v[13])
                        nombre_ptr = ctypes.c_wchar_p()
                        largo = wintypes.UINT(0)
                        if get_str(ptr, ctypes.byref(attr_name), ctypes.byref(nombre_ptr), ctypes.byref(largo)) == 0:
                            nombre = str(nombre_ptr.value or f"Cámara {i}").strip()
                            camaras.append((i, nombre))
                            ole32.CoTaskMemFree(nombre_ptr)
                        else:
                            camaras.append((i, f"Cámara {i}"))
                        release_dev = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(v[2])
                        release_dev(ptr)
                    if devs:
                        ole32.CoTaskMemFree(devs)

                release_attrs = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])
                release_attrs(attrs)
        except Exception:
            camaras = []

    if camaras:
        return camaras

    # Respaldo sondeando índices por MSMF cuando Media Foundation no devuelve nombres
    api = cv.CAP_MSMF if os.name == "nt" else cv.CAP_ANY
    for idx in range(4):
        cap = cv.VideoCapture(idx, api)
        if cap.isOpened():
            camaras.append((idx, f"Cámara {idx}"))
            cap.release()
    return camaras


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
    """Normaliza iluminación (Retinex por percentiles + CLAHE) y aplica máscara elíptica."""
    if roi_gris.shape[:2] != (tamano[1], tamano[0]):
        roi_gris = cv.resize(roi_gris, tamano, interpolation=cv.INTER_CUBIC)

    # División Gaussiana con recorte por percentiles para evitar que reflejos aplanen el rostro
    sigma = 12.0 if tamano[0] <= 96 else 15.0
    img_f = roi_gris.astype(np.float32) + 1.0
    iluminacion = cv.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma) + 1.0
    retinex = np.log(img_f) - np.log(iluminacion)
    p_low, p_high = np.percentile(retinex, (2.0, 98.0))
    if p_high - p_low > 1e-5:
        retinex = np.clip(retinex, p_low, p_high)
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
        base = {
            "desactivados": [],
            "preproc_version": "",
            "firmas_modelos": {},
            "camara_preferida": "",
        }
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
                "camara_preferida": str(data.get("camara_preferida", "")),
            }
        except (OSError, json.JSONDecodeError):
            return base

    def _guardar_config(self, config: Dict[str, object]) -> None:
        with self.config_path.open("w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=4)

    def obtener_camara_preferida(self) -> str:
        with self._lock:
            return str(self._leer_config().get("camara_preferida", ""))

    def guardar_camara_preferida(self, nombre: str) -> None:
        with self._lock:
            cfg = self._leer_config()
            cfg["camara_preferida"] = str(nombre)
            self._guardar_config(cfg)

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
        """Guarda un recorte facial alineado de 160x160 en escala de grises dentro de dataset/<Nombre>/."""
        with self._lock:
            existente = self.existe_persona(nombre)
            nombre_carpeta = existente if existente else nombre
            carpeta = self.dataset_dir / nombre_carpeta
            carpeta.mkdir(parents=True, exist_ok=True)

            if roi_gris.ndim == 3:
                roi_gris = cv.cvtColor(roi_gris, cv.COLOR_BGR2GRAY)

            if roi_gris.shape[:2] != (TAMANO_CAPTURA[1], TAMANO_CAPTURA[0]):
                img_guardar = cv.resize(roi_gris, TAMANO_CAPTURA, interpolation=cv.INTER_CUBIC)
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
        self._auto_fallback_lbph = False

        self.rastreador = RastreadorTemporal()
        self._ultimos_resultados: List[ResultadoRostro] = []
        self.face_cascade = self._cargar_haar()
        self.eye_cascade = self._cargar_haar_ojos()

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

    def _cargar_haar_ojos(self) -> Optional[cv.CascadeClassifier]:
        haar_cv = Path(cv.data.haarcascades) if hasattr(cv, "data") else None
        candidatos = [
            self.base_dir / "data" / "haarcascade_eye_tree_eyeglasses.xml",
            self.base_dir / "data" / "haarcascade_eye.xml",
        ]
        if haar_cv is not None:
            candidatos.extend([
                haar_cv / "haarcascade_eye_tree_eyeglasses.xml",
                haar_cv / "haarcascade_eye.xml",
            ])
        for ruta in candidatos:
            if ruta.exists():
                clf = cv.CascadeClassifier(str(ruta))
                if not clf.empty():
                    return clf
        return None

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
        """CNN propia de 4 bloques (96x96) basada en CNNriesgo.ipynb con regularización L2."""
        _, keras = _importar_tf()
        layers = keras.layers
        reg = keras.regularizers.l2(1e-4)

        entrada = keras.Input(shape=(TAMANO_ROSTRO_CNN[1], TAMANO_ROSTRO_CNN[0], 1), name="entrada_rostro")
        x = entrada
        for filtros in (24, 48, 64, 96):
            x = layers.Conv2D(
                filtros, kernel_size=(3, 3), padding="same", kernel_regularizer=reg
            )(x)
            x = layers.LeakyReLU(negative_slope=0.1)(x)
            x = layers.MaxPooling2D((2, 2), padding="same")(x)

        x = layers.Flatten()(x)
        x = layers.Dropout(0.35)(x)
        emb = layers.Dense(128, activation="linear", kernel_regularizer=reg, name="embedding_facial")(x)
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
            self._auto_fallback_lbph = False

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

    def extraer_rostro_alineado(
        self, frame_gris: np.ndarray, caja: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Alinea la inclinación facial detectando ambos ojos con Haar antes de recortar."""
        h_img, w_img = frame_gris.shape[:2]
        x, y, w, h = caja
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)
        roi = frame_gris[y1:y2, x1:x2]
        if roi.size == 0 or self.eye_cascade is None or (x2 - x1) < 52 or (y2 - y1) < 52:
            return roi

        rw = x2 - x1
        rh = y2 - y1
        sup = roi[: max(20, int(rh * 0.56)), :]
        min_ojo = max(12, rw // 10)
        ojos = self.eye_cascade.detectMultiScale(
            sup,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(min_ojo, min_ojo),
            maxSize=(int(rw * 0.45), int(rh * 0.40)),
        )
        if len(ojos) < 2:
            return roi

        # Elegir mejor candidato izquierdo y mejor candidato derecho por tamaño
        izq = [o for o in ojos if (o[0] + o[2] * 0.5) < rw * 0.5]
        der = [o for o in ojos if (o[0] + o[2] * 0.5) >= rw * 0.5]
        if not izq or not der:
            return roi

        o_izq = max(izq, key=lambda o: o[2] * o[3])
        o_der = max(der, key=lambda o: o[2] * o[3])
        lx = o_izq[0] + o_izq[2] * 0.5
        ly = o_izq[1] + o_izq[3] * 0.5
        rx = o_der[0] + o_der[2] * 0.5
        ry = o_der[1] + o_der[3] * 0.5

        dx = rx - lx
        dy = ry - ly
        if dx < rw * 0.20 or dx > rw * 0.65 or abs(dy) > rh * 0.24:
            return roi

        angulo = math.degrees(math.atan2(dy, dx))
        if abs(angulo) < 1.2 or abs(angulo) > 22.0:
            return roi

        margen = int(max(rw, rh) * 0.25)
        px1 = max(0, x1 - margen)
        py1 = max(0, y1 - margen)
        px2 = min(w_img, x2 + margen)
        py2 = min(h_img, y2 + margen)
        parche = frame_gris[py1:py2, px1:px2]

        centro = (float((x1 - px1) + (lx + rx) * 0.5), float((y1 - py1) + (ly + ry) * 0.5))
        mat = cv.getRotationMatrix2D(centro, angulo, 1.0)
        rotado = cv.warpAffine(parche, mat, (parche.shape[1], parche.shape[0]), borderMode=cv.BORDER_REFLECT_101)

        cx_roi = int(round(x1 - px1))
        cy_roi = int(round(y1 - py1))
        recorte = rotado[max(0, cy_roi):min(rotado.shape[0], cy_roi + rh), max(0, cx_roi):min(rotado.shape[1], cx_roi + rw)]
        return recorte if recorte.size > 0 else roi

    def predecir_lote_cnn(
        self, rostros_gris: List[np.ndarray]
    ) -> List[Tuple[str, bool, float, int, float]]:
        """Evalúa un lote de rostros con TTA espejo, embeddings centrados y margen Top1-Top2."""
        if not rostros_gris:
            return []

        with self._lock:
            umbral = self.umbrales["CNN"]
            cnn_dual = self.cnn_dual
            cnn_labels = dict(self.cnn_labels)
            cnn_centroides = dict(self.cnn_centroides)
            cnn_umbrales_emb = dict(self.cnn_umbrales_emb)
            cnn_media_global = self.cnn_media_global

        if cnn_dual is None or not cnn_labels:
            return [("Desconocido", False, 0.0, 0, 0.0) for _ in rostros_gris]

        tf, _ = _importar_tf()
        pares: List[np.ndarray] = []
        for rostro in rostros_gris:
            proc = preprocesar_rostro(rostro, TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0
            pares.append(proc)
            pares.append(cv.flip(proc, 1))

        lote = np.stack(pares, axis=0)[..., np.newaxis]
        probs_t, embs_t = cnn_dual(tf.constant(lote), training=False)
        probs_np = probs_t.numpy()
        embs_np = embs_t.numpy()

        salida: List[Tuple[str, bool, float, int, float]] = []
        n_conocidas = len(cnn_labels)
        max_prob_unk = max(0.02, 0.14 * (1.0 - umbral))
        for idx in range(len(rostros_gris)):
            i0 = idx * 2
            probs = 0.5 * (probs_np[i0] + probs_np[i0 + 1])

            clase_id = int(np.argmax(probs))
            prob_max = float(probs[clase_id])
            prob_unk = float(probs[-1]) if len(probs) > n_conocidas else 0.0
            nombre_cand = cnn_labels.get(clase_id, "Desconocido")

            probs_conocidas = probs[:n_conocidas]
            if len(probs_conocidas) >= 2:
                ordenadas = np.sort(probs_conocidas)
                margen = float(ordenadas[-1] - ordenadas[-2])
            else:
                margen = 1.0

            centroide = cnn_centroides.get(nombre_cand)
            umbral_emb = cnn_umbrales_emb.get(nombre_cand, 0.34)
            if centroide is not None:
                v0 = embs_np[i0] - cnn_media_global if cnn_media_global is not None else embs_np[i0]
                v1 = embs_np[i0 + 1] - cnn_media_global if cnn_media_global is not None else embs_np[i0 + 1]
                sim_0 = float(np.dot(normalizar_l2(v0), centroide))
                sim_1 = float(np.dot(normalizar_l2(v1), centroide))
                sim_emb = max(sim_0, sim_1)
            else:
                sim_emb = 0.0

            reconocido = (
                nombre_cand != "Desconocido"
                and prob_max >= umbral
                and prob_unk < max_prob_unk
                and sim_emb >= umbral_emb
                and margen >= 0.15
            )
            nombre_final = nombre_cand if reconocido else "Desconocido"
            pasa_extra = (sim_emb >= umbral_emb) and (prob_unk < max_prob_unk) and (margen >= 0.15)
            puntaje_mostrar = prob_max if pasa_extra else min(prob_max, umbral * 0.6)
            conf = calcular_confianza_pct(puntaje_mostrar, umbral, reconocido, es_probabilidad=True)
            salida.append((nombre_final, reconocido, prob_max, conf, sim_emb))
        return salida

    def analizar_frame(self, frame_bgr: np.ndarray) -> List[ResultadoRostro]:
        """Detecta, alinea ojos y clasifica todos los rostros visibles sin bloquear la interfaz."""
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
            rec_clasico = self.reconocedor_clasico
            labels_clasico = dict(self.labels)
        finally:
            self._lock.release()

        resultados_crudos: List[ResultadoRostro] = []

        if tipo == "CNN":
            recortes = [self.extraer_rostro_alineado(frame_gris, c) for c in caras]
            preds = self.predecir_lote_cnn(recortes)
            for (x, y, w, h), (nombre_final, reconocido, prob_max, conf, _sim) in zip(caras, preds):
                resultados_crudos.append(
                    ResultadoRostro(x, y, w, h, nombre_final, reconocido, prob_max, conf)
                )
        else:
            for (x, y, w, h) in caras:
                if rec_clasico is None or not labels_clasico:
                    resultados_crudos.append(ResultadoRostro(x, y, w, h, "Desconocido", False, 9999.0, 0))
                    continue

                roi = self.extraer_rostro_alineado(frame_gris, (x, y, w, h))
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
                    corte = int(rng.integers(int(h * 0.30), int(h * 0.50)))
                    neg_img[:corte, :] = im2[:corte, :]
                elif r < 0.86:
                    neg_img = im1.copy()
                    corte = int(rng.integers(int(w * 0.38), int(w * 0.62)))
                    neg_img[:, corte:] = im2[:, corte:]
                else:
                    neg_img = im1.copy()
                    neg_img[int(h * 0.22):int(h * 0.56), int(w * 0.18):int(w * 0.82)] = im2[
                        int(h * 0.22):int(h * 0.56), int(w * 0.18):int(w * 0.82)
                    ]
            salida.append(neg_img.astype(np.float32))

        return salida

    def _aumentar_datos_entrenamiento(
        self, imgs_crudas: List[np.ndarray], y_ids: np.ndarray, n_clases: int, seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Genera variaciones realistas (escala, ángulo, luz lateral, barba/lentes) y negativos OOD."""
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

                if intento == 0:
                    angulo = float(rng.uniform(-18.0, 18.0))
                    escala = float(rng.uniform(0.88, 1.12))
                    dx = float(rng.uniform(-w * 0.05, w * 0.05))
                    dy = float(rng.uniform(-h * 0.05, h * 0.05))
                else:
                    angulo = float(rng.uniform(-12.0, 12.0))
                    escala = float(rng.uniform(0.90, 1.10))
                    dx = float(rng.uniform(-w * 0.04, w * 0.04))
                    dy = float(rng.uniform(-h * 0.04, h * 0.04))

                mat = cv.getRotationMatrix2D((w * 0.5, h * 0.5), angulo, escala)
                mat[0, 2] += dx
                mat[1, 2] += dy
                var = cv.warpAffine(var, mat, (w, h), borderMode=cv.BORDER_REFLECT_101)

                var_f = var.astype(np.float32)
                if intento == 0:
                    alpha = float(rng.uniform(0.80, 1.22))
                    beta = float(rng.uniform(-18.0, 18.0))
                    var = np.clip(var_f * alpha + beta, 0, 255).astype(np.uint8)
                else:
                    # Simulación de luz lateral direccional, blur leve y accesorios
                    if rng.random() < 0.55:
                        g_a = float(rng.uniform(0.45, 0.90))
                        g_b = float(rng.uniform(1.05, 1.38))
                        ramp = np.linspace(g_a, g_b, w, dtype=np.float32)[None, :]
                        if rng.random() < 0.5:
                            ramp = ramp[:, ::-1]
                        var_f = var_f * ramp

                    alpha = float(rng.uniform(0.72, 1.32))
                    beta = float(rng.uniform(-24.0, 24.0))
                    var = np.clip(var_f * alpha + beta, 0, 255).astype(np.uint8)

                    if rng.random() < 0.18:
                        var = cv.GaussianBlur(var, (3, 3), 0)

                    if rng.random() < 0.70:
                        if rng.random() < 0.68:
                            y_ini = int(h * rng.uniform(0.66, 0.78))
                            var[y_ini:, :] = int(rng.uniform(15, 45))
                        else:
                            y1 = int(h * 0.28)
                            y2 = int(h * 0.44)
                            var[y1:y2, int(w * 0.14):int(w * 0.86)] = int(rng.uniform(20, 50))

                proc_var = preprocesar_rostro(var, TAMANO_ROSTRO_CNN).astype(np.float32) / 255.0
                x_aug.append(proc_var)
                y_aug.append(lbl)

        negs = self._generar_negativos_sinteticos(
            bases_por_clase, max(160, int(len(imgs_crudas) * 1.05)), seed=seed + 35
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
            umbral_c = float(np.clip(np.percentile(sims, 5) - 0.35, 0.34, 0.52))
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

        if len(activas) >= 2 and self._auto_fallback_lbph and (solo_modelo is None or solo_modelo == "LBPH"):
            modelo_obj = "CNN"
            with self._lock:
                self.tipo_modelo = "CNN"
                self._auto_fallback_lbph = False
        elif modelo_obj in ("CNN", "Fisherfaces") and len(activas) < 2:
            if modelo_obj == "CNN":
                self._auto_fallback_lbph = True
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
