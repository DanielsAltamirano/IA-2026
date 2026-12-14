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

BASE_DIR = Path(__file__).resolve().parent
TAMANO_ROSTRO_CLASICO = (100, 100)
TAMANO_ROSTRO_SFACE = (112, 112)
UMBRAL_NITIDEZ = 35.0
PREPROC_VERSION = "sface_retinex_v2"
EXTENSIONES_IMAGEN = (".jpg", ".jpeg", ".png")

# Nombres reservados en Windows que no pueden usarse como carpeta
NOMBRES_RESERVADOS = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}

CONFIG_MODELOS: Dict[str, Dict[str, object]] = {
    "SFace": {
        "archivo": "embeddings_sface.npz",
        "es_similitud": True,
        "umbral_default": 0.38,
        "umbral_min": 0.22,
        "umbral_max": 0.65,
        "descripcion": "Embeddings 128D (rasgos faciales)",
    },
    "LBPH": {
        "archivo": "modeloLBPH.xml",
        "es_similitud": False,
        "umbral_default": 72.0,
        "umbral_min": 35.0,
        "umbral_max": 120.0,
        "descripcion": "Histogramas binarios locales",
    },
    "Eigenfaces": {
        "archivo": "modeloEigenface.xml",
        "es_similitud": False,
        "umbral_default": 4200.0,
        "umbral_min": 1500.0,
        "umbral_max": 7500.0,
        "descripcion": "PCA (80 componentes)",
    },
    "Fisherfaces": {
        "archivo": "modeloFisherface.xml",
        "es_similitud": False,
        "umbral_default": 900.0,
        "umbral_min": 200.0,
        "umbral_max": 2500.0,
        "descripcion": "LDA (requiere ≥2 personas)",
    },
}

_CLAHE = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def _crear_mascara_eliptica(tamano: Tuple[int, int]) -> np.ndarray:
    """Genera máscara ovalada suave para atenuar fondo y concentrar el peso en el rostro."""
    w, h = tamano
    mascara = np.zeros((h, w), dtype=np.float32)
    cv.ellipse(mascara, (w // 2, h // 2), (int(w * 0.39), int(h * 0.46)), 0, 0, 360, 1.0, -1)
    mascara = cv.GaussianBlur(mascara, (15, 15), sigmaX=5.0, sigmaY=5.0)
    return mascara


_MASCARA_ELIPTICA = _crear_mascara_eliptica(TAMANO_ROSTRO_CLASICO)


def leer_gris_utf8(ruta: Path) -> Optional[np.ndarray]:
    """Lee una imagen en escala de grises soportando tildes o ñ en Windows."""
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
        if datos.size == 0:
            return None
        return cv.imdecode(datos, cv.IMREAD_GRAYSCALE)
    except OSError:
        return None


def leer_bgr_utf8(ruta: Path) -> Optional[np.ndarray]:
    """Lee una imagen a color BGR soportando rutas UTF-8 en Windows."""
    try:
        datos = np.fromfile(str(ruta), dtype=np.uint8)
        if datos.size == 0:
            return None
        return cv.imdecode(datos, cv.IMREAD_COLOR)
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


def preprocesar_rostro(roi_gris: np.ndarray) -> np.ndarray:
    """Normaliza iluminación (Retinex + CLAHE) y enmascara bordes para modelos clásicos."""
    if roi_gris.shape[:2] != TAMANO_ROSTRO_CLASICO:
        roi_gris = cv.resize(roi_gris, TAMANO_ROSTRO_CLASICO, interpolation=cv.INTER_CUBIC)

    # División Gaussiana (Retinex simple) para atenuar sombras laterales e iluminación desigual
    img_f = roi_gris.astype(np.float32) + 1.0
    iluminacion = cv.GaussianBlur(img_f, (0, 0), sigmaX=15.0, sigmaY=15.0) + 1.0
    retinex = np.log(img_f) - np.log(iluminacion)
    norm = cv.normalize(retinex, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    ecualizada = _CLAHE.apply(norm)
    enmascarada = (ecualizada.astype(np.float32) * _MASCARA_ELIPTICA).clip(0, 255).astype(np.uint8)
    return enmascarada


def normalizar_l2(vec: np.ndarray) -> np.ndarray:
    norma = float(np.linalg.norm(vec))
    if norma <= 1e-8:
        return vec.astype(np.float32)
    return (vec / norma).astype(np.float32)


def calcular_confianza_pct(
    puntaje: float, umbral: float, reconocido: bool, es_similitud: bool
) -> int:
    """Convierte similitud coseno o distancia en un porcentaje orientativo (0-99%)."""
    if es_similitud:
        if reconocido:
            rango = max(0.85 - umbral, 0.08)
            pct = 60.0 + ((puntaje - umbral) / rango) * 39.0
            return int(round(max(60.0, min(99.0, pct))))
        if umbral <= 0:
            return 0
        pct = (max(0.0, puntaje) / umbral) * 49.0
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

    def guardar_preproc_version(self, version: str) -> None:
        with self._lock:
            cfg = self._leer_config()
            cfg["preproc_version"] = version
            self._guardar_config(cfg)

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

    def firma_carpeta(self, carpeta: Path) -> str:
        imgs = self._imagenes_en_carpeta(carpeta)
        if not imgs:
            return "0:"
        return f"{len(imgs)}:{imgs[-1].name}"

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

    def guardar_rostro(self, nombre: str, imagen_rostro: np.ndarray) -> Path:
        """Guarda un recorte facial (112x112 BGR para SFace o 100x100 gris) en dataset/<Nombre>/."""
        with self._lock:
            existente = self.existe_persona(nombre)
            nombre_carpeta = existente if existente else nombre
            carpeta = self.dataset_dir / nombre_carpeta
            carpeta.mkdir(parents=True, exist_ok=True)

            if imagen_rostro.ndim == 3:
                objetivo = TAMANO_ROSTRO_SFACE
            else:
                objetivo = TAMANO_ROSTRO_CLASICO

            if imagen_rostro.shape[:2] != objetivo:
                img_guardar = cv.resize(imagen_rostro, objetivo, interpolation=cv.INTER_CUBIC)
            else:
                img_guardar = imagen_rostro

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
    """Coordina detección YuNet/Haar, embeddings SFace, modelos clásicos bajo demanda y predicción."""

    def __init__(self, base_dir: Path = BASE_DIR) -> None:
        self.base_dir = Path(base_dir)
        self.gestor = GestorDataset(self.base_dir)
        self.labels_path = self.base_dir / "labels.json"
        self._lock = threading.RLock()
        self._sface_lock = threading.Lock()

        self.tipo_modelo = "SFace"
        self.umbrales: Dict[str, float] = {
            k: float(v["umbral_default"]) for k, v in CONFIG_MODELOS.items()
        }
        self.labels: Dict[int, str] = {}
        self.reconocedor_clasico = None

        # Índice activo para SFace: {nombre: (centroide_128d, matriz_prototipos_Kx128)}
        self.indice_sface: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        self.rastreador = RastreadorTemporal()
        self._ultimos_resultados: List[ResultadoRostro] = []

        self.face_cascade = self._cargar_haar()
        self.yunet, self.sface = self._cargar_onnx()
        if self.sface is None:
            self.tipo_modelo = "LBPH"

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

    def _cargar_onnx(self):
        ruta_yunet = self.base_dir / "data" / "face_detection_yunet_2023mar.onnx"
        ruta_sface = self.base_dir / "data" / "face_recognition_sface_2021dec.onnx"
        yunet = None
        sface = None
        if ruta_yunet.exists() and ruta_sface.exists():
            try:
                yunet = cv.FaceDetectorYN.create(
                    str(ruta_yunet),
                    "",
                    (320, 320),
                    score_threshold=0.72,
                    nms_threshold=0.3,
                    top_k=50,
                )
                sface = cv.FaceRecognizerSF.create(str(ruta_sface), "")
            except cv.error:
                yunet = None
                sface = None
        return yunet, sface

    def _crear_reconocedor_clasico(self, tipo: str):
        if tipo == "LBPH":
            return cv.face.LBPHFaceRecognizer_create()
        if tipo == "Eigenfaces":
            return cv.face.EigenFaceRecognizer_create(num_components=80)
        if tipo == "Fisherfaces":
            return cv.face.FisherFaceRecognizer_create()
        raise ValueError(f"Modelo clásico no soportado: {tipo}")

    def _guardar_archivo_seguro(self, escritor: Callable[[str], None], ruta_destino: Path, suffix: str) -> None:
        """Escribe primero en archivo temporal local para evitar bloqueos al sincronizar con Google Drive."""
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
        """Comprueba si el modelo seleccionado falta o no coincide con las personas activas actuales."""
        clave = tipo or self.tipo_modelo
        activas = [p for p in self.gestor.listar_personas() if p.activo and p.total_fotos > 0]
        if not activas:
            return False
        ruta_archivo = self.base_dir / str(CONFIG_MODELOS[clave]["archivo"])
        if not ruta_archivo.exists():
            return True
        if self.gestor.obtener_preproc_version() != PREPROC_VERSION:
            return True
        firma_actual = self.gestor.firma_dataset_activo()
        return self.gestor.obtener_firma_modelo(clave) != firma_actual

    def _leer_cache_sface(self) -> Dict[str, Tuple[str, np.ndarray, np.ndarray]]:
        """Carga el caché de embeddings (de todas las personas guardadas) desde disco."""
        ruta_npz = self.base_dir / str(CONFIG_MODELOS["SFace"]["archivo"])
        cache: Dict[str, Tuple[str, np.ndarray, np.ndarray]] = {}
        if not ruta_npz.exists():
            return cache
        try:
            with np.load(str(ruta_npz), allow_pickle=False) as npz:
                meta = json.loads(str(npz["meta_json"].item()))
                nombres: List[str] = meta.get("nombres", [])
                firmas: Dict[str, str] = meta.get("firmas", {})
                for idx, nombre in enumerate(nombres):
                    k_cent = f"cent_{idx}"
                    k_prot = f"prot_{idx}"
                    if k_cent in npz and k_prot in npz:
                        cache[nombre] = (
                            str(firmas.get(nombre, "")),
                            npz[k_cent].astype(np.float32),
                            npz[k_prot].astype(np.float32),
                        )
        except Exception:
            return {}
        return cache

    def _guardar_cache_sface(self, cache: Dict[str, Tuple[str, np.ndarray, np.ndarray]]) -> None:
        ruta_npz = self.base_dir / str(CONFIG_MODELOS["SFace"]["archivo"])
        nombres = sorted(cache.keys(), key=str.casefold)
        firmas = {n: cache[n][0] for n in nombres}
        arrays: Dict[str, np.ndarray] = {
            "meta_json": np.array(json.dumps({"nombres": nombres, "firmas": firmas}, ensure_ascii=False))
        }
        for idx, nombre in enumerate(nombres):
            _, cent, prot = cache[nombre]
            arrays[f"cent_{idx}"] = cent.astype(np.float32)
            arrays[f"prot_{idx}"] = prot.astype(np.float32)

        def escribir(tmp_path: str) -> None:
            with open(tmp_path, "wb") as f:
                np.savez_compressed(f, **arrays)

        self._guardar_archivo_seguro(escribir, ruta_npz, ".npz")

    def cargar_modelo_activo(self, tipo_forzado: Optional[str] = None) -> bool:
        """Lee modelos desde disco fuera del lock y hace swap atómico de referencias."""
        clave = tipo_forzado or self.tipo_modelo
        personas = self.gestor.listar_personas()
        activas = {p.nombre for p in personas if p.activo and p.total_fotos > 0}

        if clave == "SFace":
            cache = self._leer_cache_sface()
            nuevo_indice = {
                nombre: (cent, prot)
                for nombre, (_, cent, prot) in cache.items()
                if nombre in activas
            }
            with self._lock:
                self.indice_sface = nuevo_indice
                self.reconocedor_clasico = None
                self.rastreador.reiniciar()
            return bool(nuevo_indice) or not activas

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
        if tipo == "SFace" and self.sface is None:
            return False, "Faltan modelos ONNX de YuNet/SFace en data/.", False

        activas = [p for p in self.gestor.listar_personas() if p.activo and p.total_fotos > 0]
        if tipo == "Fisherfaces" and len(activas) < 2:
            return False, "Fisherfaces requiere al menos 2 personas activas.", False

        with self._lock:
            self.tipo_modelo = tipo

        requiere = self.necesita_entrenar(tipo)
        if requiere:
            return True, f"Actualizando {tipo}...", True

        self.cargar_modelo_activo(tipo)
        return True, f"Modelo activo: {tipo}", False

    def detectar_rostros_detallado(
        self, frame_bgr: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]]:
        """Detecta rostros (YuNet prioritario, Haar de respaldo) ordenados por área descendente."""
        h_img, w_img = frame_bgr.shape[:2]
        resultados: List[Tuple[Tuple[int, int, int, int], Optional[np.ndarray]]] = []

        if self.yunet is not None:
            self.yunet.setInputSize((w_img, h_img))
            _, caras = self.yunet.detect(frame_bgr)
            if caras is not None and len(caras) > 0:
                for row in caras:
                    x = max(0, int(row[0]))
                    y = max(0, int(row[1]))
                    w = min(w_img - x, int(row[2]))
                    h = min(h_img - y, int(row[3]))
                    if w >= 40 and h >= 40:
                        resultados.append(((x, y, w, h), row.copy()))
        else:
            gris = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
            caras = self.face_cascade.detectMultiScale(
                gris, scaleFactor=1.18, minNeighbors=5, minSize=(60, 60)
            )
            for (x, y, w, h) in caras:
                resultados.append(((int(x), int(y), int(w), int(h)), None))

        resultados.sort(key=lambda item: item[0][2] * item[0][3], reverse=True)
        return resultados

    def extraer_recorte_captura(
        self,
        frame_bgr: np.ndarray,
        face_row: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """Alinea el rostro por sus 5 landmarks si YuNet lo detectó; si no, recorta a 112x112 BGR."""
        if face_row is not None and self.sface is not None:
            with self._sface_lock:
                alineado = self.sface.alignCrop(frame_bgr, face_row)
            return alineado
        x, y, w, h = bbox
        roi = frame_bgr[y:y + h, x:x + w]
        return cv.resize(roi, TAMANO_ROSTRO_SFACE, interpolation=cv.INTER_CUBIC)

    def _extraer_embedding_sface(
        self, frame_bgr: np.ndarray, face_row: Optional[np.ndarray], bbox: Optional[Tuple[int, int, int, int]]
    ) -> Optional[np.ndarray]:
        if self.sface is None:
            return None
        try:
            with self._sface_lock:
                if face_row is not None:
                    aligned = self.sface.alignCrop(frame_bgr, face_row)
                elif bbox is not None:
                    x, y, w, h = bbox
                    roi = frame_bgr[y:y + h, x:x + w]
                    aligned = cv.resize(roi, TAMANO_ROSTRO_SFACE, interpolation=cv.INTER_CUBIC)
                else:
                    aligned = (
                        frame_bgr
                        if frame_bgr.shape[:2] == TAMANO_ROSTRO_SFACE
                        else cv.resize(frame_bgr, TAMANO_ROSTRO_SFACE, interpolation=cv.INTER_CUBIC)
                    )
                feat = self.sface.feature(aligned)
            return normalizar_l2(feat.reshape(-1))
        except cv.error:
            return None

    def analizar_frame(self, frame_bgr: np.ndarray) -> List[ResultadoRostro]:
        """Detecta y clasifica todos los rostros visibles sin bloquear el hilo de interfaz."""
        detecciones = self.detectar_rostros_detallado(frame_bgr)
        if not detecciones:
            self._ultimos_resultados = []
            return []

        if not self._lock.acquire(blocking=False):
            return list(self._ultimos_resultados)

        try:
            tipo = self.tipo_modelo
            umbral = self.umbrales[tipo]
            es_sim = bool(CONFIG_MODELOS[tipo]["es_similitud"])
            indice_sface = dict(self.indice_sface)
            rec_clasico = self.reconocedor_clasico
            labels_clasico = dict(self.labels)
        finally:
            self._lock.release()

        resultados_crudos: List[ResultadoRostro] = []
        frame_gris = None if tipo == "SFace" else cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)

        for (x, y, w, h), face_row in detecciones:
            if tipo == "SFace":
                if not indice_sface or self.sface is None:
                    resultados_crudos.append(ResultadoRostro(x, y, w, h, "Desconocido", False, 0.0, 0))
                    continue

                emb = self._extraer_embedding_sface(frame_bgr, face_row, (x, y, w, h))
                if emb is None:
                    resultados_crudos.append(ResultadoRostro(x, y, w, h, "Desconocido", False, 0.0, 0))
                    continue

                mejor_nombre = "Desconocido"
                mejor_sim = -1.0
                for nombre, (cent, prototipos) in indice_sface.items():
                    sim_cent = float(np.dot(emb, cent))
                    sims_prot = np.dot(prototipos, emb)
                    sim_max = float(np.max(sims_prot))
                    sim_comb = 0.55 * sim_max + 0.45 * sim_cent
                    if sim_comb > mejor_sim:
                        mejor_sim = sim_comb
                        mejor_nombre = nombre

                reconocido = mejor_sim >= umbral
                nombre_final = mejor_nombre if reconocido else "Desconocido"
                conf = calcular_confianza_pct(mejor_sim, umbral, reconocido, es_similitud=True)
                resultados_crudos.append(
                    ResultadoRostro(x, y, w, h, nombre_final, reconocido, mejor_sim, conf)
                )
            else:
                if rec_clasico is None or not labels_clasico or frame_gris is None:
                    resultados_crudos.append(ResultadoRostro(x, y, w, h, "Desconocido", False, 9999.0, 0))
                    continue

                roi = frame_gris[y:y + h, x:x + w]
                rostro_proc = preprocesar_rostro(roi)
                try:
                    label_id, distancia = rec_clasico.predict(rostro_proc)
                except cv.error:
                    resultados_crudos.append(ResultadoRostro(x, y, w, h, "Desconocido", False, 9999.0, 0))
                    continue

                reconocido = distancia < umbral and label_id in labels_clasico
                nombre_final = labels_clasico[label_id] if reconocido else "Desconocido"
                conf = calcular_confianza_pct(float(distancia), umbral, reconocido, es_similitud=False)
                resultados_crudos.append(
                    ResultadoRostro(x, y, w, h, nombre_final, reconocido, float(distancia), conf)
                )

        suavizados = self.rastreador.suavizar(resultados_crudos)
        self._ultimos_resultados = suavizados
        return suavizados

    def _seleccionar_prototipos_diversos(
        self, embeddings: List[np.ndarray], max_prototipos: int = 12
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calcula centroide normalizado y elige embeddings diversos (distintas poses/iluminación)."""
        matriz = np.vstack(embeddings).astype(np.float32)
        centroide = normalizar_l2(np.mean(matriz, axis=0))

        if len(embeddings) <= max_prototipos:
            return centroide, matriz

        # Empezamos con el más cercano al centroide y vamos agregando los más distintos entre sí
        sims_cent = matriz @ centroide
        elegidos = [int(np.argmax(sims_cent))]
        min_dist_al_grupo = 1.0 - (matriz @ matriz[elegidos[0]])

        while len(elegidos) < max_prototipos:
            siguiente = int(np.argmax(min_dist_al_grupo))
            if siguiente in elegidos:
                break
            elegidos.append(siguiente)
            nuevas_dists = 1.0 - (matriz @ matriz[siguiente])
            min_dist_al_grupo = np.minimum(min_dist_al_grupo, nuevas_dists)

        return centroide, matriz[elegidos]

    def _entrenar_sface(
        self, personas: List[PersonaInfo], notificar: Callable[[str], None]
    ) -> Tuple[int, int]:
        cache_previo = self._leer_cache_sface()
        nuevo_cache: Dict[str, Tuple[str, np.ndarray, np.ndarray]] = {}
        total_procesadas = 0

        for persona in personas:
            if persona.total_fotos <= 0:
                continue
            carpeta = self.gestor.dataset_dir / persona.nombre
            firma = self.gestor.firma_carpeta(carpeta)

            if persona.nombre in cache_previo and cache_previo[persona.nombre][0] == firma:
                nuevo_cache[persona.nombre] = cache_previo[persona.nombre]
                continue

            notificar(f"Extrayendo rasgos faciales de {persona.nombre}...")
            imgs = self.gestor._imagenes_en_carpeta(carpeta)
            if not imgs:
                continue

            # Tomamos hasta 40 muestras distribuidas uniformemente para cubrir todo el registro
            if len(imgs) > 40:
                indices = np.linspace(0, len(imgs) - 1, 40, dtype=int)
                muestras = [imgs[i] for i in indices]
            else:
                muestras = imgs

            embs: List[np.ndarray] = []
            for img_path in muestras:
                img_bgr = leer_bgr_utf8(img_path)
                if img_bgr is None:
                    continue
                emb = self._extraer_embedding_sface(img_bgr, None, None)
                if emb is not None:
                    embs.append(emb)
                    total_procesadas += 1

            if embs:
                cent, prot = self._seleccionar_prototipos_diversos(embs, max_prototipos=12)
                nuevo_cache[persona.nombre] = (firma, cent, prot)

        self._guardar_cache_sface(nuevo_cache)
        activas = [p for p in personas if p.activo and p.nombre in nuevo_cache]
        nuevo_indice = {p.nombre: (nuevo_cache[p.nombre][1], nuevo_cache[p.nombre][2]) for p in activas}

        with self._lock:
            self.indice_sface = nuevo_indice
            self.rastreador.reiniciar()

        total_activas_fotos = sum(p.total_fotos for p in activas)
        return len(activas), total_activas_fotos

    def entrenar(
        self,
        callback_estado: Optional[Callable[[str], None]] = None,
        solo_modelo: Optional[str] = None,
    ) -> ResumenEntrenamiento:
        """Entrena únicamente el modelo indicado (o el activo) para mantener actualizaciones rápidas."""
        inicio = time.perf_counter()
        modelo_obj = solo_modelo or self.tipo_modelo

        def notificar(msg: str) -> None:
            if callback_estado:
                callback_estado(msg)

        personas = self.gestor.listar_personas()
        activas = [p for p in personas if p.activo and p.total_fotos > 0]

        if not activas:
            if modelo_obj == "SFace":
                # Conservamos cache de desactivadas para reactivar al instante, pero limpiamos activas
                self._entrenar_sface(personas, notificar)
                self.gestor.guardar_firma_modelo("SFace", self.gestor.firma_dataset_activo())
            else:
                with self._lock:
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

        if modelo_obj == "SFace":
            if self.sface is None:
                return ResumenEntrenamiento(
                    exito=False,
                    mensaje="No se encontró el modelo ONNX de SFace en data/.",
                    personas_activas=0,
                    total_imagenes=0,
                    modelos_entrenados=[],
                    tiempo_seg=round(time.perf_counter() - inicio, 2),
                )
            notificar("Actualizando índice facial SFace...")
            n_act, n_imgs = self._entrenar_sface(personas, notificar)
            self.gestor.guardar_firma_modelo("SFace", self.gestor.firma_dataset_activo())
            duracion = round(time.perf_counter() - inicio, 2)
            return ResumenEntrenamiento(
                exito=True,
                mensaje=f"SFace listo en {duracion:.2f}s · {n_act} activas · {n_imgs} muestras",
                personas_activas=n_act,
                total_imagenes=n_imgs,
                modelos_entrenados=["SFace"],
                tiempo_seg=duracion,
            )

        # Entrenamiento bajo demanda de un solo modelo clásico (LBPH / Eigenfaces / Fisherfaces)
        if modelo_obj == "Fisherfaces" and len(activas) < 2:
            modelo_obj = "SFace" if self.sface is not None else "LBPH"
            with self._lock:
                self.tipo_modelo = modelo_obj
            if modelo_obj == "SFace":
                return self.entrenar(callback_estado=callback_estado, solo_modelo="SFace")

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
                faces_data.append(preprocesar_rostro(img))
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
