from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2 as cv
import numpy as np
import requests
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MANIFIESTO_PATH = DATASET_DIR / "manifiesto_dataset.json"

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
USER_AGENT = "CatastrofesCNNDatasetBuilder/2.0 (Proyecto Academico IA; Python requests)"

MIMES_PERMITIDOS = {"image/jpeg", "image/png", "image/webp"}
MAX_LADO_FINAL = 320
MIN_LADO_ORIGEN = 160
MAX_RELACION_ASPECTO = 2.4
MIN_SATURACION_MEDIA = 16.0
MIN_NITIDEZ_LAPLACIANO = 40.0
UMBRAL_DHASH_HAMMING = 6
FACTOR_SOBREMUESTREO = 1.38

TERMINOS_RUIDO = (
    "map", "diagram", "chart", "logo", "flag", "icon", "graph", "satellite",
    "radar", "locator", "distribution", "sign", "memorial", "monument",
    "plaque", "poster", "stamp", "coin", "seal", "emblem", "coat of arms",
    "cartoon", "drawing", "painting", "engraving", "illustration", "etching",
    "woodcut", "lithograph", "newspaper", "book", "page", "screenshot", "svg",
    "timeline", "seismogram", "epicenter", "intensity", "shakemap", "track",
    "trajectory", "before and after", "collage", "comparison", "schema",
    "blueprint", "portrait", "conference", "meeting", "rescue worker",
    "shelter", "aid", "banner", "infographic", "histori", "sketch",
    "envelope", "cover", "document", "letter", "certificate", "grave",
    "cemetery", "statue", "museum", "exhibit", "model", "toy",
    # Ruido adicional detectado en auditoría visual
    "viirs", "modis", "suomi", "nasa", "aster", "landsat", "sentinel",
    "figure", "fig0", "report", "annual", "declaration", "statistics",
    "1905", "1906", "1914", "1916", "1925", "1942", "1956", "stadium",
    "arena", "sailor", "navy", "helicopter", "kanader", "airplane",
    "aircraft", "monolito", "ripple", "diffraction", "interference",
    "refraction", "absorption", "modélisation", "étude", "victorian",
    "19th century", "depressed", "headache", "back pain", "man ", "woman ",
)
PATRON_RUIDO = re.compile(
    r"(" + "|".join(re.escape(t) for t in TERMINOS_RUIDO) + r")",
    re.IGNORECASE,
)

# Categorías y búsquedas balanceadas; el muestreo es round-robin entre todas ellas
FUENTES_CLASES: Dict[str, Dict[str, Sequence[str]]] = {
    "incendio": {
        "categorias": [
            "Category:Wildfires",
            "Category:Forest fires",
            "Category:Structure fires",
            "Category:House fires",
            "Category:Bushfires",
            "Category:Wildfires in California",
            "Category:Wildfires in Australia",
        ],
        "busquedas": [
            "wildfire flames trees burning",
            "house fire flames smoke",
            "forest fire burning orange flames",
            "building on fire flames",
        ],
        "openverse": [
            "wildfire flames",
            "forest fire burning",
            "house fire flames",
            "bushfire flames",
        ],
    },
    "terremoto": {
        "categorias": [
            "Category:Collapsed buildings from earthquakes",
            "Category:Buildings damaged by earthquakes",
            "Category:Earthquake damage",
            "Category:Earthquake ruins",
            "Category:2010 Haiti earthquake damage",
            "Category:2015 Nepal earthquake damage",
            "Category:2023 Turkey-Syria earthquake damage",
        ],
        "busquedas": [
            "earthquake collapsed building rubble",
            "earthquake damaged building ruins",
            "earthquake destruction debris street",
            "earthquake cracked road damage",
        ],
        "openverse": [
            "earthquake collapsed building",
            "earthquake rubble ruins",
            "earthquake building damage",
        ],
    },
    "tornado": {
        "categorias": [
            "Category:Tornadoes",
            "Category:Tornadoes in the United States",
            "Category:Funnel clouds",
            "Category:Waterspouts",
            "Category:Landspouts",
            "Category:Tornadoes in Oklahoma",
            "Category:Tornadoes in Kansas",
            "Category:Tornadoes in Texas",
            "Category:Tornadoes in Iowa",
            "Category:Tornadoes in Illinois",
            "Category:Supercells",
        ],
        "busquedas": [
            "tornado funnel cloud storm",
            "supercell tornado touching down",
            "tornado vortex sky field",
            "waterspout tornado sea",
            "twister funnel cloud",
            "tornado cloud plains",
            "tornado sky storm",
        ],
        "openverse": [
            "tornado funnel",
            "waterspout tornado",
            "funnel cloud tornado",
            "tornado storm",
            "tornado sky",
            "supercell funnel cloud",
            "twister storm",
            "waterspout sea",
        ],
    },
    "tsunami": {
        "categorias": [
            "Category:Breaking waves",
            "Category:Rogue waves",
            "Category:Overtopping waves",
            "Category:Large waves",
            "Category:Waves",
            "Category:Tsunamis",
        ],
        "busquedas": [
            "giant ocean wave crashing",
            "breaking wave wall water",
            "tsunami wave coast japan",
            "huge wave crashing seawall",
            "ocean wave breaking shore",
            "huge sea wave crashing",
            "storm wave hitting pier",
            "giant wave ocean",
        ],
        "openverse": [
            "breaking wave ocean",
            "giant wave crashing",
            "storm wave seawall",
            "tsunami wave",
            "ocean storm waves",
            "huge waves crashing",
            "sea wave breaking",
            "giant ocean wave",
            "crashing wave coast",
        ],
    },
    "inundacion": {
        "categorias": [
            "Category:Flooded streets",
            "Category:Urban floods",
            "Category:Flooded houses",
            "Category:Flooded cars",
            "Category:Floods",
            "Category:2011 Thailand floods",
            "Category:2021 European floods",
        ],
        "busquedas": [
            "flooded street cars submerged",
            "urban flood houses underwater",
            "river flooding town street",
            "city street flood water",
        ],
        "openverse": [
            "flooded street cars",
            "urban flood houses",
            "flooded road water",
        ],
    },
    "normal": {
        "categorias": [
            "Category:Public parks",
            "Category:Green forests",
            "Category:City streets",
            "Category:Suburban streets",
            "Category:Living rooms",
            "Category:Office interiors",
        ],
        "busquedas": [
            "sunny park green trees",
            "modern city street clear sky",
            "modern living room sofa",
            "office desk laptop interior",
        ],
        "openverse": [
            "sunny city street",
            "green forest trees",
            "modern living room",
            "office desk interior",
        ],
    },
}

EXCLUSION_POR_CLASE: Dict[str, Tuple[str, ...]] = {
    "incendio": ("fireboat", "water cannon", "memorial", "burned area", "scar"),
    "tsunami": (
        "memorial", "warning", "evacuation", "plaque", "marker", "flood",
        "flooded", "flooding", "parking", "surge", "bridge", "aftermath",
        "damage", "debris", "surfer", "surfing", "surfboard", "kayak", "boat",
    ),
    "inundacion": ("tsunami", "wave breaking", "rogue wave"),
    "tornado": ("damage", "aftermath", "debris", "memorial"),
    "terremoto": ("tsunami", "memorial", "ceremony"),
    "normal": (
        "fire", "wildfire", "flood", "tornado", "earthquake", "tsunami",
        "ruins", "collapse", "smoke", "beach", "ocean", "sea", "wave",
        "river", "lake", "rain", "storm", "snow", "water",
    ),
}

OPENVERSE_REQUERIDOS: Dict[str, Tuple[str, ...]] = {
    "incendio": ("fire", "wildfire", "flame", "burning", "blaze", "bushfire"),
    "terremoto": ("earthquake", "rubble", "collapse", "collapsed", "ruins"),
    "tornado": ("tornado", "funnel", "waterspout", "twister"),
    "tsunami": ("wave", "waves", "tsunami", "swell", "seawall"),
    "inundacion": ("flood", "flooded", "flooding", "submerged"),
    "normal": ("street", "park", "forest", "trees", "room", "office", "desk", "city"),
}

OPENVERSE_EXCLUIR: Dict[str, Tuple[str, ...]] = {
    "incendio": ("firework", "bonfire", "candle", "campfire", "grill", "sunset", "dragon"),
    "tornado": ("mall", "toy", "lego", "roller", "coaster", "jet", "fighter", "drink", "cocktail", "cabinet", "damage"),
    "tsunami": ("surfer", "surfing", "surfboard", "kayak", "hair", "sound", "radio", "light", "quantum", "breakers", "solar", "sun", "voyager", "ohio", "rural", "anime", "art", "drawing", "graffiti", "statue", "cake", "tattoo", "shirt", "shoe", "dog"),
    "inundacion": ("tsunami", "wave"),
    "terremoto": ("concert", "stage", "band", "rock"),
    "normal": ("beach", "ocean", "sea", "wave", "river", "flood", "fire", "smoke", "storm", "rain"),
}


def calcular_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> int:
    gris = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    reducida = cv.resize(gris, (hash_size + 1, hash_size), interpolation=cv.INTER_AREA)
    diff = reducida[:, 1:] > reducida[:, :-1]
    valor = 0
    for bit in diff.flatten():
        valor = (valor << 1) | int(bool(bit))
    return valor


def distancia_hamming(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def es_duplicado(h: int, hashes_existentes: Sequence[int]) -> bool:
    for existente in hashes_existentes:
        if distancia_hamming(h, existente) <= UMBRAL_DHASH_HAMMING:
            return True
    return False


def guardar_jpg_utf8(ruta: Path, img_bgr: np.ndarray, calidad: int = 88) -> bool:
    ok, buffer = cv.imencode(".jpg", img_bgr, [int(cv.IMWRITE_JPEG_QUALITY), calidad])
    if not ok:
        return False
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(buffer.tobytes())
    return True


def leer_bgr_utf8(ruta: Path) -> Optional[np.ndarray]:
    if not ruta.exists():
        return None
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    if datos.size == 0:
        return None
    return cv.imdecode(datos, cv.IMREAD_COLOR)


def titulo_valido(titulo: str, clave_clase: str) -> bool:
    nombre = titulo.replace("File:", "").replace("_", " ").lower()
    if nombre.endswith((".svg", ".gif", ".tif", ".tiff", ".pdf", ".djvu", ".ogv", ".webm")):
        return False
    if PATRON_RUIDO.search(nombre):
        return False
    for extra in EXCLUSION_POR_CLASE.get(clave_clase, ()):
        if extra in nombre:
            return False
    return True


def validar_y_normalizar_imagen(raw_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size < 4500:
        return None
    img = cv.imdecode(arr, cv.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return None

    h, w = img.shape[:2]
    if min(h, w) < MIN_LADO_ORIGEN:
        return None
    aspecto = max(w, h) / max(1, min(w, h))
    if aspecto > MAX_RELACION_ASPECTO:
        return None

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    sat_media = float(np.mean(hsv[:, :, 1]))
    desv_luma = float(np.std(hsv[:, :, 2]))
    if sat_media < MIN_SATURACION_MEDIA or desv_luma < 22.0:
        return None

    gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    nitidez = float(cv.Laplacian(gris, cv.CV_64F).var())
    if nitidez < MIN_NITIDEZ_LAPLACIANO:
        return None

    if max(h, w) > MAX_LADO_FINAL:
        escala = MAX_LADO_FINAL / float(max(h, w))
        nw = max(1, int(round(w * escala)))
        nh = max(1, int(round(h * escala)))
        img = cv.resize(img, (nw, nh), interpolation=cv.INTER_AREA)

    return img


def peticion_commons(
    sesion: requests.Session, params: Dict[str, str], reintentos: int = 3
) -> Optional[dict]:
    for intento in range(reintentos):
        try:
            resp = sesion.get(COMMONS_API, params=params, timeout=20)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 502, 503):
                time.sleep(1.5 * (intento + 1))
        except requests.RequestException:
            time.sleep(1.0 * (intento + 1))
    return None


def consultar_candidatos_commons(
    sesion: requests.Session,
    clave_clase: str,
    modo: str,
    termino: str,
    max_candidatos: int = 120,
) -> List[Tuple[str, str]]:
    candidatos: List[Tuple[str, str]] = []
    continuacion: Optional[str] = None

    while len(candidatos) < max_candidatos:
        params: Dict[str, str] = {
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": "512",
        }
        if modo == "categoria":
            params.update({
                "generator": "categorymembers",
                "gcmtitle": termino,
                "gcmtype": "file",
                "gcmlimit": "50",
            })
            if continuacion:
                params["gcmcontinue"] = continuacion
        else:
            params.update({
                "generator": "search",
                "gsrsearch": f"filetype:bitmap {termino}",
                "gsrnamespace": "6",
                "gsrlimit": "50",
            })
            if continuacion:
                params["gsroffset"] = continuacion

        data = peticion_commons(sesion, params)
        if not data or "query" not in data:
            break

        paginas = data["query"].get("pages", {})
        for _, info in paginas.items():
            titulo = info.get("title", "")
            if not titulo_valido(titulo, clave_clase):
                continue
            iinfo = info.get("imageinfo")
            if not iinfo:
                continue
            meta = iinfo[0]
            if meta.get("mime") not in MIMES_PERMITIDOS:
                continue
            w = int(meta.get("width", 0))
            h = int(meta.get("height", 0))
            if min(w, h) < MIN_LADO_ORIGEN:
                continue
            url = meta.get("thumburl") or meta.get("url")
            if url:
                candidatos.append((titulo, url))

        cont = data.get("continue") or {}
        if modo == "categoria":
            continuacion = cont.get("gcmcontinue")
        else:
            val = cont.get("gsroffset")
            continuacion = str(val) if val is not None else None
        if not continuacion:
            break

    return candidatos


def consultar_candidatos_openverse(
    sesion: requests.Session,
    clave_clase: str,
    termino: str,
    max_candidatos: int = 160,
) -> List[Tuple[str, str]]:
    candidatos: List[Tuple[str, str]] = []
    req_words = OPENVERSE_REQUERIDOS.get(clave_clase, ())
    exc_words = OPENVERSE_EXCLUIR.get(clave_clase, ())

    for page in range(1, 14):
        if len(candidatos) >= max_candidatos:
            break
        try:
            resp = sesion.get(
                OPENVERSE_API,
                params={
                    "q": termino,
                    "category": "photograph",
                    "page": page,
                    "page_size": 20,
                },
                timeout=15,
            )
            if resp.status_code != 200:
                break
            resultados = resp.json().get("results", [])
            if not resultados:
                break
            for item in resultados:
                titulo = str(item.get("title") or "").strip()
                tl = titulo.lower()
                if not titulo or not titulo_valido(titulo, clave_clase):
                    continue
                if req_words and not any(w in tl for w in req_words):
                    continue
                if exc_words and any(w in tl for w in exc_words):
                    continue
                w = int(item.get("width") or 0)
                h = int(item.get("height") or 0)
                if w and h and min(w, h) < MIN_LADO_ORIGEN:
                    continue
                url = item.get("thumbnail") or item.get("url")
                if url:
                    candidatos.append((f"ov:{item.get('id', titulo)}", str(url)))
        except requests.RequestException:
            break
    return candidatos


def intercalar_round_robin(listas: Sequence[Sequence[Tuple[str, str]]]) -> List[Tuple[str, str]]:
    """Intercala candidatos por turnos entre todas las fuentes para garantizar diversidad."""
    salida: List[Tuple[str, str]] = []
    max_len = max((len(lst) for lst in listas), default=0)
    for i in range(max_len):
        for lst in listas:
            if i < len(lst):
                salida.append(lst[i])
    return salida


def cargar_estado_existente(hashes_globales: List[int], titulos_vistos: Set[str]) -> Dict[str, int]:
    conteos: Dict[str, int] = {}
    for clase in FUENTES_CLASES:
        carpeta = DATASET_DIR / clase
        carpeta.mkdir(parents=True, exist_ok=True)
        archivos = sorted(carpeta.glob("*.jpg"))
        conteos[clase] = len(archivos)
        for ruta in archivos:
            img = leer_bgr_utf8(ruta)
            if img is not None:
                hashes_globales.append(calcular_dhash(img))
        meta_path = carpeta / "_fuentes.json"
        if meta_path.exists():
            try:
                prev = json.loads(meta_path.read_text(encoding="utf-8"))
                titulos_vistos.update(prev.get("titulos", []))
            except (OSError, json.JSONDecodeError):
                pass
    return conteos


def guardar_titulos_clase(clase: str, titulos: List[str]) -> None:
    meta_path = DATASET_DIR / clase / "_fuentes.json"
    meta_path.write_text(
        json.dumps({"titulos": titulos}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


_THREAD_LOCAL = threading.local()


def _obtener_sesion_hilo() -> requests.Session:
    sesion = getattr(_THREAD_LOCAL, "sesion", None)
    if sesion is None:
        sesion = requests.Session()
        sesion.headers.update({"User-Agent": USER_AGENT})
        _THREAD_LOCAL.sesion = sesion
    return sesion


def descargar_imagen(url: str) -> Optional[bytes]:
    sesion = _obtener_sesion_hilo()
    for intento in range(3):
        try:
            resp = sesion.get(url, timeout=18)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code in (429, 502, 503):
                time.sleep(1.2 * (intento + 1))
            elif resp.status_code in (403, 404):
                return None
        except requests.RequestException:
            time.sleep(0.8 * (intento + 1))
    return None


def purgar_outliers_visuales(por_clase: int) -> Dict[str, int]:
    """Filtra outliers visuales y casi-duplicados usando embeddings MobileNetV2 ImageNet."""
    print("\n=== Depuración visual con embeddings MobileNetV2 (ImageNet) ===", flush=True)
    extractor = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        pooling="avg",
        weights="imagenet",
    )

    clases = sorted(FUENTES_CLASES.keys())
    rutas_por_clase: Dict[str, List[Path]] = {}
    embs_por_clase: Dict[str, np.ndarray] = {}

    for clase in clases:
        carpeta = DATASET_DIR / clase
        archivos = sorted(carpeta.glob("*.jpg"))
        imgs_rgb: List[np.ndarray] = []
        rutas_validas: List[Path] = []
        for ruta in archivos:
            bgr = leer_bgr_utf8(ruta)
            if bgr is None:
                ruta.unlink(missing_ok=True)
                continue
            redim = cv.resize(bgr, (224, 224), interpolation=cv.INTER_AREA)
            imgs_rgb.append(cv.cvtColor(redim, cv.COLOR_BGR2RGB))
            rutas_validas.append(ruta)

        if not imgs_rgb:
            rutas_por_clase[clase] = []
            embs_por_clase[clase] = np.zeros((0, 1280), dtype=np.float32)
            continue

        arr = (np.asarray(imgs_rgb, dtype=np.float32) / 127.5) - 1.0
        vecs = extractor.predict(arr, batch_size=32, verbose=0).astype(np.float32)
        normas = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        vecs = vecs / normas
        rutas_por_clase[clase] = rutas_validas
        embs_por_clase[clase] = vecs

    # Centroides robustos: promedio del 70% más cercano al centroide inicial
    centroides: Dict[str, np.ndarray] = {}
    for clase in clases:
        vecs = embs_por_clase[clase]
        if len(vecs) == 0:
            continue
        c0 = np.mean(vecs, axis=0)
        c0 = c0 / (np.linalg.norm(c0) + 1e-8)
        sims = vecs @ c0
        k_top = max(1, int(round(len(vecs) * 0.70)))
        idx_top = np.argsort(sims)[-k_top:]
        c1 = np.mean(vecs[idx_top], axis=0)
        centroides[clase] = c1 / (np.linalg.norm(c1) + 1e-8)

    conteos_finales: Dict[str, int] = {}
    for clase in clases:
        rutas = rutas_por_clase[clase]
        vecs = embs_por_clase[clase]
        if len(rutas) == 0:
            conteos_finales[clase] = 0
            continue

        c_propio = centroides[clase]
        otros_c = [centroides[o] for o in clases if o != clase and o in centroides]
        sim_propia = vecs @ c_propio
        if otros_c:
            sims_otros = np.max(np.stack([vecs @ co for co in otros_c], axis=1), axis=1)
        else:
            sims_otros = np.zeros_like(sim_propia)

        margenes = sim_propia - sims_otros
        orden = np.argsort(margenes)[::-1]

        # Descartar outliers extremos (margen < -0.06) manteniendo al menos 210 por clase
        candidatos_filtrados = [
            int(idx) for idx in orden if float(margenes[idx]) >= -0.06
        ]
        if len(candidatos_filtrados) < min(210, len(rutas)):
            candidatos_filtrados = [int(idx) for idx in orden[: min(210, len(rutas))]]

        seleccionadas: List[int] = []
        for idx in candidatos_filtrados:
            if len(seleccionadas) >= por_clase:
                break
            vec = vecs[idx]
            if seleccionadas:
                sim_max_interna = float(np.max(vecs[seleccionadas] @ vec))
                if sim_max_interna > 0.94:
                    continue
            seleccionadas.append(int(idx))

        # Si la dedup estricta dejó menos de por_clase, completar con mejor margen restante
        if len(seleccionadas) < min(por_clase, len(candidatos_filtrados)):
            sel_set = set(seleccionadas)
            for idx in candidatos_filtrados:
                if len(seleccionadas) >= por_clase:
                    break
                if int(idx) not in sel_set:
                    seleccionadas.append(int(idx))
                    sel_set.add(int(idx))

        mantener = set(seleccionadas)
        eliminadas = 0
        for i, ruta in enumerate(rutas):
            if i not in mantener:
                ruta.unlink(missing_ok=True)
                eliminadas += 1

        margen_min = float(np.min(margenes[seleccionadas])) if seleccionadas else 0.0
        conteos_finales[clase] = len(seleccionadas)
        print(
            f"  [{clase}] Conservadas: {len(seleccionadas)} | Purgadas: {eliminadas} | Margen min: {margen_min:+.3f}",
            flush=True,
        )

    return conteos_finales


def construir_dataset(por_clase: int = 260, limpiar: bool = False) -> Dict[str, int]:
    if limpiar and DATASET_DIR.exists():
        print("Limpiando dataset previo para reconstrucción curada...", flush=True)
        shutil.rmtree(DATASET_DIR, ignore_errors=True)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    sesion = requests.Session()
    sesion.headers.update({"User-Agent": USER_AGENT})

    meta_objetivo = int(round(por_clase * FACTOR_SOBREMUESTREO))
    hashes_globales: List[int] = []
    titulos_vistos: Set[str] = set()
    conteos = cargar_estado_existente(hashes_globales, titulos_vistos)

    print(
        f"=== Construccion de dataset curado (meta final: {por_clase}/clase, pool previo: {meta_objetivo}/clase) ===",
        flush=True,
    )
    for clase, fuentes in FUENTES_CLASES.items():
        carpeta = DATASET_DIR / clase
        actuales = conteos.get(clase, 0)
        if actuales >= por_clase:
            print(f"[{clase}] Ya tiene {actuales} imagenes limpias (>= {por_clase}), omitiendo.", flush=True)
            continue

        meta_path = carpeta / "_fuentes.json"
        titulos_clase: List[str] = []
        if meta_path.exists():
            try:
                titulos_clase = json.loads(meta_path.read_text(encoding="utf-8")).get("titulos", [])
            except (OSError, json.JSONDecodeError):
                titulos_clase = []

        listas_fuente: List[List[Tuple[str, str]]] = []
        for cat in fuentes["categorias"]:
            listas_fuente.append(consultar_candidatos_commons(sesion, clase, "categoria", cat, 140))
        for query in fuentes["busquedas"]:
            listas_fuente.append(consultar_candidatos_commons(sesion, clase, "busqueda", query, 160))
        for ov_query in fuentes.get("openverse", []):
            listas_fuente.append(consultar_candidatos_openverse(sesion, clase, ov_query, 160))

        vistos_local: Set[str] = set()
        candidatos: List[Tuple[str, str]] = []
        for titulo, url in intercalar_round_robin(listas_fuente):
            if titulo not in titulos_vistos and titulo not in vistos_local:
                vistos_local.add(titulo)
                candidatos.append((titulo, url))

        print(f"[{clase}] Actuales: {actuales} | Candidatos round-robin: {len(candidatos)}", flush=True)
        siguiente_idx = actuales + 1
        descargadas = 0
        tam_lote = 24

        with ThreadPoolExecutor(max_workers=6) as pool:
            for ini in range(0, len(candidatos), tam_lote):
                if conteos[clase] >= meta_objetivo:
                    break
                lote = candidatos[ini : ini + tam_lote]
                futuros = {pool.submit(descargar_imagen, url): (titulo, url) for titulo, url in lote}
                for fut in as_completed(futuros):
                    if conteos[clase] >= meta_objetivo:
                        break
                    titulo, _ = futuros[fut]
                    raw = fut.result()
                    if not raw:
                        continue
                    img = validar_y_normalizar_imagen(raw)
                    if img is None:
                        continue
                    h = calcular_dhash(img)
                    if es_duplicado(h, hashes_globales):
                        continue

                    nombre_archivo = f"{clase}_{siguiente_idx:04d}.jpg"
                    while (carpeta / nombre_archivo).exists():
                        siguiente_idx += 1
                        nombre_archivo = f"{clase}_{siguiente_idx:04d}.jpg"

                    if guardar_jpg_utf8(carpeta / nombre_archivo, img):
                        hashes_globales.append(h)
                        titulos_vistos.add(titulo)
                        titulos_clase.append(titulo)
                        conteos[clase] += 1
                        descargadas += 1
                        siguiente_idx += 1
                        if descargadas % 40 == 0:
                            print(f"  [{clase}] {conteos[clase]}/{meta_objetivo} descargadas...", flush=True)

        guardar_titulos_clase(clase, titulos_clase)
        print(f"[{clase}] Pool descargado: {conteos[clase]} imagenes (+{descargadas} nuevas).", flush=True)

    conteos_finales = purgar_outliers_visuales(por_clase=por_clase)

    total_bytes = sum(
        p.stat().st_size
        for c in FUENTES_CLASES
        for p in (DATASET_DIR / c).glob("*.jpg")
    )
    manifiesto = {
        "generado_utc": datetime.now(timezone.utc).isoformat(),
        "objetivo_por_clase": por_clase,
        "clases": conteos_finales,
        "total_imagenes": sum(conteos_finales.values()),
        "peso_total_mb": round(total_bytes / (1024 * 1024), 2),
    }
    MANIFIESTO_PATH.write_text(
        json.dumps(manifiesto, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== Manifiesto final guardado: {manifiesto['total_imagenes']} imagenes ({manifiesto['peso_total_mb']} MB) ===", flush=True)
    return conteos_finales


def main() -> None:
    parser = argparse.ArgumentParser(description="Constructor y curador de dataset de catastrofes.")
    parser.add_argument("--por-clase", type=int, default=260, help="Numero objetivo de imagenes por clase (default: 260).")
    parser.add_argument("--limpiar", action="store_true", help="Elimina el dataset previo antes de reconstruir.")
    args = parser.parse_args()
    construir_dataset(por_clase=max(50, args.por_clase), limpiar=args.limpiar)


if __name__ == "__main__":
    main()
