"""
01_construir_corpus.py
----------------------
Construye y enriquece el corpus de debate sobre el cometa interestelar 3I/ATLAS
(C/2025 N1), descubierto el 1 de julio de 2025 por la estación ATLAS en Río Hurtado, Chile,
comparando noticias verificadas/verdaderas frente a noticias falsas y desinformación.

Entradas:
    - noticias_3i_atlas.csv

Salidas (en `corpus/`):
    - corpus_enriquecido.csv   : 192 noticias anotadas con normalización y rasgos retóricos
    - corpus_atlas.jsonl       : Corpus estructurado en JSON Lines para PLN/auditoría
    - taxonomia_narrativas.csv : Resumen por los 24 casos narrativos (C01..C24) y 6 ejes
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = BASE_DIR / "noticias_3i_atlas.csv"
CORPUS_DIR = BASE_DIR / "corpus"

# Stopwords funcionales en español: preservamos negaciones ("no", "ni", "sin",
# "nunca", "jamás", "cero", "ninguna", "falso") por su valor crítico en fact-checking.
STOPWORDS_FUNCIONALES = {
    "a", "al", "algo", "alguien", "ante", "aqui", "aquí", "asi", "así",
    "aun", "aún", "bajo", "cabe", "como", "con", "contra", "cual", "cuando",
    "de", "del", "donde", "dónde", "el", "ella", "ellas", "ellos", "en",
    "entre", "era", "eran", "eres", "es", "esa", "esas", "ese", "eses", "eso",
    "esos", "esta", "está", "estaba", "estan", "están", "estas", "este",
    "esto", "estos", "fue", "fueron", "ha", "han", "hasta", "hay", "la",
    "las", "le", "les", "lo", "los", "mas", "más", "me", "mi", "mis", "muy",
    "o", "os", "otra", "otras", "otro", "otros", "para", "pero", "por",
    "porque", "que", "qué", "quien", "quién", "se", "sea", "ser", "si", "sí",
    "sido", "sobre", "son", "su", "sus", "tal", "tan", "te", "ti", "tiene",
    "tienen", "toda", "todas", "todo", "todos", "tras", "tu", "tus", "un",
    "una", "uno", "unos", "unas", "y", "ya", "yo",
}

ACRONIMOS_CIENTIFICOS = {
    "NASA", "ESA", "IAWN", "JWST", "MAVEN", "SOHO", "SETI", "ATLAS", "ONU",
    "ADN", "OH", "CO2", "H2O", "CH4", "CO", "UA", "IA", "HD", "CGI", "GPS",
    "ISS", "MRO", "VLT", "ZTF", "MPC", "JPL", "GBT", "ATA", "FITS", "PDS",
    "MAST", "DOI", "OCR", "UAI", "UVES", "TGO", "CASSIS", "NIRSPEC", "SPHEREX",
    "WISPR", "DART", "UNAM", "MIT", "ESO", "NOIRLAB", "NSF", "SARAO", "EE",
    "UU", "UV", "IR", "N1", "WOW", "12C", "13C", "MX", "ES",
}

PATRON_31_VARIANTE = re.compile(r"\b31\s*/\s*atlas\b|\b31\s+atlas\b|\batlas[-\s]?31\b", re.IGNORECASE)
PATRON_3I_VARIANTE = re.compile(r"\b3i\s*/\s*atlas\b", re.IGNORECASE)
PATRON_DATO_CUANTITATIVO = re.compile(
    r"\b\d+(?:[\.,]\d+)?\s*(?:ua|unidades\s+astron[oó]micas|km/s|ghz|mhz|millones\s+de\s+k(?:m|il[oó]metros)|mil\s+millones|cientos\s+de\s+millones)\b",
    re.IGNORECASE,
)

MARCADORES_CLICKBAIT = [
    "urgente", "exclusiva", "alerta mundial", "prohibida", "prohibido",
    "ocultando", "oculta", "oculto", "ocultó", "ocultar", "censura", "censurando",
    "censurada", "filtracion", "filtración", "filtran", "filtro", "filtró",
    "pasalo", "pásalo", "borren", "secreto", "secreta", "secretos",
    "clandestinamente", "nodriza", "extincion", "extinción", "bunkeres",
    "búnkeres", "aterriza", "profecia", "profecía", "misteriosamente",
    "despierta", "ultima hora", "última hora", "no quisieron", "impresionante",
    "escalofriante", "modo sigilo", "armada", "hostil", "apagon global", "apagón global",
]

MARCADORES_EVIDENCIA = [
    "ua", "unidades astronomicas", "unidades astronómicas", "km/s", "ghz", "mhz",
    "espectroscopia", "espectroscopía", "espectrografo", "espectrógrafo",
    "hidroxilo", "sublimacion", "sublimación", "excentricidad", "perihelio",
    "desgasificacion", "desgasificación", "hiperbolica", "hiperbólica",
    "astrometria", "astrometría", "astrometricas", "astrométricas", "precovery",
    "isotopica", "isotópica", "deuterio", "efemerides", "efemérides",
    "difraccion", "difracción", "resolucion angular", "resolución angular",
    "fotodisociacion", "fotodisociación", "tecnofirma", "tecnofirmas", "fits",
]

MARCADORES_REFUTACION = [
    "falso", "desmiente", "desmienten", "desmentido", "desmentidas",
    "enganoso", "engañoso", "bulo", "bulos", "sin evidencia", "carece",
    "ninguna", "cero detecciones", "cero senales", "cero señales", "no existe",
    "sacado de contexto", "sacada de contexto", "sacados de contexto",
    "deepfake", "clonacion", "clonación", "suplantacion", "suplantación",
    "sintesis", "síntesis", "no es cierto", "apocrifo", "apócrifo", "apocrifos", "apócrifos",
]

MAPA_EJES_LEIBLE = {
    "naturaleza_y_quimica": "Naturaleza cometaria vs. nave artificial",
    "orbita_impacto_y_seguridad": "Órbita segura (1.8 UA) vs. impacto y apagón",
    "transparencia_e_imagenes": "Campaña multi-sonda vs. censura y montajes IA",
    "ciencia_seti_vs_deepfakes": "Escaneo SETI nulo vs. deepfakes y tergiversación",
    "descubrimiento_nomenclatura_3I_vs_31": "Descubrimiento en Chile (3I/ATLAS) vs. mito '31/ATLAS'",
    "verificacion_y_retorica_mediatica": "Fact-checking contextual vs. retórica viral/seudotécnica",
}


def quitar_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalizar_texto(texto_bruto: str) -> str:
    # Preservar la distinción crítica entre 3I/ATLAS y 31/ATLAS como tokens atómicos
    t = texto_bruto.lower()
    t = re.sub(r"\b3i\s*/\s*atlas\b", " 3i_atlas ", t)
    t = re.sub(r"\b31\s*/\s*atlas\b|\b31\s+atlas\b|\batlas[-\s]?31\b", " 31_atlas ", t)
    t = re.sub(r"\bc\s*/\s*2025\s+n1\b", " c_2025_n1 ", t)
    t = re.sub(r"\bd\s*/\s*h\b", " razon_dh ", t)
    t = re.sub(r"\bkm\s*/\s*s\b", " km_s ", t)
    t = re.sub(r"[^\w\sáéíóúüñ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenizar(texto_limpio: str, filtrar_stopwords: bool = False) -> list[str]:
    tokens = re.findall(r"[a-záéíóúüñ0-9_]+", texto_limpio)
    if filtrar_stopwords:
        return [tok for tok in tokens if tok not in STOPWORDS_FUNCIONALES]
    return tokens


def contar_frases(texto_lower: str, texto_ascii: str, vocabulario: list[str]) -> list[str]:
    encontrados = []
    visto = set()
    for frase in vocabulario:
        f_asc = quitar_tildes(frase)
        patron = r"\b" + re.escape(f_asc) + r"\b"
        if re.search(patron, texto_ascii) or re.search(r"\b" + re.escape(frase) + r"\b", texto_lower):
            canon = f_asc
            if canon not in visto:
                visto.add(canon)
                encontrados.append(frase)
    return encontrados


def contar_mayusculas_enfaticas(texto_bruto: str) -> list[str]:
    palabras = re.findall(r"\b[A-ZÁÉÍÓÚÜÑ]{3,}[A-ZÁÉÍÓÚÜÑ0-9]*\b", texto_bruto)
    return [p for p in palabras if p.upper() not in ACRONIMOS_CIENTIFICOS]


def detectar_variante_nombre(texto_bruto: str) -> tuple[int, int, str]:
    usa_3i = int(bool(PATRON_3I_VARIANTE.search(texto_bruto)))
    usa_31 = int(bool(PATRON_31_VARIANTE.search(texto_bruto)))
    if usa_3i and usa_31:
        etiqueta = "ambas_3I_y_31"
    elif usa_31:
        etiqueta = "solo_31"
    elif usa_3i:
        etiqueta = "solo_3I"
    else:
        etiqueta = "solo_referencia_generica"
    return usa_3i, usa_31, etiqueta


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    with RAW_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))

    enriquecidas = []
    docs_jsonl = []
    stats_caso: dict[str, dict] = defaultdict(lambda: {
        "n": 0,
        "veracidad": "",
        "eje_debate": "",
        "eje_legible": "",
        "subtipo_narrativa": "",
        "usa_31": 0,
        "usa_3i": 0,
        "clickbait_sum": 0,
        "evidencia_sum": 0,
        "refutacion_sum": 0,
        "cuantitativo_sum": 0,
        "exclamaciones_sum": 0,
        "formatos": Counter(),
    })

    for r in filas:
        id_doc = int(r["id"])
        titulo = r["titulo"].strip()
        texto = r["texto"].strip()
        completo = f"{titulo}. {texto}"
        completo_lower = completo.lower()
        limpio = normalizar_texto(completo)
        ascii_norm = quitar_tildes(limpio)

        tokens_tot = tokenizar(limpio, filtrar_stopwords=False)
        tokens_cont = tokenizar(limpio, filtrar_stopwords=True)

        usa_3i, usa_31, var_nombre = detectar_variante_nombre(completo)
        exclamaciones = completo.count("!") + completo.count("¡")
        interrogaciones = completo.count("?") + completo.count("¿")
        mayus_enf = contar_mayusculas_enfaticas(completo)

        clickbait_hits = contar_frases(completo_lower, ascii_norm, MARCADORES_CLICKBAIT)
        evidencia_hits = contar_frases(completo_lower, ascii_norm, MARCADORES_EVIDENCIA)
        refutacion_hits = contar_frases(completo_lower, ascii_norm, MARCADORES_REFUTACION)
        tiene_dato_cuant = int(bool(PATRON_DATO_CUANTITATIVO.search(completo)))

        citas_bulo_en_verdadera = int(r["veracidad"] == "verdadera" and len(clickbait_hits) > 0)
        bulo_sobrio_sin_alarma = int(
            r["veracidad"] == "falsa" and exclamaciones == 0 and len(mayus_enf) == 0
        )

        eje = r["eje_debate"]
        eje_leg = MAPA_EJES_LEIBLE[eje]

        fila_out = {
            "id": id_doc,
            "fecha": r["fecha"],
            "veracidad": r["veracidad"],
            "es_falsa": int(r["veracidad"] == "falsa"),
            "eje_debate": eje,
            "eje_legible": eje_leg,
            "caso_id": r["caso_id"],
            "subtipo_narrativa": r["subtipo_narrativa"],
            "formato": r["formato"],
            "fuente_referencia": r["fuente_referencia"],
            "origen_registro": r["origen_registro"],
            "titulo": titulo,
            "texto": texto,
            "texto_completo": completo,
            "evidencia_verificacion": r["evidencia_verificacion"],
            "texto_limpio": limpio,
            "texto_ascii": ascii_norm,
            "tokens_totales": " ".join(tokens_tot),
            "tokens_contenido": " ".join(tokens_cont),
            "num_palabras": len(tokens_tot),
            "num_caracteres": len(completo),
            "usa_variante_3i": usa_3i,
            "usa_variante_31": usa_31,
            "nomenclatura_detectada": var_nombre,
            "num_exclamaciones": exclamaciones,
            "num_interrogaciones": interrogaciones,
            "num_mayusculas_enfaticas": len(mayus_enf),
            "num_marcadores_clickbait": len(clickbait_hits),
            "num_marcadores_evidencia": len(evidencia_hits),
            "num_marcadores_refutacion": len(refutacion_hits),
            "contiene_dato_cuantitativo": tiene_dato_cuant,
            "citas_bulo_en_verdadera": citas_bulo_en_verdadera,
            "bulo_sobrio_sin_alarma": bulo_sobrio_sin_alarma,
            "lista_clickbait": "|".join(clickbait_hits) if clickbait_hits else "ninguno",
            "lista_evidencia": "|".join(evidencia_hits) if evidencia_hits else "ninguno",
            "lista_refutacion": "|".join(refutacion_hits) if refutacion_hits else "ninguno",
        }
        enriquecidas.append(fila_out)

        docs_jsonl.append({
            "id": id_doc,
            "fecha": r["fecha"],
            "etiqueta": {
                "veracidad": r["veracidad"],
                "eje_debate": eje,
                "eje_legible": eje_leg,
                "caso_id": r["caso_id"],
                "subtipo_narrativa": r["subtipo_narrativa"],
            },
            "procedencia": {
                "formato": r["formato"],
                "fuente_referencia": r["fuente_referencia"],
                "origen_registro": r["origen_registro"],
            },
            "contenido": {
                "titulo": titulo,
                "texto": texto,
                "limpio": limpio,
                "ascii": ascii_norm,
                "tokens": tokens_tot,
                "tokens_contenido": tokens_cont,
                "num_palabras": len(tokens_tot),
                "evidencia_verificacion": r["evidencia_verificacion"],
            },
            "rasgos_retoricos": {
                "nomenclatura_detectada": var_nombre,
                "usa_variante_3i": bool(usa_3i),
                "usa_variante_31": bool(usa_31),
                "num_exclamaciones": exclamaciones,
                "num_interrogaciones": interrogaciones,
                "mayusculas_enfaticas": mayus_enf,
                "marcadores_clickbait": clickbait_hits,
                "marcadores_evidencia": evidencia_hits,
                "marcadores_refutacion": refutacion_hits,
                "contiene_dato_cuantitativo": bool(tiene_dato_cuant),
                "citas_bulo_en_verdadera": bool(citas_bulo_en_verdadera),
                "bulo_sobrio_sin_alarma": bool(bulo_sobrio_sin_alarma),
            },
        })

        st = stats_caso[r["caso_id"]]
        st["n"] += 1
        st["veracidad"] = r["veracidad"]
        st["eje_debate"] = eje
        st["eje_legible"] = eje_leg
        st["subtipo_narrativa"] = r["subtipo_narrativa"]
        st["usa_31"] += usa_31
        st["usa_3i"] += usa_3i
        st["clickbait_sum"] += len(clickbait_hits)
        st["evidencia_sum"] += len(evidencia_hits)
        st["refutacion_sum"] += len(refutacion_hits)
        st["cuantitativo_sum"] += tiene_dato_cuant
        st["exclamaciones_sum"] += exclamaciones
        st["formatos"][r["formato"]] += 1

    # 1. Guardar corpus_enriquecido.csv
    csv_out = CORPUS_DIR / "corpus_enriquecido.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(enriquecidas[0].keys()))
        writer.writeheader()
        writer.writerows(enriquecidas)

    # 2. Guardar corpus_atlas.jsonl
    jsonl_out = CORPUS_DIR / "corpus_atlas.jsonl"
    with jsonl_out.open("w", encoding="utf-8") as f:
        for doc in docs_jsonl:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # 3. Guardar taxonomia_narrativas.csv
    tax_rows = []
    for caso_id in sorted(stats_caso.keys()):
        st = stats_caso[caso_id]
        n = st["n"]
        tax_rows.append({
            "caso_id": caso_id,
            "veracidad": st["veracidad"],
            "eje_debate": st["eje_debate"],
            "eje_legible": st["eje_legible"],
            "subtipo_narrativa": st["subtipo_narrativa"],
            "num_documentos": n,
            "pct_usa_variante_31": round(st["usa_31"] / n * 100, 1),
            "pct_usa_variante_3i": round(st["usa_3i"] / n * 100, 1),
            "media_clickbait": round(st["clickbait_sum"] / n, 2),
            "media_evidencia": round(st["evidencia_sum"] / n, 2),
            "media_refutacion": round(st["refutacion_sum"] / n, 2),
            "pct_dato_cuantitativo": round(st["cuantitativo_sum"] / n * 100, 1),
            "media_exclamaciones": round(st["exclamaciones_sum"] / n, 2),
            "formato_predominante": st["formatos"].most_common(1)[0][0],
        })

    tax_out = CORPUS_DIR / "taxonomia_narrativas.csv"
    with tax_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tax_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tax_rows)

    print(f"[OK] Corpus construido: {len(enriquecidas)} documentos únicos en {len(tax_rows)} casos narrativos.")
    print(f"     -> {csv_out}")
    print(f"     -> {jsonl_out}")
    print(f"     -> {tax_out}")


if __name__ == "__main__":
    main()
