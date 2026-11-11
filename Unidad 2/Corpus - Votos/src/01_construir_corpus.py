"""
01_construir_corpus.py
----------------------
Construye un corpus lingüístico y argumentativo estructurado a partir del dataset
crudo `comentarios_no_todos_pueden_votar.csv`.

Entradas:
    - comentarios_no_todos_pueden_votar.csv

Salidas (en `corpus/`):
    - corpus_enriquecido.csv   : Dataset anotado por fila (1,500 registros)
    - corpus_argumentos.jsonl  : Corpus en formato JSON Lines para NLP/auditoría
    - plantillas_canonicas.csv : Las 44 unidades argumentativas deduplicadas
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = BASE_DIR / "comentarios_no_todos_pueden_votar.csv"
CORPUS_DIR = BASE_DIR / "corpus"

# Patrones superficiales de cierre detectados en el análisis exploratorio
SUFFIX_PATTERNS: list[tuple[str, str]] = [
    (r"\.\.\.$", "..."),
    (r"\?\?$", "??"),
    (r"!$", "!"),
    (r"\.$", "."),
    (r"\s+#voto$", "#voto"),
    (r"\s+#encuesta$", "#encuesta"),
    (r"\s+pls$", "pls"),
]

# Stopwords en español conservando negaciones y cuantificadores argumentativos
# ("no", "sin", "ni", "todos", "solo", "sí", "más", "qué", "quién")
STOPWORDS_FUNCIONALES = {
    "a", "al", "algo", "alguien", "ante", "aqui", "aquí", "asi", "así",
    "aun", "aún", "con", "de", "del", "donde", "dónde", "el", "en", "entre",
    "eres", "es", "esa", "ese", "esta", "está", "estas", "este", "esto",
    "hay", "la", "las", "le", "les", "lo", "los", "me", "mi", "mis",
    "o", "para", "pero", "por", "que", "se", "si", "su", "sus", "te",
    "ti", "tu", "tus", "un", "una", "uno", "unos", "y", "ya", "yo",
}

MAPA_POSTURA_DEBATE = {
    "a_favor_restriccion": "restringir_voto",
    "en_contra_restriccion": "abrir_voto",
    "queja": "afectado_critico",
    "explica_regla": "informativo_regla",
    "neutro_pregunta": "consulta_operativa",
}

MAPA_EJE_PLANTILLA = {
    # Seguridad anti-bots
    "sin filtro de voto gana quien tenga más bots": "seguridad_antibots",
    "está bien que no todos puedan votar así evitan bots": "seguridad_antibots",
    "mejor pocos votos reales que mil votos falsos": "seguridad_antibots",
    "si dejan votar a cualquiera manipulan la encuesta": "seguridad_antibots",
    "si eres sospechoso de bot no te dejan votar": "seguridad_antibots",
    # Integridad y reglas generales
    "la restricción de voto protege el resultado": "integridad_y_reglas",
    "limitar el voto es necesario en este foro": "integridad_y_reglas",
    "concuerdo: no todos deben poder votar aquí": "integridad_y_reglas",
    "el reglamento dice: no todos pueden votar": "integridad_y_reglas",
    # Verificación e identidad activa
    "apoyo que solo voten cuentas verificadas": "verificacion_identidad",
    "staff y alumnos verificados sí pueden votar": "verificacion_identidad",
    "solo cuentas verificadas pueden votar": "verificacion_identidad",
    "sin verificación de identidad no hay voto": "verificacion_identidad",
    "hay que tener correo institucional para votar": "verificacion_identidad",
    "solo alumnos activos del semestre pueden votar": "verificacion_identidad",
    # Antigüedad mínima
    "para votar necesitas más de 30 días de antigüedad": "antiguedad_minima",
    "moderación bloquea votos de cuentas recién creadas": "antiguedad_minima",
    "las cuentas nuevas no pueden votar por seguridad": "antiguedad_minima",
    "llevo poco tiempo registrado y no me deja votar": "antiguedad_minima",
    "cuántos días de cuenta necesito para votar": "antiguedad_minima",
    # Legitimidad democrática e inclusión
    "todos los alumnos deberían poder votar": "legitimidad_democratica",
    "excluir gente del voto es antidemocrático": "legitimidad_democratica",
    "la regla de no todos pueden votar discrimina": "legitimidad_democratica",
    "abrir el voto a todos haría más legítima la encuesta": "legitimidad_democratica",
    "quitar la restricción ya": "legitimidad_democratica",
    "si no todos pueden votar para qué preguntan": "legitimidad_democratica",
    "si no todos pueden votar la encuesta no es válida": "legitimidad_democratica",
    "no es justo que no todos puedan votar": "legitimidad_democratica",
    # Pertenencia estudiantil / nuevo ingreso
    "yo pago inscripción y no puedo votar absurdo": "pertenencia_estudiantil",
    "esto silencia a los de nuevo ingreso": "pertenencia_estudiantil",
    "soy alumno y aun asi no puedo emitir voto": "pertenencia_estudiantil",
    # Fricción técnica y opacidad operativa
    "quiero votar y la plataforma me bloquea": "friccion_y_opacidad",
    "me sale error 403 al intentar votar": "friccion_y_opacidad",
    "aparece el mensaje: no tienes permiso para votar": "friccion_y_opacidad",
    "dice que mi cuenta no tiene permiso para votar": "friccion_y_opacidad",
    "intenté votar tres veces y me rechaza": "friccion_y_opacidad",
    "por qué no todos pueden votar en esta encuesta": "friccion_y_opacidad",
    "quién sí puede votar entonces": "friccion_y_opacidad",
    "alguien sabe por qué no todos pueden votar": "friccion_y_opacidad",
    "qué requisitos hay para poder votar": "friccion_y_opacidad",
    "puedo recuperar el permiso de voto": "friccion_y_opacidad",
    "el botón de votar está gris qué significa": "friccion_y_opacidad",
    "dónde veo si mi cuenta puede votar": "friccion_y_opacidad",
    "hay una lista de quiénes sí votan": "friccion_y_opacidad",
}

PLANTILLAS_TEXTO_BLOQUEO = {
    "yo pago inscripción y no puedo votar absurdo",
    "el botón de votar está gris qué significa",
}


def quitar_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def extraer_plantilla_y_ruido(comentario: str) -> tuple[str, str]:
    base = comentario.strip()
    marcadores: list[str] = []
    cambio = True
    while cambio:
        cambio = False
        for patron, nombre in SUFFIX_PATTERNS:
            if re.search(patron, base):
                marcadores.append(nombre)
                base = re.sub(patron, "", base).strip()
                cambio = True
    marcador = " ".join(reversed(marcadores)) if marcadores else "ninguno"
    return base, marcador


def normalizar_texto(texto_base: str) -> str:
    limpio = texto_base.lower()
    limpio = re.sub(r"[^\w\sáéíóúüñ]", " ", limpio)
    return re.sub(r"\s+", " ", limpio).strip()


def tokenizar(texto_limpio: str, filtrar_stopwords: bool = False) -> list[str]:
    tokens = re.findall(r"[a-záéíóúüñ0-9]+", texto_limpio)
    if filtrar_stopwords:
        return [t for t in tokens if t not in STOPWORDS_FUNCIONALES]
    return tokens


def inferir_regla_elegibilidad(puede_votar: int, verificada: int, dias: int) -> tuple[str, str]:
    if puede_votar == 1 and verificada == 1:
        return "verificada_habilitada", "ninguna"
    if puede_votar == 1 and verificada == 0:
        if dias > 30:
            return "veterana_no_verificada_habilitada", "ninguna"
        return "anomalia_1d_no_verificada_habilitada", "habilitado_con_pocos_dias_sin_verificar"
    # puede_votar == 0
    if verificada == 0:
        if dias <= 30:
            return "nueva_no_verificada_bloqueada", "ninguna"
        return "anomalia_gt30d_no_verificada_bloqueada", "bloqueado_con_mas_de_30_dias"
    return "anomalia_verificada_bloqueada", "verificada_sin_permiso"


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    with RAW_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        filas_crudas = list(csv.DictReader(f))

    # Primer conteo por plantilla base para asignar ID estable y frecuencia
    conteo_plantillas: Counter[str] = Counter()
    meta_plantillas: dict[str, tuple[str, str]] = {}
    registros_intermedios = []

    for r in filas_crudas:
        plantilla, marcador = extraer_plantilla_y_ruido(r["comentario"])
        conteo_plantillas[plantilla] += 1
        meta_plantillas[plantilla] = (r["categoria"], r["sentimiento"])
        registros_intermedios.append((r, plantilla, marcador))

    # Ordenar plantillas por frecuencia descendente y alfabéticamente para asignar P01..P44
    plantillas_ordenadas = sorted(
        conteo_plantillas.items(), key=lambda x: (-x[1], x[0])
    )
    mapa_id_plantilla = {
        plantilla: f"P{idx:02d}" for idx, (plantilla, _) in enumerate(plantillas_ordenadas, start=1)
    }

    filas_enriquecidas = []
    docs_jsonl = []
    stats_plantilla: dict[str, dict] = defaultdict(lambda: {
        "frecuencia": 0,
        "puede_votar_1": 0,
        "puede_votar_0": 0,
        "verificada_1": 0,
        "votos": Counter(),
        "dias": [],
    })

    for r, plantilla, marcador in registros_intermedios:
        id_reg = int(r["id"])
        puede_votar = int(r["puede_votar"])
        verificada = int(r["cuenta_verificada"])
        dias = int(r["dias_cuenta"])
        categoria = r["categoria"]
        sentimiento = r["sentimiento"]
        voto = r["voto"]

        if plantilla not in MAPA_EJE_PLANTILLA:
            raise ValueError(f"Plantilla no mapeada en taxonomía: {plantilla!r}")

        texto_limpio = normalizar_texto(plantilla)
        texto_ascii = quitar_tildes(texto_limpio)
        tokens_totales = tokenizar(texto_limpio, filtrar_stopwords=False)
        tokens_contenido = tokenizar(texto_limpio, filtrar_stopwords=True)

        id_plantilla = mapa_id_plantilla[plantilla]
        postura_debate = MAPA_POSTURA_DEBATE[categoria]
        eje_argumentativo = MAPA_EJE_PLANTILLA[plantilla]
        regla_elegibilidad, anomalia_regla = inferir_regla_elegibilidad(
            puede_votar, verificada, dias
        )
        contradiccion_texto_permiso = int(
            puede_votar == 1 and plantilla in PLANTILLAS_TEXTO_BLOQUEO
        )
        voto_efectivo = int(voto in {"a_favor_de_restringir", "abrir_voto_a_todos"})

        fila_out = {
            "id": id_reg,
            "usuario": r["usuario"],
            "comentario_original": r["comentario"],
            "plantilla_id": id_plantilla,
            "plantilla_base": plantilla,
            "marcador_superficial": marcador,
            "texto_limpio": texto_limpio,
            "texto_ascii": texto_ascii,
            "tokens_totales": " ".join(tokens_totales),
            "tokens_contenido": " ".join(tokens_contenido),
            "num_palabras": len(tokens_totales),
            "categoria": categoria,
            "sentimiento": sentimiento,
            "postura_debate": postura_debate,
            "eje_argumentativo": eje_argumentativo,
            "puede_votar": puede_votar,
            "cuenta_verificada": verificada,
            "dias_cuenta": dias,
            "voto": voto,
            "voto_efectivo": voto_efectivo,
            "regla_elegibilidad": regla_elegibilidad,
            "anomalia_regla": anomalia_regla,
            "contradiccion_texto_permiso": contradiccion_texto_permiso,
        }
        filas_enriquecidas.append(fila_out)

        docs_jsonl.append({
            "id": id_reg,
            "usuario": r["usuario"],
            "texto": {
                "original": r["comentario"],
                "plantilla_id": id_plantilla,
                "plantilla_base": plantilla,
                "marcador_superficial": marcador,
                "limpio": texto_limpio,
                "ascii": texto_ascii,
                "tokens": tokens_totales,
                "tokens_contenido": tokens_contenido,
                "num_palabras": len(tokens_totales),
            },
            "anotacion_argumentativa": {
                "categoria": categoria,
                "sentimiento": sentimiento,
                "postura_debate": postura_debate,
                "eje_argumentativo": eje_argumentativo,
            },
            "perfil_votante": {
                "puede_votar": puede_votar,
                "cuenta_verificada": verificada,
                "dias_cuenta": dias,
                "voto": voto,
                "voto_efectivo": bool(voto_efectivo),
                "regla_elegibilidad": regla_elegibilidad,
            },
            "auditoria": {
                "anomalia_regla": anomalia_regla,
                "contradiccion_texto_permiso": bool(contradiccion_texto_permiso),
            },
        })

        st = stats_plantilla[plantilla]
        st["frecuencia"] += 1
        st["puede_votar_1"] += int(puede_votar == 1)
        st["puede_votar_0"] += int(puede_votar == 0)
        st["verificada_1"] += int(verificada == 1)
        st["votos"][voto] += 1
        st["dias"].append(dias)

    # 1. Exportar corpus_enriquecido.csv
    csv_out_path = CORPUS_DIR / "corpus_enriquecido.csv"
    fieldnames = list(filas_enriquecidas[0].keys())
    with csv_out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filas_enriquecidas)

    # 2. Exportar corpus_argumentos.jsonl
    jsonl_out_path = CORPUS_DIR / "corpus_argumentos.jsonl"
    with jsonl_out_path.open("w", encoding="utf-8") as f:
        for doc in docs_jsonl:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # 3. Exportar plantillas_canonicas.csv
    plantillas_out_path = CORPUS_DIR / "plantillas_canonicas.csv"
    filas_plantillas = []
    for plantilla, freq in plantillas_ordenadas:
        cat, sent = meta_plantillas[plantilla]
        st = stats_plantilla[plantilla]
        dias_ord = sorted(st["dias"])
        mid = len(dias_ord) // 2
        mediana_dias = (
            dias_ord[mid]
            if len(dias_ord) % 2 == 1
            else (dias_ord[mid - 1] + dias_ord[mid]) / 2
        )
        filas_plantillas.append({
            "plantilla_id": mapa_id_plantilla[plantilla],
            "plantilla_base": plantilla,
            "categoria": cat,
            "sentimiento": sent,
            "postura_debate": MAPA_POSTURA_DEBATE[cat],
            "eje_argumentativo": MAPA_EJE_PLANTILLA[plantilla],
            "frecuencia": freq,
            "porcentaje_corpus": round(freq / len(filas_crudas) * 100, 2),
            "puede_votar_1": st["puede_votar_1"],
            "puede_votar_0": st["puede_votar_0"],
            "verificada_1": st["verificada_1"],
            "mediana_dias_cuenta": round(mediana_dias, 1),
            "voto_a_favor_de_restringir": st["votos"]["a_favor_de_restringir"],
            "voto_abrir_voto_a_todos": st["votos"]["abrir_voto_a_todos"],
            "voto_abstencion": st["votos"]["abstencion"],
            "voto_sin_permiso": st["votos"]["sin_permiso"],
        })

    with plantillas_out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas_plantillas[0].keys()))
        writer.writeheader()
        writer.writerows(filas_plantillas)

    print(f"[OK] Corpus construido: {len(filas_enriquecidas)} documentos, {len(filas_plantillas)} plantillas canónicas.")
    print(f"     -> {csv_out_path}")
    print(f"     -> {jsonl_out_path}")
    print(f"     -> {plantillas_out_path}")


if __name__ == "__main__":
    main()
