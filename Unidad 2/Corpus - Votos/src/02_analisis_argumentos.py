"""
02_analisis_argumentos.py
-------------------------
Calcula métricas léxicas (vocabulario, n-gramas, TF-IDF, concordancias KWIC),
cruces estadísticos del debate "¿Quién debe votar?" y genera gráficas vectoriales
SVG listas para presentación y documentación.

Entradas:
    - corpus/corpus_enriquecido.csv
    - corpus/plantillas_canonicas.csv

Salidas:
    - corpus/diccionario_lexico.json
    - presentacion/graficas/*.svg
"""

from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_CSV = BASE_DIR / "corpus" / "corpus_enriquecido.csv"
PLANTILLAS_CSV = BASE_DIR / "corpus" / "plantillas_canonicas.csv"
JSON_OUT = BASE_DIR / "corpus" / "diccionario_lexico.json"
GRAFICAS_DIR = BASE_DIR / "presentacion" / "graficas"

PALABRAS_PIVOTE_KWIC = [
    "bots",
    "verificadas",
    "todos",
    "permiso",
    "discrimina",
    "inscripción",
    "antigüedad",
    "seguridad",
    "legítima",
    "error",
]


def extraer_ngramas(series_tokens: pd.Series, n: int, top_k: int = 15) -> list[dict]:
    conteo: Counter[str] = Counter()
    for fila in series_tokens.fillna(""):
        toks = fila.split()
        if len(toks) >= n:
            for i in range(len(toks) - n + 1):
                conteo[" ".join(toks[i : i + n])] += 1
    return [{"ngrama": k, "frecuencia": int(v)} for k, v in conteo.most_common(top_k)]


def calcular_tfidf_por_grupo(
    df: pd.DataFrame, col_grupo: str, col_texto: str = "tokens_contenido", top_k: int = 8
) -> dict[str, list[dict]]:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3)
    matriz = vec.fit_transform(df[col_texto].fillna(""))
    terminos = np.array(vec.get_feature_names_out())
    resultado: dict[str, list[dict]] = {}
    for grupo in sorted(df[col_grupo].unique()):
        mascara = (df[col_grupo] == grupo).values
        promedios = np.asarray(matriz[mascara].mean(axis=0)).ravel()
        indices = promedios.argsort()[::-1][:top_k]
        resultado[grupo] = [
            {"termino": str(terminos[i]), "tfidf_medio": round(float(promedios[i]), 4)}
            for i in indices
            if promedios[i] > 0
        ]
    return resultado


def construir_kwic(df: pd.DataFrame, pivotes: list[str], limite_por_palabra: int = 5) -> dict[str, list[dict]]:
    kwic: dict[str, list[dict]] = {}
    for palabra in pivotes:
        coincidencias = []
        vistos = set()
        for _, row in df.iterrows():
            toks = str(row["tokens_totales"]).split()
            if palabra in toks:
                plantilla = row["plantilla_base"]
                if plantilla in vistos:
                    continue
                vistos.add(plantilla)
                idx = toks.index(palabra)
                izq = " ".join(toks[:idx])
                der = " ".join(toks[idx + 1 :])
                coincidencias.append({
                    "plantilla_id": row["plantilla_id"],
                    "izquierda": izq,
                    "pivote": palabra,
                    "derecha": der,
                    "categoria": row["categoria"],
                    "eje": row["eje_argumentativo"],
                    "ejemplo_original": row["comentario_original"],
                })
                if len(coincidencias) >= limite_por_palabra:
                    break
        kwic[palabra] = coincidencias
    return kwic


def svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{html.escape(title)}">',
        "<style>",
        "  .bg { fill: #0f172a; }",
        "  .card { fill: #1e293b; stroke: #334155; stroke-width: 1; }",
        "  .title { font: 700 20px 'Segoe UI', system-ui, sans-serif; fill: #f8fafc; }",
        "  .subtitle { font: 400 13px 'Segoe UI', system-ui, sans-serif; fill: #94a3b8; }",
        "  .label { font: 600 13px 'Segoe UI', system-ui, sans-serif; fill: #e2e8f0; }",
        "  .muted { font: 400 12px 'Segoe UI', system-ui, sans-serif; fill: #94a3b8; }",
        "  .val { font: 700 12px 'Segoe UI', system-ui, sans-serif; fill: #f8fafc; }",
        "  .axis { stroke: #475569; stroke-width: 1; }",
        "  .grid { stroke: #334155; stroke-width: 1; stroke-dasharray: 3 3; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="12" />',
        f'<text class="title" x="32" y="40">{html.escape(title)}</text>',
        f'<text class="subtitle" x="32" y="62">{html.escape(subtitle)}</text>',
    ]


def generar_svg_paradoja(df: pd.DataFrame) -> None:
    width, height = 980, 450
    lines = svg_header(
        width,
        height,
        "Paradoja del Corpus: Discurso Comunitario vs. Resultado en Urna",
        "Por sesgo de exclusión (53.6% sin permiso), la postura minoritaria en comentarios gana la votación efectiva.",
    )

    total = len(df)
    discurso = {
        "Negativo (contra + queja)": int((df["sentimiento"] == "negativo").sum()),
        "Neutro (regla + duda)": int((df["sentimiento"] == "neutro").sum()),
        "Positivo (restringir)": int((df["sentimiento"] == "positivo").sum()),
    }
    voto_total = {
        "Sin permiso": int((df["voto"] == "sin_permiso").sum()),
        "Abstención": int((df["voto"] == "abstencion").sum()),
        "Abrir voto": int((df["voto"] == "abrir_voto_a_todos").sum()),
        "Restringir": int((df["voto"] == "a_favor_de_restringir").sum()),
    }
    efectivos = int((df["voto_efectivo"] == 1).sum())
    voto_eff = {
        "A favor de restringir": int((df["voto"] == "a_favor_de_restringir").sum()),
        "Abrir voto a todos": int((df["voto"] == "abrir_voto_a_todos").sum()),
    }

    colores = {
        "Negativo (contra + queja)": "#ef4444",
        "Neutro (regla + duda)": "#64748b",
        "Positivo (restringir)": "#22c55e",
        "Sin permiso": "#f59e0b",
        "Abstención": "#475569",
        "Abrir voto": "#ef4444",
        "Restringir": "#22c55e",
        "A favor de restringir": "#22c55e",
        "Abrir voto a todos": "#ef4444",
    }

    paneles = [
        ("1. Opinión en Comentarios (N = 1,500)", discurso, total, 94),
        ("2. Registro en Urna Total (N = 1,500)", voto_total, total, 206),
        ("3. Voto Efectivo sin Abstención (n = 439)", voto_eff, efectivos, 318),
    ]

    bar_x = 32
    bar_w = 916
    bar_h = 38

    for titulo_panel, datos, denom, y in paneles:
        lines.append(f'<text class="label" x="{bar_x}" y="{y}">{html.escape(titulo_panel)}</text>')
        curr_x = float(bar_x)
        seg_y = y + 12
        legend_x = bar_x
        legend_y = seg_y + bar_h + 20
        step_legend = 310 if len(datos) <= 3 else 232
        for etiqueta, val in datos.items():
            pct = val / denom * 100
            w = bar_w * (val / denom)
            color = colores[etiqueta]
            lines.append(
                f'<rect x="{curr_x:.1f}" y="{seg_y}" width="{max(w, 1):.1f}" height="{bar_h}" fill="{color}" />'
            )
            if w > 72:
                lines.append(
                    f'<text class="val" x="{curr_x + w / 2:.1f}" y="{seg_y + 24}" text-anchor="middle">{pct:.1f}%</text>'
                )
            curr_x += w
            lines.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="11" height="11" rx="2" fill="{color}" />')
            txt = f"{etiqueta}: {val} ({pct:.1f}%)"
            lines.append(f'<text class="muted" x="{legend_x + 16}" y="{legend_y}">{html.escape(txt)}</text>')
            legend_x += step_legend

    lines.append(
        '<text class="muted" x="32" y="426">Fuente: comentarios_no_todos_pueden_votar.csv (N=1,500) | Elaboración: Corpus - Votos</text>'
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "01_paradoja_discurso_vs_urna.svg").write_text("\n".join(lines), encoding="utf-8")


def generar_svg_ejes_por_permiso(df: pd.DataFrame) -> None:
    width, height = 980, 480
    lines = svg_header(
        width,
        height,
        "Ejes Argumentativos según Permiso de Voto (puede_votar)",
        "Distribución de los 1,500 comentarios por eje temático: los ejes críticos se concentran en cuentas bloqueadas.",
    )

    etiquetas_eje = {
        "friccion_y_opacidad": "Fricción técnica y opacidad",
        "legitimidad_democratica": "Legitimidad democrática e inclusión",
        "verificacion_identidad": "Verificación e identidad activa",
        "seguridad_antibots": "Seguridad anti-bots",
        "antiguedad_minima": "Antigüedad mínima (>30 días)",
        "integridad_y_reglas": "Integridad y reglas del foro",
        "pertenencia_estudiantil": "Pertenencia estudiantil / nuevo ingreso",
    }

    ct = pd.crosstab(df["eje_argumentativo"], df["puede_votar"])
    ct["total"] = ct[0] + ct[1]
    ct = ct.sort_values("total", ascending=False)

    lines.append('<rect x="32" y="80" width="12" height="12" rx="2" fill="#38bdf8" />')
    lines.append('<text class="muted" x="50" y="91">puede_votar = 1 (Habilitado, n=696)</text>')
    lines.append('<rect x="315" y="80" width="12" height="12" rx="2" fill="#f59e0b" />')
    lines.append('<text class="muted" x="333" y="91">puede_votar = 0 (Sin permiso, n=804)</text>')

    max_val = int(ct["total"].max())
    label_x = 32
    bar_start = 315
    max_bar_w = 530
    y = 122
    step = 46

    for eje, row in ct.iterrows():
        v1 = int(row.get(1, 0))
        v0 = int(row.get(0, 0))
        tot = int(row["total"])
        w1 = max_bar_w * (v1 / max_val)
        w0 = max_bar_w * (v0 / max_val)
        nombre = etiquetas_eje.get(eje, str(eje))

        lines.append(f'<text class="label" x="{label_x}" y="{y + 18}">{html.escape(nombre)}</text>')
        lines.append(f'<rect x="{bar_start}" y="{y}" width="{w1:.1f}" height="26" fill="#38bdf8" rx="3" />')
        lines.append(f'<rect x="{bar_start + w1:.1f}" y="{y}" width="{w0:.1f}" height="26" fill="#f59e0b" rx="3" />')

        if w1 > 34:
            lines.append(
                f'<text class="val" x="{bar_start + w1 / 2:.1f}" y="{y + 17}" text-anchor="middle">{v1}</text>'
            )
        if w0 > 34:
            lines.append(
                f'<text class="val" x="{bar_start + w1 + w0 / 2:.1f}" y="{y + 17}" text-anchor="middle">{v0}</text>'
            )
        lines.append(
            f'<text class="muted" x="{bar_start + w1 + w0 + 10:.1f}" y="{y + 17}">{tot} ({tot / len(df) * 100:.1f}%)</text>'
        )
        y += step

    lines.append(
        '<text class="muted" x="32" y="458">Nota: Pertenencia estudiantil (101) y Legitimidad (296) suman 397 argumentos normativos de inclusión.</text>'
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "02_ejes_argumentativos_por_permiso.svg").write_text("\n".join(lines), encoding="utf-8")


def generar_svg_embudo_elegibilidad(df: pd.DataFrame) -> None:
    width, height = 920, 420
    lines = svg_header(
        width,
        height,
        "Embudo de Elegibilidad y Reglas Implícitas (N = 1,500)",
        "Cómo la verificación de identidad y la antigüedad filtran la participación hasta llegar a los 439 votos efectivos.",
    )

    n_total = len(df)
    n_pv0 = int((df["puede_votar"] == 0).sum())
    n_pv1 = int((df["puede_votar"] == 1).sum())
    n_ver = int(((df["puede_votar"] == 1) & (df["cuenta_verificada"] == 1)).sum())
    n_vet = int(((df["puede_votar"] == 1) & (df["cuenta_verificada"] == 0)).sum())
    n_abs = int((df["voto"] == "abstencion").sum())
    n_res = int((df["voto"] == "a_favor_de_restringir").sum())
    n_abr = int((df["voto"] == "abrir_voto_a_todos").sum())

    cajas = [
        (36, 155, 190, 96, "#334155", "#60a5fa", "Comunidad Total", f"{n_total} comentarios", "100% usuarios únicos"),
        (268, 92, 225, 92, "#1e293b", "#f59e0b", "Sin permiso (puede_votar=0)", f"{n_pv0} (53.6%)", "0% verificadas | Mediana 10d"),
        (268, 222, 225, 108, "#1e293b", "#38bdf8", "Habilitados (puede_votar=1)", f"{n_pv1} (46.4%)", f"{n_ver} verificadas + {n_vet} veteranas"),
        (535, 92, 165, 86, "#1e293b", "#64748b", "Abstención en urna", f"{n_abs} (36.9% hab.)", "No emiten postura"),
        (535, 228, 165, 96, "#1e293b", "#a855f7", "Votos efectivos", f"{n_res + n_abr} (29.3% tot.)", "Deciden la encuesta"),
        (735, 175, 155, 76, "#14532d", "#22c55e", "Restringir", f"{n_res} (55.4% eff.)", "Ganador en urna"),
        (735, 275, 155, 76, "#7f1d1d", "#ef4444", "Abrir a todos", f"{n_abr} (44.6% eff.)", "Minoría en urna"),
    ]

    # Conexiones
    flechas = [
        (226, 185, 268, 138),
        (226, 215, 268, 270),
        (493, 250, 535, 135),
        (493, 276, 535, 276),
        (700, 260, 735, 213),
        (700, 290, 735, 313),
    ]
    for x1, y1, x2, y2 in flechas:
        lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#64748b" stroke-width="2" />')

    for x, y, w, h, fill, stroke, t1, t2, t3 in cajas:
        lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2" />')
        lines.append(f'<text class="label" x="{x + 12}" y="{y + 24}">{html.escape(t1)}</text>')
        lines.append(f'<text class="title" style="font-size:17px" x="{x + 12}" y="{y + 50}">{html.escape(t2)}</text>')
        lines.append(f'<text class="muted" x="{x + 12}" y="{y + 72}">{html.escape(t3)}</text>')

    lines.append(
        '<text class="muted" x="32" y="395">Auditoría: 5 cuentas con 31–32d siguen bloqueadas y 1 cuenta de 1d sin verificar (@user_0183) fue habilitada.</text>'
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "03_embudo_elegibilidad.svg").write_text("\n".join(lines), encoding="utf-8")


def generar_svg_tfidf_comparativo(tfidf_cat: dict[str, list[dict]]) -> None:
    width, height = 980, 440
    lines = svg_header(
        width,
        height,
        "Huella Léxica del Corpus: Términos Más Discriminantes (TF-IDF)",
        "Comparación de unigramas y bigramas característicos entre las posturas principales (conservando negaciones).",
    )

    grupos = [
        ("a_favor_restriccion", "A favor de restringir (n=261)", "#22c55e", 32),
        ("en_contra_restriccion", "En contra de restricción (n=272)", "#ef4444", 345),
        ("queja", "Quejas por bloqueo (n=417)", "#f59e0b", 658),
    ]

    for key, titulo, color, base_x in grupos:
        lines.append(f'<rect class="card" x="{base_x}" y="86" width="290" height="318" rx="8" />')
        lines.append(f'<text class="label" x="{base_x + 14}" y="114">{html.escape(titulo)}</text>')
        items = tfidf_cat.get(key, [])[:8]
        max_score = max((it["tfidf_medio"] for it in items), default=0.1)
        y = 136
        for it in items:
            term = it["termino"]
            score = it["tfidf_medio"]
            bar_w = 96 * (score / max_score)
            lines.append(f'<text class="muted" x="{base_x + 14}" y="{y + 13}">{html.escape(term)}</text>')
            lines.append(f'<rect x="{base_x + 142}" y="{y + 2}" width="{bar_w:.1f}" height="14" rx="3" fill="{color}" />')
            lines.append(f'<text class="muted" style="font-size:10px" x="{base_x + 278}" y="{y + 13}" text-anchor="end">{score:.3f}</text>')
            y += 32

    lines.append(
        '<text class="muted" x="32" y="424">Nota: El vocabulario total del corpus limpio contiene 157 términos únicos tras remover marcadores superficiales.</text>'
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "04_tfidf_terminos_postura.svg").write_text("\n".join(lines), encoding="utf-8")


def generar_svg_antiguedad(df: pd.DataFrame) -> None:
    width, height = 980, 420
    lines = svg_header(
        width,
        height,
        "Distribución de Antigüedad (dias_cuenta) por Estatus de Voto",
        "La brecha de antigüedad concentra el bloqueo en cuentas nuevas (<=30 días), salvo anomalías puntuales.",
    )

    bins = [0, 10, 30, 180, 365, 1000, 2000]
    labels = ["1-10d", "11-30d", "31-180d", "181-365d", "366-1000d", ">1000d"]
    df_tmp = df.copy()
    df_tmp["rango_dias"] = pd.cut(df_tmp["dias_cuenta"], bins=bins, labels=labels)
    ct = pd.crosstab(df_tmp["rango_dias"], df_tmp["puede_votar"])

    lines.append('<rect x="32" y="80" width="12" height="12" rx="2" fill="#f59e0b" />')
    lines.append('<text class="muted" x="50" y="91">Bloqueados (puede_votar = 0)</text>')
    lines.append('<rect x="260" y="80" width="12" height="12" rx="2" fill="#38bdf8" />')
    lines.append('<text class="muted" x="278" y="91">Habilitados (puede_votar = 1)</text>')

    chart_x, chart_y = 70, 120
    chart_w, chart_h = 860, 230
    max_y = max(int(ct[0].max()), int(ct[1].max())) + 60

    step_grid = 100
    for val_grid in range(0, max_y + 1, step_grid):
        gy = chart_y + chart_h - (val_grid / max_y) * chart_h
        lines.append(f'<line class="grid" x1="{chart_x}" y1="{gy:.1f}" x2="{chart_x + chart_w}" y2="{gy:.1f}" />')
        lines.append(f'<text class="muted" x="{chart_x - 10}" y="{gy + 4:.1f}" text-anchor="end">{val_grid}</text>')

    group_w = chart_w / len(labels)
    for i, lbl in enumerate(labels):
        v0 = int(ct.loc[lbl, 0]) if lbl in ct.index else 0
        v1 = int(ct.loc[lbl, 1]) if lbl in ct.index else 0
        gx = chart_x + i * group_w + 30
        bw = 36

        h0 = (v0 / max_y) * chart_h
        h1 = (v1 / max_y) * chart_h
        y0 = chart_y + chart_h - h0
        y1 = chart_y + chart_h - h1

        lines.append(f'<rect x="{gx:.1f}" y="{y0:.1f}" width="{bw}" height="{h0:.1f}" fill="#f59e0b" rx="3" />')
        lines.append(f'<text class="muted" x="{gx + bw / 2:.1f}" y="{y0 - 6:.1f}" text-anchor="middle">{v0}</text>')

        lines.append(f'<rect x="{gx + bw + 8:.1f}" y="{y1:.1f}" width="{bw}" height="{h1:.1f}" fill="#38bdf8" rx="3" />')
        lines.append(f'<text class="muted" x="{gx + bw + 8 + bw / 2:.1f}" y="{y1 - 6:.1f}" text-anchor="middle">{v1}</text>')

        lines.append(f'<text class="label" x="{gx + bw + 4:.1f}" y="{chart_y + chart_h + 22}" text-anchor="middle">{html.escape(lbl)}</text>')

    lines.append(f'<line class="axis" x1="{chart_x}" y1="{chart_y + chart_h}" x2="{chart_x + chart_w}" y2="{chart_y + chart_h}" />')
    lines.append(
        '<text class="muted" x="32" y="396">'
        + html.escape("Destacado: 799 de 804 bloqueados tienen <=30 días; en 31-180d hay 5 casos límite aún bloqueados (31-32 días).")
        + "</text>"
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "05_antiguedad_y_elegibilidad.svg").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    GRAFICAS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CORPUS_CSV)
    df_p = pd.read_csv(PLANTILLAS_CSV)

    tokens_brutos = [t for row in df["tokens_totales"].fillna("") for t in row.split()]
    vocab_total = Counter(tokens_brutos)
    tokens_contenido = [t for row in df["tokens_contenido"].fillna("") for t in row.split()]
    vocab_contenido = Counter(tokens_contenido)

    tfidf_categoria = calcular_tfidf_por_grupo(df, "categoria", top_k=8)
    tfidf_eje = calcular_tfidf_por_grupo(df, "eje_argumentativo", top_k=8)
    kwic = construir_kwic(df, PALABRAS_PIVOTE_KWIC, limite_por_palabra=5)

    # Cruces estadísticos
    pv1 = df[df["puede_votar"] == 1]
    efectivos = df[df["voto_efectivo"] == 1]

    resumen = {
        "resumen_general": {
            "total_registros": int(len(df)),
            "plantillas_canonicas": int(len(df_p)),
            "comentarios_exactos_unicos": int(df["comentario_original"].nunique()),
            "total_tokens_limpios": len(tokens_brutos),
            "vocabulario_unico": len(vocab_total),
            "type_token_ratio": round(len(vocab_total) / len(tokens_brutos), 4),
            "longitud_media_palabras": round(float(df["num_palabras"].mean()), 2),
        },
        "distribuciones": {
            "categoria": df["categoria"].value_counts().to_dict(),
            "sentimiento": df["sentimiento"].value_counts().to_dict(),
            "postura_debate": df["postura_debate"].value_counts().to_dict(),
            "eje_argumentativo": df["eje_argumentativo"].value_counts().to_dict(),
            "puede_votar": {str(k): int(v) for k, v in df["puede_votar"].value_counts().items()},
            "cuenta_verificada": {str(k): int(v) for k, v in df["cuenta_verificada"].value_counts().items()},
            "voto": df["voto"].value_counts().to_dict(),
            "voto_efectivo": efectivos["voto"].value_counts().to_dict(),
            "regla_elegibilidad": df["regla_elegibilidad"].value_counts().to_dict(),
            "marcador_superficial": df["marcador_superficial"].value_counts().to_dict(),
        },
        "cruces_clave": {
            "puede_votar_vs_categoria": pd.crosstab(df["puede_votar"], df["categoria"]).to_dict(),
            "puede_votar_vs_sentimiento": pd.crosstab(df["puede_votar"], df["sentimiento"]).to_dict(),
            "categoria_vs_voto_habilitados": pd.crosstab(pv1["categoria"], pv1["voto"]).to_dict(),
            "eje_vs_puede_votar": pd.crosstab(df["eje_argumentativo"], df["puede_votar"]).to_dict(),
            "dias_cuenta_por_puede_votar": {
                str(k): {
                    "n": int(g["dias_cuenta"].count()),
                    "media": round(float(g["dias_cuenta"].mean()), 2),
                    "mediana": round(float(g["dias_cuenta"].median()), 1),
                    "min": int(g["dias_cuenta"].min()),
                    "max": int(g["dias_cuenta"].max()),
                }
                for k, g in df.groupby("puede_votar")
            },
        },
        "auditoria": {
            "total_anomalias_regla": int((df["anomalia_regla"] != "ninguna").sum()),
            "detalle_anomalias_regla": df[df["anomalia_regla"] != "ninguna"][
                ["id", "usuario", "dias_cuenta", "cuenta_verificada", "puede_votar", "anomalia_regla", "comentario_original"]
            ].to_dict(orient="records"),
            "total_contradicciones_texto_permiso": int(df["contradiccion_texto_permiso"].sum()),
            "ejemplos_contradicciones": df[df["contradiccion_texto_permiso"] == 1][
                ["id", "usuario", "dias_cuenta", "cuenta_verificada", "voto", "comentario_original"]
            ].head(8).to_dict(orient="records"),
            "bloqueados_a_favor_restriccion": int(
                ((df["puede_votar"] == 0) & (df["categoria"] == "a_favor_restriccion")).sum()
            ),
        },
        "lexico": {
            "top_25_unigramas_totales": [
                {"palabra": k, "frecuencia": int(v)} for k, v in vocab_total.most_common(25)
            ],
            "top_25_unigramas_contenido": [
                {"palabra": k, "frecuencia": int(v)} for k, v in vocab_contenido.most_common(25)
            ],
            "top_15_bigramas_totales": extraer_ngramas(df["tokens_totales"], 2, 15),
            "top_15_trigramas_totales": extraer_ngramas(df["tokens_totales"], 3, 15),
            "tfidf_por_categoria": tfidf_categoria,
            "tfidf_por_eje": tfidf_eje,
            "concordancias_kwic": kwic,
        },
    }

    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    generar_svg_paradoja(df)
    generar_svg_ejes_por_permiso(df)
    generar_svg_embudo_elegibilidad(df)
    generar_svg_tfidf_comparativo(tfidf_categoria)
    generar_svg_antiguedad(df)

    print(f"[OK] Diccionario léxico y estadísticas guardadas en: {JSON_OUT}")
    print(f"[OK] 5 gráficas SVG generadas en: {GRAFICAS_DIR}")


if __name__ == "__main__":
    main()
