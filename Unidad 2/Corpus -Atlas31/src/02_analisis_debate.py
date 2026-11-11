"""
02_analisis_debate.py
---------------------
Calcula métricas léxicas (vocabulario, TTR, n-gramas, TF-IDF, concordancias KWIC),
cruces retóricos y temporales para el debate sobre el cometa 3I/ATLAS ("31/ATLAS"),
y genera 5 gráficas vectoriales SVG listas para presentación en clase.

Entradas:
    - corpus/corpus_enriquecido.csv
    - corpus/taxonomia_narrativas.csv

Salidas:
    - corpus/diccionario_lexico.json
    - presentacion/graficas/01..05*.svg
"""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_CSV = BASE_DIR / "corpus" / "corpus_enriquecido.csv"
TAXONOMIA_CSV = BASE_DIR / "corpus" / "taxonomia_narrativas.csv"
JSON_OUT = BASE_DIR / "corpus" / "diccionario_lexico.json"
GRAFICAS_DIR = BASE_DIR / "presentacion" / "graficas"

PALABRAS_PIVOTE_KWIC = [
    "3i_atlas",
    "31_atlas",
    "chile",
    "nave",
    "impacto",
    "apagón",
    "deepfake",
    "falso",
    "desmienten",
    "hidroxilo",
    "hielo",
    "desgasificación",
]


def extraer_ngramas(series_tokens: pd.Series, n: int, top_k: int = 15) -> list[dict]:
    conteo: Counter[str] = Counter()
    for fila in series_tokens.fillna(""):
        toks = str(fila).split()
        if len(toks) >= n:
            for i in range(len(toks) - n + 1):
                conteo[" ".join(toks[i : i + n])] += 1
    return [{"ngrama": k, "frecuencia": int(v)} for k, v in conteo.most_common(top_k)]


def calcular_tfidf_por_grupo(
    df: pd.DataFrame, col_grupo: str, col_texto: str = "tokens_contenido", top_k: int = 10
) -> dict[str, list[dict]]:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    matriz = vec.fit_transform(df[col_texto].fillna(""))
    terminos = np.array(vec.get_feature_names_out())
    resultado: dict[str, list[dict]] = {}
    for grupo in sorted(df[col_grupo].unique()):
        mascara = (df[col_grupo] == grupo).values
        promedios = np.asarray(matriz[mascara].mean(axis=0)).ravel()
        indices = promedios.argsort()[::-1][:top_k]
        resultado[str(grupo)] = [
            {"termino": str(terminos[i]), "tfidf_medio": round(float(promedios[i]), 4)}
            for i in indices
            if promedios[i] > 0
        ]
    return resultado


def calcular_terminos_diferenciales(df: pd.DataFrame, top_k: int = 12) -> dict[str, list[dict]]:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    matriz = vec.fit_transform(df["tokens_contenido"].fillna(""))
    terminos = np.array(vec.get_feature_names_out())
    m_v = np.asarray(matriz[(df["veracidad"] == "verdadera").values].mean(axis=0)).ravel()
    m_f = np.asarray(matriz[(df["veracidad"] == "falsa").values].mean(axis=0)).ravel()
    diff = m_v - m_f

    idx_v = diff.argsort()[::-1][:top_k]
    idx_f = diff.argsort()[:top_k]

    return {
        "distintivos_verdadera": [
            {
                "termino": str(terminos[i]),
                "tfidf_verdadera": round(float(m_v[i]), 4),
                "tfidf_falsa": round(float(m_f[i]), 4),
                "diferencia": round(float(diff[i]), 4),
            }
            for i in idx_v
            if diff[i] > 0
        ],
        "distintivos_falsa": [
            {
                "termino": str(terminos[i]),
                "tfidf_verdadera": round(float(m_v[i]), 4),
                "tfidf_falsa": round(float(m_f[i]), 4),
                "diferencia": round(float(-diff[i]), 4),
            }
            for i in idx_f
            if diff[i] < 0
        ],
    }


def construir_kwic(df: pd.DataFrame, pivotes: list[str], ventana: int = 6, limite: int = 8) -> dict[str, list[dict]]:
    kwic: dict[str, list[dict]] = {}
    for palabra in pivotes:
        hallazgos_v = []
        hallazgos_f = []
        for _, row in df.iterrows():
            toks = str(row["tokens_totales"]).split()
            if palabra in toks:
                idx = toks.index(palabra)
                izq = " ".join(toks[max(0, idx - ventana) : idx])
                der = " ".join(toks[idx + 1 : idx + 1 + ventana])
                item = {
                    "id": int(row["id"]),
                    "caso_id": row["caso_id"],
                    "veracidad": row["veracidad"],
                    "eje_debate": row["eje_debate"],
                    "izquierda": izq,
                    "pivote": palabra,
                    "derecha": der,
                    "titulo": row["titulo"],
                    "fuente": row["fuente_referencia"],
                }
                if row["veracidad"] == "verdadera" and len(hallazgos_v) < limite // 2:
                    hallazgos_v.append(item)
                elif row["veracidad"] == "falsa" and len(hallazgos_f) < limite // 2:
                    hallazgos_f.append(item)
            if len(hallazgos_v) >= limite // 2 and len(hallazgos_f) >= limite // 2:
                break
        kwic[palabra] = hallazgos_v + hallazgos_f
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


def generar_svg_estructura_corpus(df: pd.DataFrame) -> None:
    width, height = 980, 470
    lines = svg_header(
        width,
        height,
        "Arquitectura del Corpus 3I/ATLAS: Equilibrio Temático y Formatos (N = 192)",
        "6 ejes dialécticos con 16 noticias verificadas vs. 16 noticias falsas por eje (24 narrativas documentadas).",
    )

    # Panel izquierdo: 6 ejes (todos 16 vs 16) + desglose por formato arriba/derecha
    etiquetas_eje = {
        "naturaleza_y_quimica": "1. Cometa natural vs. nave alienígena",
        "orbita_impacto_y_seguridad": "2. Órbita segura (1.8 UA) vs. impacto/apagón",
        "transparencia_e_imagenes": "3. Multi-sonda abierta vs. censura/montaje IA",
        "ciencia_seti_vs_deepfakes": "4. Escaneo SETI nulo vs. deepfakes de científicos",
        "descubrimiento_nomenclatura_3I_vs_31": "5. Descubrimiento Chile (3I) vs. mito '31/ATLAS'",
        "verificacion_y_retorica_mediatica": "6. Fact-checking contextual vs. bulo sobrio/viral",
    }

    lines.append('<rect class="card" x="32" y="84" width="510" height="334" rx="8" />')
    lines.append('<text class="label" x="48" y="112">Balance Dialéctico por Eje (16 Verdaderas | 16 Falsas)</text>')

    lines.append('<rect x="48" y="124" width="12" height="12" rx="2" fill="#22c55e" />')
    lines.append('<text class="muted" x="66" y="135">Verificadas / Verdaderas (n = 96)</text>')
    lines.append('<rect x="275" y="124" width="12" height="12" rx="2" fill="#ef4444" />')
    lines.append('<text class="muted" x="293" y="135">Falsas / Desinformación (n = 96)</text>')

    y = 156
    for eje, nombre in etiquetas_eje.items():
        lines.append(f'<text class="muted" x="48" y="{y}">{html.escape(nombre)}</text>')
        bar_y = y + 6
        lines.append(f'<rect x="48" y="{bar_y}" width="228" height="18" fill="#22c55e" rx="2" />')
        lines.append(f'<rect x="278" y="{bar_y}" width="228" height="18" fill="#ef4444" rx="2" />')
        lines.append(f'<text class="val" x="162" y="{bar_y + 13}" text-anchor="middle">16</text>')
        lines.append(f'<text class="val" x="392" y="{bar_y + 13}" text-anchor="middle">16</text>')
        y += 42

    # Panel derecho: distribución por formato
    lines.append('<rect class="card" x="562" y="84" width="386" height="334" rx="8" />')
    lines.append('<text class="label" x="578" y="112">Distribución por Formato Discursivo</text>')

    fmt_labels = {
        "nota_cientifica": ("Nota científica / observatorio", "#22c55e"),
        "fact_check": ("Verificación (Fact-check)", "#10b981"),
        "comunicado_oficial": ("Comunicado NASA / ESA / MPC", "#38bdf8"),
        "hilo_divulgacion": ("Hilo de divulgación", "#0ea5e9"),
        "recurso_educativo": ("Recurso docente / método", "#14b8a6"),
        "video_viral_guion": ("Video viral (TikTok / YouTube)", "#ef4444"),
        "post_redes": ("Post viral (X / Facebook / IG)", "#f97316"),
        "articulo_clickbait": ("Portal / artículo clickbait", "#f59e0b"),
        "blog_especulativo": ("Blog pseudotécnico / esotérico", "#eab308"),
        "cadena_mensajeria": ("Cadena WhatsApp / Telegram", "#ec4899"),
    }

    cont_fmt = df["formato"].value_counts()
    max_f = int(cont_fmt.max())
    fy = 136
    for fmt, cnt in cont_fmt.items():
        lbl, col = fmt_labels.get(fmt, (fmt, "#94a3b8"))
        bw = 140 * (int(cnt) / max_f)
        lines.append(f'<text class="muted" style="font-size:11px" x="578" y="{fy + 11}">{html.escape(lbl)}</text>')
        lines.append(f'<rect x="765" y="{fy}" width="{bw:.1f}" height="14" rx="2" fill="{col}" />')
        lines.append(f'<text class="val" style="font-size:11px" x="{765 + bw + 8:.1f}" y="{fy + 11}">{int(cnt)}</text>')
        fy += 27

    lines.append(
        '<text class="muted" x="32" y="446">'
        + html.escape("Fuente: noticias_3i_atlas.csv (N=192 textos únicos; 100% diferenciados sin plantillas repetidas).")
        + "</text>"
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "01_estructura_corpus_y_veracidad.svg").write_text("\n".join(lines), encoding="utf-8")


def generar_svg_nomenclatura(df: pd.DataFrame) -> None:
    width, height = 980, 440
    lines = svg_header(
        width,
        height,
        "Hallazgo Lingüístico: Confusión Tipográfica '31/ATLAS' vs. Designación '3I/ATLAS'",
        "La confusión visual entre 'I' (Interestelar) y '1' es un rasgo dominante en las noticias falsas del cometa.",
    )

    ct = pd.crosstab(df["veracidad"], df["nomenclatura_detectada"])
    cols_order = [
        ("solo_3I", "Usa solo '3I/ATLAS' (Oficial)", "#22c55e"),
        ("solo_31", "Usa solo '31/ATLAS' (Errata)", "#ef4444"),
        ("ambas_3I_y_31", "Ambas (refut./aclar.)", "#38bdf8"),
        ("solo_referencia_generica", "Referencia genérica", "#64748b"),
    ]

    # Barras apiladas arriba (Verdadera vs Falsa)
    bar_x, bar_w, bar_h = 32, 916, 40
    y_panels = [("Noticias Verificadas / Verdaderas (n = 96)", "verdadera", 102), ("Noticias Falsas / Desinformación (n = 96)", "falsa", 214)]

    for titulo_p, clave, y in y_panels:
        lines.append(f'<text class="label" x="{bar_x}" y="{y}">{html.escape(titulo_p)}</text>')
        curr_x = float(bar_x)
        by = y + 12
        lx = bar_x
        ly = by + bar_h + 22
        for col_key, desc, color in cols_order:
            val = int(ct.loc[clave, col_key]) if col_key in ct.columns else 0
            pct = val / 96 * 100
            w = bar_w * (val / 96)
            if w > 0:
                lines.append(f'<rect x="{curr_x:.1f}" y="{by}" width="{w:.1f}" height="{bar_h}" fill="{color}" />')
            if w > 64:
                lines.append(f'<text class="val" x="{curr_x + w / 2:.1f}" y="{by + 25}" text-anchor="middle">{val} ({pct:.1f}%)</text>')
            curr_x += w
            lines.append(f'<rect x="{lx}" y="{ly - 10}" width="11" height="11" rx="2" fill="{color}" />')
            lines.append(f'<text class="muted" style="font-size:11px" x="{lx + 15}" y="{ly}">{html.escape(f"{desc}: {val}")}</text>')
            lx += 232

    # Cuadro explicativo inferior
    n_31_f = int(df[df["veracidad"] == "falsa"]["usa_variante_31"].sum())
    n_31_v = int(df[df["veracidad"] == "verdadera"]["usa_variante_31"].sum())
    lines.append('<rect class="card" x="32" y="330" width="916" height="72" rx="8" />')
    lines.append(
        '<text class="label" x="48" y="356">'
        + html.escape(f"Contraste clave: '31/ATLAS' aparece en {n_31_f}/96 bulos ({n_31_f/96*100:.1f}%) frente a {n_31_v}/96 notas verdaderas ({n_31_v/96*100:.1f}%).")
        + "</text>"
    )
    lines.append(
        '<text class="muted" x="48" y="380">'
        + html.escape("Nota: Las notas verdaderas que mencionan '31/ATLAS' lo hacen explícitamente para corregir el error o refutar bulos (ejes 5 y 6).")
        + "</text>"
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "02_nomenclatura_3I_vs_31.svg").write_text("\n".join(lines), encoding="utf-8")


def generar_svg_marcadores_retoricos(df: pd.DataFrame) -> None:
    width, height = 980, 450
    lines = svg_header(
        width,
        height,
        "Huella Retórica y Evidencial: Noticias Verificadas vs. Desinformación",
        "Porcentaje de documentos con rasgos cuantitativos, evidencia científica, refutación o lenguaje alarmista.",
    )

    df_v = df[df["veracidad"] == "verdadera"]
    df_f = df[df["veracidad"] == "falsa"]

    metricas = [
        ("Dato cuantitativo físico (UA, km/s, GHz)", (df_v["contiene_dato_cuantitativo"].mean() * 100), (df_f["contiene_dato_cuantitativo"].mean() * 100)),
        ("Términos de evidencia científica", ((df_v["num_marcadores_evidencia"] > 0).mean() * 100), ((df_f["num_marcadores_evidencia"] > 0).mean() * 100)),
        ("Léxico de refutación / fact-check", ((df_v["num_marcadores_refutacion"] > 0).mean() * 100), ((df_f["num_marcadores_refutacion"] > 0).mean() * 100)),
        ("Mención errónea '31/ATLAS'", (df_v["usa_variante_31"].mean() * 100), (df_f["usa_variante_31"].mean() * 100)),
        ("Léxico clickbait / pánico / secreto", ((df_v["num_marcadores_clickbait"] > 0).mean() * 100), ((df_f["num_marcadores_clickbait"] > 0).mean() * 100)),
        ("Signos de exclamación (¡...!)", ((df_v["num_exclamaciones"] > 0).mean() * 100), ((df_f["num_exclamaciones"] > 0).mean() * 100)),
        ("Mayúsculas enfáticas (URGENTE, etc.)", ((df_v["num_mayusculas_enfaticas"] > 0).mean() * 100), ((df_f["num_mayusculas_enfaticas"] > 0).mean() * 100)),
    ]

    lines.append('<rect x="32" y="80" width="12" height="12" rx="2" fill="#22c55e" />')
    lines.append('<text class="muted" x="50" y="91">Noticias Verificadas (n = 96)</text>')
    lines.append('<rect x="260" y="80" width="12" height="12" rx="2" fill="#ef4444" />')
    lines.append('<text class="muted" x="278" y="91">Noticias Falsas (n = 96)</text>')

    bar_x = 340
    max_w = 540
    y = 114
    for nombre, pv, pf in metricas:
        lines.append(f'<text class="label" x="32" y="{y + 18}">{html.escape(nombre)}</text>')
        wv = max_w * (pv / 100)
        wf = max_w * (pf / 100)

        lines.append(f'<rect x="{bar_x}" y="{y}" width="{max(wv, 2):.1f}" height="12" rx="2" fill="#22c55e" />')
        lines.append(f'<text class="muted" style="font-size:11px" x="{bar_x + wv + 8:.1f}" y="{y + 10}">{pv:.1f}%</text>')

        lines.append(f'<rect x="{bar_x}" y="{y + 14}" width="{max(wf, 2):.1f}" height="12" rx="2" fill="#ef4444" />')
        lines.append(f'<text class="muted" style="font-size:11px" x="{bar_x + wf + 8:.1f}" y="{y + 24}">{pf:.1f}%</text>')
        y += 42

    sobrios = int(df["bulo_sobrio_sin_alarma"].sum())
    citas_v = int(df["citas_bulo_en_verdadera"].sum())
    lines.append(
        '<text class="muted" x="32" y="428">'
        + html.escape(f"Casos difíciles incluidos: {sobrios} bulos redactados sin exclamaciones ni mayúsculas y {citas_v} notas verdaderas que citan léxico de bulo para refutarlo.")
        + "</text>"
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "03_marcadores_retoricos_veracidad.svg").write_text("\n".join(lines), encoding="utf-8")


def generar_svg_tfidf_diferencial(diff_terms: dict[str, list[dict]]) -> None:
    width, height = 980, 450
    lines = svg_header(
        width,
        height,
        "Vocabulario Discriminante por TF-IDF: Evidencia Científica vs. Retórica Viral",
        "Términos (unigramas y bigramas) con mayor peso diferencial entre noticias verificadas y desinformación.",
    )

    paneles = [
        ("distintivos_verdadera", "Característicos de Noticias Verdaderas (+TF-IDF)", "#22c55e", 32),
        ("distintivos_falsa", "Característicos de Noticias Falsas (+TF-IDF)", "#ef4444", 502),
    ]

    for key, titulo, color, base_x in paneles:
        lines.append(f'<rect class="card" x="{base_x}" y="84" width="446" height="318" rx="8" />')
        lines.append(f'<text class="label" x="{base_x + 16}" y="112">{html.escape(titulo)}</text>')
        items = diff_terms.get(key, [])[:10]
        max_d = max((it["diferencia"] for it in items), default=0.05)
        y = 134
        for it in items:
            bw = 175 * (it["diferencia"] / max_d)
            lines.append(f'<text class="muted" x="{base_x + 16}" y="{y + 12}">{html.escape(it["termino"])}</text>')
            lines.append(f'<rect x="{base_x + 190}" y="{y + 1}" width="{bw:.1f}" height="14" rx="2" fill="{color}" />')
            lines.append(f'<text class="val" style="font-size:11px" x="{base_x + 430}" y="{y + 12}" text-anchor="end">+{it["diferencia"]:.3f}</text>')
            y += 26

    lines.append(
        '<text class="muted" x="32" y="426">'
        + html.escape("Nota: Se preservaron negaciones ('no', 'sin', 'falso') y tokens atómicos ('3i_atlas', '31_atlas', 'km_s') en tokens_contenido.")
        + "</text>"
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "04_tfidf_verdadera_vs_falsa.svg").write_text("\n".join(lines), encoding="utf-8")


def generar_svg_linea_temporal(df: pd.DataFrame) -> None:
    width, height = 980, 440
    lines = svg_header(
        width,
        height,
        "Evolución Mensual del Debate y Ciclo Informativo (Julio 2025 - Febrero 2026)",
        "Los picos de desinformación coinciden con el perihelio (octubre), las imágenes multi-sonda (noviembre) y el acercamiento (diciembre).",
    )

    df_t = df.copy()
    df_t["mes"] = df_t["fecha"].str.slice(0, 7)
    ct = pd.crosstab(df_t["mes"], df_t["veracidad"]).sort_index()
    meses = list(ct.index)
    max_y = max(int(ct.values.max()), 10) + 4

    lines.append('<rect x="32" y="80" width="12" height="12" rx="2" fill="#22c55e" />')
    lines.append('<text class="muted" x="50" y="91">Verdaderas / Verificadas</text>')
    lines.append('<rect x="235" y="80" width="12" height="12" rx="2" fill="#ef4444" />')
    lines.append('<text class="muted" x="253" y="91">Falsas / Bulos virales</text>')

    chart_x, chart_y, chart_w, chart_h = 68, 118, 860, 210
    for val_g in range(0, max_y + 1, 5):
        gy = chart_y + chart_h - (val_g / max_y) * chart_h
        lines.append(f'<line class="grid" x1="{chart_x}" y1="{gy:.1f}" x2="{chart_x + chart_w}" y2="{gy:.1f}" />')
        lines.append(f'<text class="muted" x="{chart_x - 10}" y="{gy + 4:.1f}" text-anchor="end">{val_g}</text>')

    gw = chart_w / len(meses)
    hitos = {
        "2025-07": "Hallazgo Chile (1 jul)",
        "2025-08": "JWST / SPHEREx",
        "2025-09": "Especulación inicial",
        "2025-10": "Marte, OH y Perihelio",
        "2025-11": "Briefing NASA / IA",
        "2025-12": "1.8 UA / Green Bank",
        "2026-01": "Isótopos D/H",
        "2026-02": "Balance Rubin/Nature",
    }
    for i, mes in enumerate(meses):
        vv = int(ct.loc[mes, "verdadera"]) if "verdadera" in ct.columns else 0
        vf = int(ct.loc[mes, "falsa"]) if "falsa" in ct.columns else 0
        gx = chart_x + i * gw + 18
        bw = 28
        hv = (vv / max_y) * chart_h
        hf = (vf / max_y) * chart_h
        yv = chart_y + chart_h - hv
        yf = chart_y + chart_h - hf

        lines.append(f'<rect x="{gx:.1f}" y="{yv:.1f}" width="{bw}" height="{hv:.1f}" fill="#22c55e" rx="3" />')
        if vv > 0:
            lines.append(f'<text class="muted" x="{gx + bw / 2:.1f}" y="{yv - 5:.1f}" text-anchor="middle">{vv}</text>')

        lines.append(f'<rect x="{gx + bw + 6:.1f}" y="{yf:.1f}" width="{bw}" height="{hf:.1f}" fill="#ef4444" rx="3" />')
        if vf > 0:
            lines.append(f'<text class="muted" x="{gx + bw + 6 + bw / 2:.1f}" y="{yf - 5:.1f}" text-anchor="middle">{vf}</text>')

        lines.append(f'<text class="label" style="font-size:11px" x="{gx + bw + 3:.1f}" y="{chart_y + chart_h + 20}" text-anchor="middle">{html.escape(mes)}</text>')
        lines.append(f'<text class="muted" style="font-size:10px" x="{gx + bw + 3:.1f}" y="{chart_y + chart_h + 36}" text-anchor="middle">{html.escape(hitos.get(mes, ""))}</text>')

    lines.append(f'<line class="axis" x1="{chart_x}" y1="{chart_y + chart_h}" x2="{chart_x + chart_w}" y2="{chart_y + chart_h}" />')
    lines.append(
        '<text class="muted" x="32" y="416">'
        + html.escape("Hitos reales verificados: 1 jul 2025 ATLAS Río Hurtado | 29 oct 2025 perihelio | nov 2025 rueda NASA | 18 dic 2025 Green Bank SETI.")
        + "</text>"
    )
    lines.append("</svg>")
    (GRAFICAS_DIR / "05_linea_temporal_hechos_vs_bulos.svg").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    GRAFICAS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CORPUS_CSV)
    df_tax = pd.read_csv(TAXONOMIA_CSV)

    tokens_tot = [t for row in df["tokens_totales"].fillna("") for t in str(row).split()]
    vocab_tot = Counter(tokens_tot)
    tokens_cont = [t for row in df["tokens_contenido"].fillna("") for t in str(row).split()]
    vocab_cont = Counter(tokens_cont)

    df_v = df[df["veracidad"] == "verdadera"]
    df_f = df[df["veracidad"] == "falsa"]

    toks_v = [t for row in df_v["tokens_totales"].fillna("") for t in str(row).split()]
    toks_f = [t for row in df_f["tokens_totales"].fillna("") for t in str(row).split()]

    tfidf_veracidad = calcular_tfidf_por_grupo(df, "veracidad", top_k=10)
    tfidf_eje = calcular_tfidf_por_grupo(df, "eje_debate", top_k=8)
    diff_terms = calcular_terminos_diferenciales(df, top_k=12)
    kwic = construir_kwic(df, PALABRAS_PIVOTE_KWIC, ventana=6, limite=8)

    resumen = {
        "resumen_general": {
            "total_documentos": int(len(df)),
            "documentos_verdaderos": int(len(df_v)),
            "documentos_falsos": int(len(df_f)),
            "casos_narrativos": int(len(df_tax)),
            "ejes_debate": int(df["eje_debate"].nunique()),
            "titulos_unicos": int(df["titulo"].nunique()),
            "textos_unicos": int(df["texto"].nunique()),
            "total_tokens_limpios": len(tokens_tot),
            "vocabulario_unico_total": len(vocab_tot),
            "vocabulario_unico_contenido": len(vocab_cont),
            "type_token_ratio_global": round(len(vocab_tot) / len(tokens_tot), 4),
            "ttr_verdadera": round(len(set(toks_v)) / len(toks_v), 4),
            "ttr_falsa": round(len(set(toks_f)) / len(toks_f), 4),
            "longitud_media_palabras": round(float(df["num_palabras"].mean()), 2),
        },
        "distribuciones": {
            "veracidad": df["veracidad"].value_counts().to_dict(),
            "eje_debate": df["eje_debate"].value_counts().to_dict(),
            "formato": df["formato"].value_counts().to_dict(),
            "nomenclatura_detectada": df["nomenclatura_detectada"].value_counts().to_dict(),
        },
        "cruces_debate": {
            "nomenclatura_vs_veracidad": pd.crosstab(df["veracidad"], df["nomenclatura_detectada"]).to_dict(),
            "usa_31_vs_veracidad": pd.crosstab(df["veracidad"], df["usa_variante_31"]).to_dict(),
            "usa_31_por_eje": pd.crosstab(df["eje_debate"], df["usa_variante_31"]).to_dict(),
            "indicadores_retoricos_por_veracidad": {
                ver: {
                    "pct_usa_variante_31": round(float(g["usa_variante_31"].mean() * 100), 1),
                    "pct_usa_variante_3i": round(float(g["usa_variante_3i"].mean() * 100), 1),
                    "pct_dato_cuantitativo": round(float(g["contiene_dato_cuantitativo"].mean() * 100), 1),
                    "pct_con_evidencia_cientifica": round(float((g["num_marcadores_evidencia"] > 0).mean() * 100), 1),
                    "pct_con_refutacion": round(float((g["num_marcadores_refutacion"] > 0).mean() * 100), 1),
                    "pct_con_clickbait": round(float((g["num_marcadores_clickbait"] > 0).mean() * 100), 1),
                    "pct_con_exclamaciones": round(float((g["num_exclamaciones"] > 0).mean() * 100), 1),
                    "pct_con_mayusculas_enfaticas": round(float((g["num_mayusculas_enfaticas"] > 0).mean() * 100), 1),
                    "longitud_media_palabras": round(float(g["num_palabras"].mean()), 2),
                }
                for ver, g in df.groupby("veracidad")
            },
            "casos_dificiles": {
                "factchecks_que_citan_bulo": int(df["citas_bulo_en_verdadera"].sum()),
                "bulos_sobrios_sin_alarma": int(df["bulo_sobrio_sin_alarma"].sum()),
            },
            "evolucion_mensual": pd.crosstab(df["fecha"].str.slice(0, 7), df["veracidad"]).to_dict(),
        },
        "lexico": {
            "top_20_unigramas_verdadera": [
                {"palabra": k, "frecuencia": int(v)}
                for k, v in Counter([t for r in df_v["tokens_contenido"] for t in str(r).split()]).most_common(20)
            ],
            "top_20_unigramas_falsa": [
                {"palabra": k, "frecuencia": int(v)}
                for k, v in Counter([t for r in df_f["tokens_contenido"] for t in str(r).split()]).most_common(20)
            ],
            "top_15_bigramas_verdadera": extraer_ngramas(df_v["tokens_contenido"], 2, 15),
            "top_15_bigramas_falsa": extraer_ngramas(df_f["tokens_contenido"], 2, 15),
            "tfidf_por_veracidad": tfidf_veracidad,
            "terminos_diferenciales_tfidf": diff_terms,
            "tfidf_por_eje": tfidf_eje,
            "concordancias_kwic": kwic,
        },
    }

    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    generar_svg_estructura_corpus(df)
    generar_svg_nomenclatura(df)
    generar_svg_marcadores_retoricos(df)
    generar_svg_tfidf_diferencial(diff_terms)
    generar_svg_linea_temporal(df)

    print(f"[OK] Diccionario léxico y análisis guardados en: {JSON_OUT}")
    print(f"[OK] 5 gráficas SVG generadas en: {GRAFICAS_DIR}")


if __name__ == "__main__":
    main()
