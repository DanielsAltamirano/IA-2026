"""
03_modelos_clasificacion.py
---------------------------
Evalúa clasificadores de la Unidad 2 (Árbol de Decisión vs. Perceptrón Multicapa MLP)
para distinguir noticias verificadas/verdaderas de desinformación sobre el cometa 3I/ATLAS.

Aspectos clave evaluados:
  1. Solo texto (TF-IDF unigramas+bigramas preservando negaciones y 3i_atlas/31_atlas).
  2. Modelo Híbrido (TF-IDF + rasgos retóricos y evidenciales, SIN usar fuente/formato
     para evitar fuga de etiquetas y evaluar el discurso puro).
  3. Validación StratifiedKFold vs. StratifiedGroupKFold por `caso_id` (evaluando
     generalización hacia narrativas o bulos completamente inéditos).
  4. Auditoría de casos difíciles (bulos de tono sobrio y fact-checks que citan bulos).

Entradas:
    - corpus/corpus_enriquecido.csv

Salidas:
    - corpus/resultados_modelos.json
    - presentacion/graficas/06_modelos_deteccion_bulos.svg
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_CSV = BASE_DIR / "corpus" / "corpus_enriquecido.csv"
JSON_OUT = BASE_DIR / "corpus" / "resultados_modelos.json"
SVG_OUT = BASE_DIR / "presentacion" / "graficas" / "06_modelos_deteccion_bulos.svg"

COLS_RETORICAS = [
    "usa_variante_3i",
    "usa_variante_31",
    "num_exclamaciones",
    "num_interrogaciones",
    "num_mayusculas_enfaticas",
    "num_marcadores_clickbait",
    "num_marcadores_evidencia",
    "num_marcadores_refutacion",
    "contiene_dato_cuantitativo",
]


def construir_pipeline(modo: str, tipo_modelo: str) -> Pipeline:
    if tipo_modelo == "tree":
        clf = DecisionTreeClassifier(max_depth=8, min_samples_leaf=2, random_state=42)
    else:
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, alpha=0.01, random_state=42)

    if modo == "tfidf":
        pre = ColumnTransformer([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "tokens_contenido"),
        ])
    elif modo == "retorica":
        pre = ColumnTransformer([
            ("ret", StandardScaler(), COLS_RETORICAS),
        ])
    else:  # hibrido
        pre = ColumnTransformer([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "tokens_contenido"),
            ("ret", StandardScaler(), COLS_RETORICAS),
        ])

    return Pipeline([("pre", pre), ("clf", clf)])


def evaluar_configuracion(
    df: pd.DataFrame, y: pd.Series, splitter, groups, modo: str, tipo_modelo: str
) -> dict:
    accs, f1s = [], []
    splits = splitter.split(df, y, groups) if groups is not None else splitter.split(df, y)
    for train_idx, test_idx in splits:
        pipe = construir_pipeline(modo, tipo_modelo)
        pipe.fit(df.iloc[train_idx], y.iloc[train_idx])
        preds = pipe.predict(df.iloc[test_idx])
        accs.append(accuracy_score(y.iloc[test_idx], preds))
        f1s.append(f1_score(y.iloc[test_idx], preds, average="macro"))
    return {
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
        "f1_macro_mean": round(float(np.mean(f1s)), 4),
        "f1_macro_std": round(float(np.std(f1s)), 4),
    }


def generar_svg_modelos(resultados: dict) -> None:
    width, height = 980, 440
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Evaluación de Modelos Unidad 2 en Detección de Noticias Falsas vs Verdaderas">',
        "<style>",
        "  .bg { fill: #0f172a; }",
        "  .title { font: 700 20px 'Segoe UI', system-ui, sans-serif; fill: #f8fafc; }",
        "  .subtitle { font: 400 13px 'Segoe UI', system-ui, sans-serif; fill: #94a3b8; }",
        "  .label { font: 600 12px 'Segoe UI', system-ui, sans-serif; fill: #e2e8f0; }",
        "  .muted { font: 400 12px 'Segoe UI', system-ui, sans-serif; fill: #94a3b8; }",
        "  .val { font: 700 11px 'Segoe UI', system-ui, sans-serif; fill: #f8fafc; }",
        "  .grid { stroke: #334155; stroke-width: 1; stroke-dasharray: 3 3; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="12" />',
        '<text class="title" x="32" y="40">Detección de Bulos vs. Ciencia (Unidad 2): Árbol de Decisión vs. MLPClassifier</text>',
        '<text class="subtitle" x="32" y="62">Comparación de Accuracy promedio entre StratifiedKFold y StratifiedGroupKFold (narrativas inéditas).</text>',
        '<rect x="32" y="80" width="12" height="12" rx="2" fill="#38bdf8" />',
        '<text class="muted" x="50" y="91">StratifiedKFold (mismo conjunto de narrativas)</text>',
        '<rect x="360" y="80" width="12" height="12" rx="2" fill="#a855f7" />',
        '<text class="muted" x="378" y="91">StratifiedGroupKFold por caso_id (narrativas no vistas)</text>',
    ]

    grupos_bar = [
        ("Solo Retórica (Árbol)", resultados["retorica_tree_stratified"]["accuracy_mean"], resultados["retorica_tree_group"]["accuracy_mean"]),
        ("Solo Retórica (MLP)", resultados["retorica_mlp_stratified"]["accuracy_mean"], resultados["retorica_mlp_group"]["accuracy_mean"]),
        ("Solo TF-IDF (Árbol)", resultados["tfidf_tree_stratified"]["accuracy_mean"], resultados["tfidf_tree_group"]["accuracy_mean"]),
        ("Solo TF-IDF (MLP)", resultados["tfidf_mlp_stratified"]["accuracy_mean"], resultados["tfidf_mlp_group"]["accuracy_mean"]),
        ("Híbrido (Árbol)", resultados["hibrido_tree_stratified"]["accuracy_mean"], resultados["hibrido_tree_group"]["accuracy_mean"]),
        ("Híbrido (MLP)", resultados["hibrido_mlp_stratified"]["accuracy_mean"], resultados["hibrido_mlp_group"]["accuracy_mean"]),
    ]

    chart_x, chart_y, chart_w, chart_h = 68, 122, 868, 220
    for pct in [0, 25, 50, 75, 100]:
        gy = chart_y + chart_h - (pct / 100) * chart_h
        lines.append(f'<line class="grid" x1="{chart_x}" y1="{gy:.1f}" x2="{chart_x + chart_w}" y2="{gy:.1f}" />')
        lines.append(f'<text class="muted" x="{chart_x - 10}" y="{gy + 4:.1f}" text-anchor="end">{pct}%</text>')

    gw = chart_w / len(grupos_bar)
    for i, (nombre, v_str, v_grp) in enumerate(grupos_bar):
        gx = chart_x + i * gw + 26
        bw = 36
        h1 = v_str * chart_h
        h2 = v_grp * chart_h
        y1 = chart_y + chart_h - h1
        y2 = chart_y + chart_h - h2

        lines.append(f'<rect x="{gx:.1f}" y="{y1:.1f}" width="{bw}" height="{h1:.1f}" fill="#38bdf8" rx="4" />')
        lines.append(f'<text class="val" x="{gx + bw / 2:.1f}" y="{y1 - 6:.1f}" text-anchor="middle">{v_str * 100:.1f}%</text>')

        lines.append(f'<rect x="{gx + bw + 8:.1f}" y="{y2:.1f}" width="{bw}" height="{h2:.1f}" fill="#a855f7" rx="4" />')
        lines.append(f'<text class="val" x="{gx + bw + 8 + bw / 2:.1f}" y="{y2 - 6:.1f}" text-anchor="middle">{v_grp * 100:.1f}%</text>')

        lines.append(f'<text class="label" x="{gx + bw + 4:.1f}" y="{chart_y + chart_h + 24}" text-anchor="middle">{html.escape(nombre)}</text>')

    lines.append(
        '<text class="muted" x="32" y="410">'
        + html.escape("Nota metodológica: No se usaron columnas 'fuente_referencia' ni 'formato' como predictores para garantizar evaluación limpia del texto.")
        + "</text>"
    )
    lines.append("</svg>")
    SVG_OUT.parent.mkdir(parents=True, exist_ok=True)
    SVG_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(CORPUS_CSV)
    y = df["es_falsa"]
    grupos = df["caso_id"]

    skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=42)
    sgkf = StratifiedGroupKFold(n_splits=6)

    resultados: dict[str, dict] = {}
    for modo in ["retorica", "tfidf", "hibrido"]:
        for tipo in ["tree", "mlp"]:
            resultados[f"{modo}_{tipo}_stratified"] = evaluar_configuracion(df, y, skf, None, modo, tipo)
            resultados[f"{modo}_{tipo}_group"] = evaluar_configuracion(df, y, sgkf, grupos, modo, tipo)

    # Predicciones out-of-fold sin fuga temática (Híbrido MLP y Híbrido Árbol)
    pipe_mlp = construir_pipeline("hibrido", "mlp")
    preds_mlp_oof = cross_val_predict(pipe_mlp, df, y, cv=sgkf, groups=grupos)
    cm_mlp = confusion_matrix(y, preds_mlp_oof).tolist()

    pipe_tree = construir_pipeline("hibrido", "tree")
    preds_tree_oof = cross_val_predict(pipe_tree, df, y, cv=sgkf, groups=grupos)
    cm_tree = confusion_matrix(y, preds_tree_oof).tolist()

    # Auditoría de errores del MLP en narrativas inéditas
    errores_mlp = []
    for idx, (real, pred) in enumerate(zip(y, preds_mlp_oof)):
        if real != pred:
            row = df.iloc[idx]
            errores_mlp.append({
                "id": int(row["id"]),
                "caso_id": row["caso_id"],
                "eje_debate": row["eje_debate"],
                "real": "falsa" if real == 1 else "verdadera",
                "prediccion": "falsa" if pred == 1 else "verdadera",
                "titulo": row["titulo"],
                "citas_bulo_en_verdadera": int(row["citas_bulo_en_verdadera"]),
                "bulo_sobrio_sin_alarma": int(row["bulo_sobrio_sin_alarma"]),
            })

    # Árbol interpretable solo sobre rasgos retóricos (profundidad 4)
    tree_ret = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, random_state=42)
    tree_ret.fit(df[COLS_RETORICAS], y)
    reglas_ret = export_text(tree_ret, feature_names=COLS_RETORICAS, decimals=2)

    # Árbol híbrido interpretable (profundidad 4) para mostrar combinación TF-IDF + retórica
    pre_h = ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "tokens_contenido"),
        ("ret", "passthrough", COLS_RETORICAS),
    ])
    X_h = pre_h.fit_transform(df)
    nombres_h = list(pre_h.get_feature_names_out())
    tree_h = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, random_state=42)
    tree_h.fit(X_h, y)
    reglas_h = export_text(tree_h, feature_names=nombres_h, decimals=3)

    # Top importancias del árbol híbrido completo
    importancias = sorted(
        [
            {"caracteristica": n, "importancia": round(float(imp), 4)}
            for n, imp in zip(nombres_h, tree_h.feature_importances_)
            if imp > 0
        ],
        key=lambda x: -x["importancia"],
    )

    salida = {
        "evaluacion_cv": resultados,
        "matrices_confusion_groupkfold": {
            "etiquetas": ["verdadera (0)", "falsa (1)"],
            "hibrido_tree": cm_tree,
            "hibrido_mlp": cm_mlp,
        },
        "errores_hibrido_mlp_groupkfold": {
            "total_errores": len(errores_mlp),
            "muestra_errores": errores_mlp[:12],
        },
        "reglas_arbol_retorico_depth4": reglas_ret,
        "reglas_arbol_hibrido_depth4": reglas_h,
        "top_importancias_hibrido": importancias,
    }

    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)

    generar_svg_modelos(resultados)

    print(f"[OK] Evaluación ML guardada en: {JSON_OUT}")
    for k, v in resultados.items():
        print(f"     - {k:28s}: Acc={v['accuracy_mean']:.4f} (+/-{v['accuracy_std']:.4f}), F1={v['f1_macro_mean']:.4f}")
    print(f"     - Errores Híbrido MLP en narrativas inéditas (StratifiedGroupKFold): {len(errores_mlp)}/192")


if __name__ == "__main__":
    main()
