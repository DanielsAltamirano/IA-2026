"""
03_modelos_nlp.py
-----------------
Evalúa modelos de clasificación de la Unidad 2 (Árbol de Decisión vs. MLPClassifier)
sobre el Corpus de votos y demuestra:
  1. Clasificación de postura textual (`categoria`) con TF-IDF.
  2. El efecto de Data Leakage al usar K-Fold aleatorio vs. GroupKFold por plantilla.
  3. Extracción automática de reglas de elegibilidad (`puede_votar`) con un Árbol de Decisión.

Entradas:
    - corpus/corpus_enriquecido.csv

Salidas:
    - corpus/resultados_modelos.json
    - presentacion/graficas/06_modelos_leakage_vs_groupkfold.svg
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier, export_text

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_CSV = BASE_DIR / "corpus" / "corpus_enriquecido.csv"
JSON_OUT = BASE_DIR / "corpus" / "resultados_modelos.json"
SVG_OUT = BASE_DIR / "presentacion" / "graficas" / "06_modelos_leakage_vs_groupkfold.svg"


def construir_pipeline(modelo) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("clf", modelo),
    ])


def evaluar_cv(X: pd.Series, y: pd.Series, splitter, groups=None, tipo_modelo: str = "tree") -> dict:
    accs, f1s = [], []
    splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for train_idx, test_idx in splits:
        if tipo_modelo == "tree":
            modelo = DecisionTreeClassifier(max_depth=12, random_state=42)
        else:
            modelo = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        pipe = construir_pipeline(modelo)
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = pipe.predict(X.iloc[test_idx])
        accs.append(accuracy_score(y.iloc[test_idx], preds))
        f1s.append(f1_score(y.iloc[test_idx], preds, average="macro"))
    return {
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
        "f1_macro_mean": round(float(np.mean(f1s)), 4),
        "f1_macro_std": round(float(np.std(f1s)), 4),
    }


def generar_svg_modelos(resultados_cv: dict) -> None:
    width, height = 920, 410
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Evaluación de Modelos NLP: Leakage vs GroupKFold">',
        "<style>",
        "  .bg { fill: #0f172a; }",
        "  .title { font: 700 20px 'Segoe UI', system-ui, sans-serif; fill: #f8fafc; }",
        "  .subtitle { font: 400 13px 'Segoe UI', system-ui, sans-serif; fill: #94a3b8; }",
        "  .label { font: 600 13px 'Segoe UI', system-ui, sans-serif; fill: #e2e8f0; }",
        "  .muted { font: 400 12px 'Segoe UI', system-ui, sans-serif; fill: #94a3b8; }",
        "  .val { font: 700 12px 'Segoe UI', system-ui, sans-serif; fill: #f8fafc; }",
        "  .grid { stroke: #334155; stroke-width: 1; stroke-dasharray: 3 3; }",
        "</style>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="12" />',
        '<text class="title" x="32" y="40">Modelos Unidad 2 (TF-IDF): StratifiedKFold vs. GroupKFold por Plantilla</text>',
        '<text class="subtitle" x="32" y="62">Al evitar fuga de datos por plantillas repetidas, cae el desempeño aparente y se mide generalización real.</text>',
        '<rect x="32" y="80" width="12" height="12" rx="2" fill="#38bdf8" />',
        '<text class="muted" x="50" y="91">StratifiedKFold (con fuga de plantillas)</text>',
        '<rect x="330" y="80" width="12" height="12" rx="2" fill="#a855f7" />',
        '<text class="muted" x="348" y="91">GroupKFold por plantilla_id (sin fuga)</text>',
    ]

    pares = [
        ("Árbol Decisión — Accuracy", resultados_cv["tree_stratified"]["accuracy_mean"], resultados_cv["tree_group"]["accuracy_mean"]),
        ("Árbol Decisión — F1 Macro", resultados_cv["tree_stratified"]["f1_macro_mean"], resultados_cv["tree_group"]["f1_macro_mean"]),
        ("MLPClassifier — Accuracy", resultados_cv["mlp_stratified"]["accuracy_mean"], resultados_cv["mlp_group"]["accuracy_mean"]),
        ("MLPClassifier — F1 Macro", resultados_cv["mlp_stratified"]["f1_macro_mean"], resultados_cv["mlp_group"]["f1_macro_mean"]),
    ]

    chart_x, chart_y = 70, 120
    chart_w, chart_h = 800, 210
    for pct in [0, 25, 50, 75, 100]:
        gy = chart_y + chart_h - (pct / 100) * chart_h
        lines.append(f'<line class="grid" x1="{chart_x}" y1="{gy:.1f}" x2="{chart_x + chart_w}" y2="{gy:.1f}" />')
        lines.append(f'<text class="muted" x="{chart_x - 10}" y="{gy + 4:.1f}" text-anchor="end">{pct}%</text>')

    group_w = chart_w / len(pares)
    for i, (nombre, v_str, v_grp) in enumerate(pares):
        gx = chart_x + i * group_w + 48
        bw = 42
        h1 = v_str * chart_h
        h2 = v_grp * chart_h
        y1 = chart_y + chart_h - h1
        y2 = chart_y + chart_h - h2

        lines.append(f'<rect x="{gx:.1f}" y="{y1:.1f}" width="{bw}" height="{h1:.1f}" fill="#38bdf8" rx="4" />')
        lines.append(f'<text class="val" x="{gx + bw / 2:.1f}" y="{y1 - 6:.1f}" text-anchor="middle">{v_str * 100:.1f}%</text>')

        lines.append(f'<rect x="{gx + bw + 10:.1f}" y="{y2:.1f}" width="{bw}" height="{h2:.1f}" fill="#a855f7" rx="4" />')
        lines.append(f'<text class="val" x="{gx + bw + 10 + bw / 2:.1f}" y="{y2 - 6:.1f}" text-anchor="middle">{v_grp * 100:.1f}%</text>')

        lines.append(f'<text class="label" x="{gx + bw + 5:.1f}" y="{chart_y + chart_h + 24}" text-anchor="middle">{html.escape(nombre)}</text>')

    lines.append('<text class="muted" x="32" y="388">Conclusión pedagógica: Un split aleatorio memoriza las 44 plantillas; GroupKFold mide transferencia a frases nuevas.</text>')
    lines.append("</svg>")
    SVG_OUT.parent.mkdir(parents=True, exist_ok=True)
    SVG_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(CORPUS_CSV)
    X_texto = df["texto_limpio"].fillna("")
    y_cat = df["categoria"]
    grupos = df["plantilla_id"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=5)

    resultados_cv = {
        "tree_stratified": evaluar_cv(X_texto, y_cat, skf, tipo_modelo="tree"),
        "tree_group": evaluar_cv(X_texto, y_cat, gkf, groups=grupos, tipo_modelo="tree"),
        "mlp_stratified": evaluar_cv(X_texto, y_cat, skf, tipo_modelo="mlp"),
        "mlp_group": evaluar_cv(X_texto, y_cat, gkf, groups=grupos, tipo_modelo="mlp"),
    }

    # Entrenar árbol completo sobre texto limpio para extraer reglas interpretables
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_vec = vec.fit_transform(X_texto)
    tree_texto = DecisionTreeClassifier(max_depth=5, random_state=42)
    tree_texto.fit(X_vec, y_cat)
    reglas_texto = export_text(tree_texto, feature_names=list(vec.get_feature_names_out()), decimals=3)

    # Extraer reglas de elegibilidad (`puede_votar`) con un Árbol de Decisión sobre metadatos
    X_meta = df[["cuenta_verificada", "dias_cuenta"]]
    y_pv = df["puede_votar"]
    tree_pv = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree_pv.fit(X_meta, y_pv)
    acc_pv = accuracy_score(y_pv, tree_pv.predict(X_meta))
    reglas_pv = export_text(tree_pv, feature_names=["cuenta_verificada", "dias_cuenta"], decimals=1)

    salida = {
        "clasificacion_categoria_nlp": resultados_cv,
        "reglas_arbol_texto_depth5": reglas_texto,
        "modelo_regla_elegibilidad": {
            "accuracy_ajuste": round(float(acc_pv), 4),
            "reglas_extraidas": reglas_pv,
        },
    }

    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)

    generar_svg_modelos(resultados_cv)

    print("[OK] Evaluación NLP y reglas de elegibilidad guardadas en:", JSON_OUT)
    for k, v in resultados_cv.items():
        print(f"     - {k}: Acc={v['accuracy_mean']:.4f}, F1={v['f1_macro_mean']:.4f}")
    print(f"     - Árbol de elegibilidad (puede_votar) Accuracy={acc_pv:.4f}")


if __name__ == "__main__":
    main()
