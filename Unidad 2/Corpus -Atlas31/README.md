# ☄️ Corpus de Debate — Cometa `3I/ATLAS` (`"31/ATLAS"`)

Corpus lingüístico, estadístico y de aprendizaje automático sobre la cobertura mediática y redes sociales en torno al cometa interestelar **`3I/ATLAS` (`C/2025 N1 (ATLAS)`, código provisional `A11pl3Z`)**, detectado el **1 de julio de 2025** por el telescopio **ATLAS en Río Hurtado (Coquimbo, Chile)**, contrastando noticias científicas verificadas frente a desinformación y bulos virales.

---

## 🎯 Hallazgos Principales para el Debate en Clase

- **Aclaración ortográfica y hallazgo empírico (`3I` vs. `31`):** La designación astronómica oficial es **`3I/ATLAS`** (*3rd Interstellar*, tercer objeto interestelar conocido tras `1I/'Oumuamua` y `2I/Borisov`). En tipografías *sans-serif* y lecturas OCR, la letra `I` se confunde frecuentemente con `1` (`"31/ATLAS"` o `"cometa 31/ atlas"`). En este corpus equilibrado (`N = 192`: `96` verdaderas vs. `96` falsas), esa errata aparece en el **`78.1%` (`75/96`)** de las noticias falsas frente a solo **`12.5%` (`12/96`)** de las notas verdaderas (y en estas últimas únicamente para aclarar el error o refutar bulos en `C18`, `C21` y `C22`).
- **Evidencia física frente a narrativas virales:** El corpus cubre **`6` ejes dialécticos** y **`24` narrativas (`C01`–`C24`)**: química cometaria real (`OH` en MeerKAT; `CO₂`, `H₂O`, `CH₄` y récord `D/H` en JWST/SPHEREx; níquel neutro en VLT), trayectoria hiperbólica segura (`e > 6`, perihelio `29 oct 2025`, paso mínimo por la Tierra a **`1.8 UA ≈ 270 millones de km`**), campaña abierta multi-sonda (`12` misiones NASA/ESA), escaneo SETI nulo en **Green Bank (`1–12 GHz`, `18 dic 2025`)** frente a *deepfakes* y bulos sobrios pseudoacadémicos (`C23`).
- **Huella cuantitativa y retórica:** El **`14.6%`** de las noticias verificadas aporta datos físicos medibles (`UA`, `km/s`, `GHz`, `MHz`, `millones de km`) frente a **`0.0%`** en la desinformación. Además, se incluyen casos difíciles reales (`14` *fact-checks* que citan léxico de bulo para desmentirlo y `75` bulos sobrios sin signos de exclamación ni mayúsculas enfáticas).
- **Modelos Unidad 2 (`Árbol de Decisión` vs. `MLPClassifier`):** Sin usar `fuente_referencia` ni `formato`, el **`Híbrido MLP` (`TF-IDF` + indicadores retóricos)** alcanza **`88.54%` (`F1 = 0.8841`)** en `StratifiedKFold` y sostiene **`87.50%` (`F1 = 0.8741`)** al evaluar narrativas completamente inéditas (`StratifiedGroupKFold` por `caso_id`). La auditoría de sus `24/192` errores revela que **`16/16`** bulos no detectados son precisamente textos sobrios que imitan la sigla correcta `3I/ATLAS` (`C23`, `#178`, `#180`), mientras los *fact-checks* directos (`C21`) obtuvieron `0` falsos positivos.

---

## 📁 Estructura del Subproyecto

```text
Corpus -Atlas31/
├── noticias_3i_atlas.csv                 # Dataset curado base (192 noticias únicas: 96 verdaderas, 96 falsas)
├── README.md                             # Documentación y guía de exposición
├── src/
│   ├── 01_construir_corpus.py            # Normalización (3i_atlas / 31_atlas), negaciones y 24 narrativas
│   ├── 02_analisis_debate.py             # Vocabulario, n-gramas, TF-IDF, KWIC y 5 gráficas SVG
│   └── 03_modelos_clasificacion.py       # Árbol de Decisión vs. MLPClassifier + StratifiedGroupKFold
├── corpus/
│   ├── corpus_enriquecido.csv            # Dataset anotado (36 columnas de texto y rasgos retóricos)
│   ├── corpus_atlas.jsonl                # Corpus estructurado en JSON Lines para PLN
│   ├── taxonomia_narrativas.csv          # Resumen por los 24 casos narrativos (C01..C24)
│   ├── diccionario_lexico.json           # Métricas léxicas, TF-IDF por clase/eje y concordancias KWIC
│   └── resultados_modelos.json           # Métricas CV, matrices de confusión, auditoría y reglas
└── presentacion/
    ├── reporte_debate_3i_atlas.md        # Reporte argumentativo completo y guion para exposición
    ├── presentacion_audiencia.html       # Diapositivas + explorador 192 noticias + KWIC + quiz offline
    └── graficas/                         # 6 figuras vectoriales (.svg) listas para exposición
```

---

## ⚙️ Reproducción del Pipeline

### Requisitos
- Python 3.10+ con `pandas`, `numpy` y `scikit-learn` (no requiere `matplotlib`; las `6` gráficas `.svg` y la presentación `.html` se generan de forma autocontenida).

### Ejecución paso a paso
```bash
python src/01_construir_corpus.py
python src/02_analisis_debate.py
python src/03_modelos_clasificacion.py
```

---

## 📽️ Cómo Presentar ante Audiencia / Clase

1. **Presentación interactiva offline:** Abre [`presentacion/presentacion_audiencia.html`](./presentacion/presentacion_audiencia.html) en cualquier navegador.
   - Navega las **7 diapositivas** con `←` / `→` y pulsa `N` para mostrar u ocultar el **Guion del Orador**.
   - Usa **Explorador (192 Noticias)** (con vista intercambiable a los **24 Casos C01–C24**), **KWIC & Auditoría IA** y **Quiz de Debate en Vivo** para dinamizar el debate con preguntas del grupo.
2. **Documento de respaldo y citas:** Consulta [`presentacion/reporte_debate_3i_atlas.md`](./presentacion/reporte_debate_3i_atlas.md) para la matriz completa de los `6` ejes, citas verificadas por `#id`, concordancias KWIC y el análisis comparativo de modelos de Unidad 2.
