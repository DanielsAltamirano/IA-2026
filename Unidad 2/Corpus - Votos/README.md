# 📊 Corpus Argumentativo — *"¿Quién debe votar?"*

Análisis lingüístico, estadístico y de aprendizaje automático sobre el dataset [`comentarios_no_todos_pueden_votar.csv`](./comentarios_no_todos_pueden_votar.csv) para fundamentar con evidencia empírica los argumentos a favor y en contra de restringir el voto en una encuesta estudiantil.

---

## 🎯 Hallazgo Principal

- **Paradoja entre discurso y urna:** En los `1,500` comentarios analizados, el sentimiento **negativo (`45.93%`, `689`)** supera ampliamente al **positivo (`17.40%`, `261`)**; sin embargo, en la urna efectiva (`439` votos no abstenidos) gana **`a_favor_de_restringir` (`55.35%`, `243` vs. `196`)**.
- **Causa raíz:** El **`53.60%` (`804` participantes)** fue bloqueado con `sin_permiso` (incluyendo al `100%` de las quejas y al `39.34%` de quienes están en contra), pero ese grupo bloqueado tiene `0%` de verificación y mediana de **`10` días de antigüedad**, lo que también respalda la necesidad de filtros anti-bots.
- **Conclusión basada en datos:** El criterio óptimo no es la exclusión por antigüedad ni la apertura anónima, sino la **verificación institucional desde el día 1** (que ya garantiza `100%` de acceso en los datos observados).

---

## 📁 Estructura del Subproyecto

```text
Corpus - Votos/
├── comentarios_no_todos_pueden_votar.csv   # Dataset original (1,500 registros, 9 columnas)
├── README.md                               # Documentación y guía de uso
├── src/
│   ├── 01_construir_corpus.py              # Limpieza, tokenización, 44 plantillas y auditoría
│   ├── 02_analisis_argumentos.py           # TF-IDF, n-gramas, KWIC y generación de gráficas SVG
│   └── 03_modelos_nlp.py                   # Árbol de Decisión vs. MLPClassifier + GroupKFold
├── corpus/
│   ├── corpus_enriquecido.csv              # Dataset anotado con tokens, ejes y banderas de auditoría
│   ├── corpus_argumentos.jsonl             # Corpus estructurado en JSON Lines
│   ├── plantillas_canonicas.csv            # 44 unidades argumentativas deduplicadas
│   ├── diccionario_lexico.json             # Vocabulario, n-gramas, TF-IDF y concordancias KWIC
│   └── resultados_modelos.json             # Métricas StratifiedKFold vs. GroupKFold y reglas
└── presentacion/
    ├── reporte_argumentacion.md            # Reporte completo con tesis, citas y guion de exposición
    ├── presentacion_audiencia.html         # Diapositivas + explorador interactivo del corpus (offline)
    └── graficas/                           # 6 figuras vectoriales (.svg) listas para exposición
```

---

## ⚙️ Reproducción del Pipeline

### Requisitos
- Python 3.10+ con `pandas`, `numpy` y `scikit-learn` (no requiere `matplotlib`; las gráficas se generan directamente en formato vectorial `.svg` y la presentación en `.html` autocontenido).

### Ejecución paso a paso
```bash
python src/01_construir_corpus.py
python src/02_analisis_argumentos.py
python src/03_modelos_nlp.py
```

---

## 📽️ Cómo Presentar ante Audiencia / Clase

1. **Presentación interactiva (recomendada en proyector):** Abre [`presentacion/presentacion_audiencia.html`](./presentacion/presentacion_audiencia.html) en cualquier navegador.
   - Usa las flechas `←` / `→` para navegar las 6 diapositivas y la tecla `N` para mostrar u ocultar el **Guion del Orador**.
   - Utiliza las pestañas superiores **Explorador del Corpus** y **Concordancias KWIC & Auditoría** para responder preguntas del público en tiempo real.
2. **Documento de respaldo y citas:** Consulta [`presentacion/reporte_argumentacion.md`](./presentacion/reporte_argumentacion.md) para tablas completas, tesis/antítesis/síntesis y métricas detalladas de los modelos de Unidad 2.
