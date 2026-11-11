# ☄️ Corpus de Debate: Cometa Interestelar `3I/ATLAS` (`"31/ATLAS"`) — Evidencia Científica vs. Desinformación

> **Unidad 2 — Inteligencia Artificial (2026)**  
> **Dataset base:** [`noticias_3i_atlas.csv`](../noticias_3i_atlas.csv) (`N = 192` documentos únicos: `96` verdaderos y `96` falsos)  
> **Artefactos generados:** [`corpus_enriquecido.csv`](../corpus/corpus_enriquecido.csv) · [`corpus_atlas.jsonl`](../corpus/corpus_atlas.jsonl) · [`taxonomia_narrativas.csv`](../corpus/taxonomia_narrativas.csv) · [`diccionario_lexico.json`](../corpus/diccionario_lexico.json) · [`resultados_modelos.json`](../corpus/resultados_modelos.json)

---

## 1. Resumen Ejecutivo y Hallazgo Lingüístico Central

El `1 de julio de 2025`, el telescopio de rastreo **ATLAS** en **Río Hurtado (Región de Coquimbo, Chile)** detectó al objeto `A11pl3Z`, confirmado poco después como el cometa interestelar **`C/2025 N1 (ATLAS)` / `3I/ATLAS`**: apenas el tercer visitante confirmado procedente de fuera del Sistema Solar tras `1I/'Oumuamua` (2017) y `2I/Borisov` (2019). Su rápida viralización en redes generó un ecosistema intenso de desinformación que constituye el caso de estudio perfecto para debatir en clase cómo distinguir divulgación científica de noticias falsas y cómo modelarlo con PLN y algoritmos de Unidad 2.

| Dimensión del Corpus | Noticias Verificadas (`verdadera`) | Noticias Falsas (`falsa`) | Total / Contraste |
| :--- | :---: | :---: | :--- |
| **Volumen balanceado** | `96` (`50.0%`) | `96` (`50.0%`) | `192` textos únicos (`192` títulos y cuerpos distintos) |
| **Cobertura temática** | `12` narrativas (`C01`–`C22` pares) | `12` narrativas (`C03`–`C24` impares/pares) | `24` narrativas en `6` ejes dialécticos (`32` docs/eje) |
| **Uso de errata `"31/ATLAS"`** | `12.5%` (`12/96`, solo para aclarar/desmentir) | **`78.1%` (`75/96`)** | **`6.25×` más frecuente en desinformación** |
| **Uso correcto `"3I/ATLAS"`** | **`88.5%` (`85/96`)** | `21.9%` (`21/96`) | Token diferenciador n.º 1 en TF-IDF (`+0.0565`) |
| **Dato cuantitativo físico** | **`14.6%` (`14/96`)** | **`0.0%` (`0/96`)** | `UA`, `km/s`, `GHz`, `MHz`, `millones de km` |
| **Léxico de evidencia científica** | **`29.2%`** | `11.5%` | Espectroscopía, hidroxilo, efemérides, precovery |
| **Léxico de refutación / fact-check** | **`25.0%`** | `1.0%` | `falso`, `desmienten`, `deepfake`, `ninguna` |
| **Clickbait / alarma / exclamación** | `14.6%` clickbait citado · **`0.0%` (`!`)** | **`38.5%` clickbait · `17.7%` (`!`)** | Incluye `14` fact-checks citando bulos y `75` bulos sobrios |

![Estructura del Corpus 3I/ATLAS](graficas/01_estructura_corpus_y_veracidad.svg)

### El misterio resuelto de `"31/ATLAS"` vs. `3I/ATLAS`

Una peculiaridad real de la actividad en clase —y de las búsquedas en internet— es escribir **`"31/ATLAS"`** o **`"cometa 31/ atlas"`** en lugar de **`3I/ATLAS`**. En tipografías *sans-serif* (usadas en TikTok, X/Twitter, YouTube o lecturas OCR automáticas), la letra **`I`** mayúscula de *Interestelar* luce casi idéntica al dígito **`1`**.

El análisis del corpus demuestra que esa confusión no es anecdótica:
- **`72` de `96` noticias falsas (`75.0%`)** emplean exclusivamente la errata **`"31/ATLAS"`** (más `3` que combinan ambas = **`78.1%`**), e incluso edifican mitos sobre un supuesto *"código 31"* o *"30 naves previas"* (`C19`).
- En contraste, **`75` de `96` notas verdaderas (`78.1%`)** usan exclusivamente **`3I/ATLAS`**, y otras `10` (`10.4%`) mencionan ambas grafías expresamente para corregir el error o refutar titulares virales (`C18`, `C21`).

![Nomenclatura 3I vs 31](graficas/02_nomenclatura_3I_vs_31.svg)

> **Nota metodológica de procedencia (`origen_registro`):** Todos los registros verdaderos (`corpus_curado_hecho_documentado`) documentan hechos astronómicos y verificaciones reales de `2025–2026` (ATLAS Chile `1 jul 2025`, precovery ZTF/Rubin, Hubble, JWST NIRSpec, SPHEREx, MeerKAT, VLT, campaña multi-sonda NASA/ESA de noviembre de `2025`, Breakthrough Listen en Green Bank el `18 dic 2025`, Verificado MX, Maldita.es, Newtral.es, Chequeado y Boatos.org). Los registros falsos (`corpus_curado_bulo_documentado`) reconstruyen las narrativas de desinformación documentadas públicamente sobre el cometa en español sin inventar URLs ni atribuir citas textuales fabricadas a medios concretos.

---

## 2. Anatomía Léxica, Retórica y Ciclo Temporal del Debate

El script [`01_construir_corpus.py`](../src/01_construir_corpus.py) y [`02_analisis_debate.py`](../src/02_analisis_debate.py) procesaron las `192` noticias (`titulo + texto`) bajo un esquema diseñado para **conservar negaciones críticas y designaciones astronómicas**:

- **Volumen léxico (`corpus_enriquecido.csv`):** `8,669` tokens limpios totales, `2,678` palabras únicas (`2,606` de contenido), Type-Token Ratio global de `0.3089` (`0.3560` en verdaderas vs. `0.3844` en falsas) y longitud media de `45.15` palabras (`47.46` verdaderas vs. `42.84` falsas).
- **Tokens atómicos y negaciones preservadas:** Se normalizaron `3I/ATLAS` → `3i_atlas`, `31/ATLAS` → `31_atlas`, `C/2025 N1` → `c_2025_n1`, `D/H` → `razon_dh` y `km/s` → `km_s`, preservando stopwords con carga veritativa (`no`, `ni`, `sin`, `falso`, `ninguna`) para que `"no es una nave"` no colapse léxicamente en `"es una nave"`.

![Marcadores Retóricos](graficas/03_marcadores_retoricos_veracidad.svg)

### Vocabulario Discriminante (Unigramas, Bigramas y TF-IDF)

1. **Top vocabulario en noticias verdaderas:** Unigramas `3i_atlas` (`117`), `cometa` (`42`), `interestelar` (`26`), `no` (`23`), `solar` (`20`), `sin` (`19`), `ni` (`16`), `millones` (`14`), `kilómetros` (`14`); bigramas **`cometa 3i_atlas` (`10`), `millones kilómetros` (`10`), `río hurtado` (`10`), `green bank` (`8`), `dióxido carbono` (`5`), `defensa planetaria` (`4`)**.
2. **Top vocabulario en noticias falsas:** Unigramas `31_atlas` (`136`), `cometa` (`54`), `3i_atlas` (`37`), `objeto` (`22`), `habrían` (`10`), `nave` (`8`); bigramas **`cometa 31_atlas` (`44`), `objeto 31_atlas` (`15`), `visitante 31_atlas` (`7`), `estación espacial` (`4`), `31_atlas habría` (`3`)**.
3. **Diferencia media de TF-IDF (`04_tfidf_verdadera_vs_falsa.svg`):** Hacia la clase **verdadera** sobresalen `3i_atlas` (`+0.0565`), `interestelar` (`+0.0288`), `ni` (`+0.0215`), `kilómetros` (`+0.0203`), `virales` (`+0.0196`, usada al citar y desmontar videos virales), `sin` (`+0.0178`) y `millones kilómetros` (`+0.0165`). Hacia la clase **falsa** destacan `31_atlas` (`+0.1088`), `cometa 31_atlas` (`+0.0529`), `objeto 31_atlas` (`+0.0244`), `antes` (`+0.0216`, típico de *"antes de que lo borren"*), `habrían` (`+0.0198`, condicional especulativo) y `estela` (`+0.0154`).

![TF-IDF Verdadera vs Falsa](graficas/04_tfidf_verdadera_vs_falsa.svg)

### Evolución Temporal (Julio 2025 – Febrero 2026)

El flujo mensual de publicaciones reproduce cómo la desinformación **aprovecha los hitos observacionales reales** como disparadores de pánico:
- **Julio–Septiembre 2025:** Tras el hallazgo en Chile (`1 jul`, `8` verdaderas vs. `6` falsas), los rumores crecen con el seguimiento de `JWST`/`SPHEREx` (`agosto: 5 vs. 7`, `septiembre: 4 vs. 9`).
- **Octubre 2025 (`19` verdaderas vs. `24` falsas):** Pico de bulos sobre impacto/apagón alrededor de la aproximación a Marte (`~0.20 UA`), la detección de OH en MeerKAT y el **perihelio del `29 de octubre`** (`~1.36 UA`).
- **Noviembre 2025 (`28` verdaderas vs. `27` falsas):** Máxima densidad del debate durante el *shutdown* estadounidense, la rueda de prensa multi-sonda de NASA y la ola de *deepfakes* atribuidos a científicos.
- **Diciembre 2025 (`19` verdaderas vs. `20` falsas):** Paso más cercano a la Tierra a **`~1.8 UA` (`270 millones de km`)** y escaneo de radio con **Green Bank (`18 dic`)**, seguido de un descenso drástico de bulos en **enero–febrero 2026 (`9 vs. 3` y `4 vs. 0`)** al comprobarse que no ocurrió ninguna catástrofe.

![Línea Temporal](graficas/05_linea_temporal_hechos_vs_bulos.svg)

---

## 3. Matriz del Debate en 6 Ejes (`C01`–`C24`) con Evidencia Textual

Cada uno de los `6` ejes enfrenta `2` narrativas científicas/verificadas (`16` documentos) contra `2` narrativas de desinformación (`16` documentos). La tabla siguiente resume los argumentos clave listos para exponer:

| Eje de Debate | Postura Desinformación (`falsa`, `C..` y `#id`) | Evidencia Científica (`verdadera`, `C..` y `#id`) | Verificación Clave para Clase |
| :--- | :--- | :--- | :--- |
| **1. Naturaleza cometaria vs. nave artificial** | **`C03` (`#17`, `#19`, `#22`):** Afirma *"casco metálico con reactores"* (`#17`), *"maniobra Oberth detrás del Sol"* (`#19`) y *"estructura cilíndrica con ventanas"* (`#22`); **`C04` (`#25`, `#28`, `#31`):** *"platino y oro"*, *"reactor de fusión fría"*, *"campo antigravitatorio"*. | **`C01` (`#1`–`#8`):** **MeerKAT** detectó absorción de radicales **hidroxilo (`OH`)** (`#1`); **JWST** y **SPHEREx** midieron `H₂O`, `CO₂`, `CO`, metano y razón récord **D/H** (`#2`–`#4`); **VLT** halló níquel neutro (`#5`). **`C02` (`#9`–`#16`):** **Hubble** observó coma polvorienta (`<5.6 km`, `#9`) y desgasificación térmica clásica (`#11`, `#14`). | El vapor de níquel, los chorros no gravitacionales y la anticola geométrica (`#13`) son procesos naturales bien medidos; no existe ningún reactor ni fuselaje. |
| **2. Órbita segura (`1.8 UA`) vs. impacto y apagón** | **`C07` (`#49`, `#53`, `#54`):** Alega cambio brusco rumbo al Atlántico (`#49`), *"70% de probabilidad de impacto en Chile"* (`#54`) o paso rasante el `19 dic` (`#53`). **`C08` (`#57`–`#64`):** *"ONU/NASA activan Defensa Planetaria secreta"* (`#57`) y **"apagón global de internet y electricidad"** (`#58`, `#60`). | **`C05` (`#33`–`#40`):** Órbita hiperbólica abierta (`e > 6`, `~58–68 km/s`), encuentro con Marte a `0.20 UA` (`~30M km`, `#35`) y paso mínimo por la Tierra a **`1.8 UA` (`~270 millones de km`, `#33`, `#36`, `#38`)**. **`C06` (`#41`–`#48`):** Circulares **IAWN** son calibración astrométrica abierta (`#41`, `#42`); **Maldita.es** descartó mecanismo físico de apagón (`#45`). | **`1.8 UA` equivale a casi el doble de la distancia Tierra–Sol (`~700×` Tierra–Luna)**; nunca figuró en la escala de Torino ni provocó cortes eléctricos. |
| **3. Campaña multi-sonda vs. censura y montajes IA** | **`C11` (`#81`, `#82`, `#86`, `#88`):** Presenta el *shutdown* de EE. UU. como *"cortina de humo"* (`#81`), *"borrado de fotos HiRISE"* (`#82`) o *"apagado del Hubble"* (`#86`). **`C12` (`#89`–`#96`):** Fotos *"borrosas CGI"* (`#89`), falsas capturas HD de anillos (`#90`), tamaño de Luna llena (`#94`) y clips de microbios reciclados (`#91`). | **`C09` (`#65`–`#72`):** Briefing público NASA nov-2025 con **`12` misiones** (**MRO/HiRISE**, **ESA ExoMars TGO**, **MAVEN**, **Lucy**, **Psyche**, **Juice**, **SOHO**, **Perseverance**, **Parker WISPR**). **`C10` (`#73`–`#80`):** El límite de difracción angular hace que `<5 km` a decenas de millones de km mida `<1 píxel` (`#75`); miles de amateurs subieron fotos reales al **MPC** (`#77`). | Mientras el cierre federal pausaba boletines de NASA, **ESA, ESO, ATLAS Chile y aficionados** publicaron datos diarios en repositorios abiertos (`#74`, `#80`). |
| **4. Escaneo SETI nulo vs. *deepfakes* y tergiversación** | **`C15` (`#113`–`#120`):** Voces clonadas con IA de **Michio Kaku** (`#113`), **Brian Cox** (`#114`), **Avi Loeb** (`#115`) y **Neil deGrasse Tyson** (`#117`), más *"pulso interceptado en Green Bank"* (`#118`). **`C16` (`#121`–`#128`):** Tergiversa a *"Harvard concluye nave hostil"* (`#121`) y falsa *"Escala Loeb nivel 8"* (`#123`). | **`C13` (`#97`–`#104`):** **Breakthrough Listen (Green Bank `100 m`, `18 dic 2025`, `1–12 GHz`)** y **Allen Telescope Array (ATA)** registraron **cero tecnofirmas** (`#97`–`#99`); solo líneas naturales de `OH` en `1665/1667 MHz` (`#101`). **`C14` (`#105`–`#112`):** Brian Cox y verificadores desmintieron los audios clonados (`#105`–`#108`). | Las hipótesis especulativas individuales no representan consenso de Harvard; tras resultar nulos los escaneos sensibles (`#99`), prevalece el modelo cometario. |
| **5. Descubrimiento en Chile (`3I`) vs. mito `"31/ATLAS"`** | **`C19` (`#145`–`#152`):** Inventa *"30 objetos alienígenas previos"* (`#145`), *"código militar ATLAS-31"* (`#146`), *"profecía de Halloween/Biblia"* (`#147`, `#151`) o *"cambio secreto de nombre 31→3I"* (`#148`). **`C20` (`#153`–`#160`):** *"Astrónomo desaparecido en Río Hurtado"* (`#153`), *"ejército cerca Coquimbo"* (`#156`). | **`C17` (`#129`–`#136`):** Descubierto el **`1 de julio de 2025` en Río Hurtado, Chile** (`A11pl3Z`, `#129`, `#133`), con *precovery* de archivo del **`14 jun` (ZTF)** y **`21 jun` (Vera C. Rubin)** (`#130`, `#131`). **`C18` (`#137`–`#144`):** **Verificado MX, Maldita.es y Newtral.es** explican que `3I` = *3.er Interestelar* y `31/ATLAS` proviene de fuentes sin serifas y errores OCR (`#137`, `#139`, `#142`). | El archivo público del **MPC (`W68`)** conserva todas las mediciones desde junio–julio; la errata `"31"` delata copia acrítica sin consultar el catálogo oficial. |
| **6. *Fact-checking* contextual vs. bulo sobrio/viral** | **`C23` (`#177`–`#184`):** **Caso difícil clave** — imita artículos académicos sobrios (*"Evaluación astrométrica alternativa..."*, *"Revisión espectral níquel-titanio..."*, `media_clickbait = 0.0`, `exclamaciones = 0.0`) con citas sin DOI. **`C24` (`#185`–`#192`):** Clickbait emocional extremo (*"NO QUISIERON QUE VIERAS ESTO"*, *"portal energético"*). | **`C21` (`#161`–`#168`):** *Fact-checks* directos que **citan la frase del bulo para desmentirla** (`#161` nave nodriza, `#162` apagón global, `#163` IAWN, `#164` deepfakes, `#166` microbios). **`C22` (`#169`–`#176`):** Guías de verificación (`MPC` + `JPL` + `DOI`) y enseñanza PLN sobre contexto de negación (`#170`, `#171`). | El tono sobrio (`C23`) engaña al ojo humano y a clasificadores léxicos simples si no se auditan citas falsables (`DOI`/archivos públicos). |

---

## 4. Concordancias en Contexto (KWIC): Cómo Cambia el Sentido

Extraídas de [`diccionario_lexico.json`](../corpus/diccionario_lexico.json), estas concordancias ilustran ante la audiencia por qué las palabras aisladas son insuficientes sin su contexto izquierdo/derecho:

| Pivote | Contexto Izquierdo | Pivote | Contexto Derecho | Clase (`Caso #id`) |
| :--- | :--- | :---: | :--- | :--- |
| **`3i_atlas`** | `y agua en la coma de` | **3i_atlas** | `el espectrógrafo nirspec del jwst analizó` | `verdadera` (`C01 #2`) |
| **`3i_atlas`** | `detectan estructura cilíndrica perfecta dentro de` | **3i_atlas** | `con ventanas iluminadas y temperatura de` | `falsa` (`C03 #22`) |
| **`31_atlas`** | `no se llama` | **31_atlas** | `sino 3i_atlas la tercera letra es` | `verdadera` (`C18 #137`) |
| **`31_atlas`** | `urgente el cometa` | **31_atlas** | `es en realidad una nave nodriza` | `falsa` (`C03 #17`) |
| **`nave`** | `que el cometa 3i_atlas sea una` | **nave** | `nodriza extraterrestre o amenace con impacto` | `verdadera` (`C21 #161` — *fact-check*) |
| **`nave`** | `cometa 31_atlas es en realidad una` | **nave** | `nodriza extraterrestre entrando al sistema solar` | `falsa` (`C03 #17` — *bulo*) |
| **`apagón`** | `cometa 3i_atlas vaya a provocar un` | **apagón** | `global o corte de internet pese` | `verdadera` (`C21 #162` — *desmentido*) |
| **`apagón`** | — | **apagón** | `global inminente la cola magnética del` | `falsa` (`C08 #58` — *bulo*) |
| **`hidroxilo`** | `radiotelescopio meerkat detecta radicales` | **hidroxilo** | `en el cometa interestelar 3i_atlas observaciones` | `verdadera` (`C01 #1`) |
| **`desgasificación`** | `por el sol ese efecto de` | **desgasificación** | `explica con precisión física las desviaciones` | `verdadera` (`C02 #11`) |
| **`desgasificación`** | `por giro artificial y ausencia de` | **desgasificación** | `convencional durante la aproximación interna` | `falsa` (`C23 #177` — *bulo sobrio*) |

---

## 5. Evaluación con Modelos de Unidad 2 (`Árbol de Decisión` vs. `MLPClassifier`)

En [`03_modelos_clasificacion.py`](../src/03_modelos_clasificacion.py) se evaluaron clasificadores binarios (`0 = verdadera`, `1 = falsa`) excluyendo intencionalmente `fuente_referencia` y `formato` para evitar fuga de metadatos editoriales. Además de `StratifiedKFold (k=6)`, se aplicó **`StratifiedGroupKFold (k=6)` agrupado por `caso_id` (`C01`–`C24`)**, obligando al modelo a clasificar **narrativas y bulos completamente inéditos** que nunca vio durante el entrenamiento.

![Modelos Unidad 2 Detección de Bulos](graficas/06_modelos_deteccion_bulos.svg)

| Conjunto de Rasgos | Modelo | `StratifiedKFold` Acc (`± std`) | `StratifiedKFold` F1-Macro | `StratifiedGroupKFold` (`caso_id`) Acc (`± std`) | `StratifiedGroupKFold` F1-Macro | Lectura Técnica |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Solo Retórica (`9` cols)** | Árbol (`max_depth=8`) | `0.8490` (`±0.0753`) | `0.8472` | `0.8542` (`±0.0429`) | `0.8527` | Muy estable: la nomenclatura `3I/31` + marcadores retóricos no depende del tema particular. |
| **Solo Retórica (`9` cols)** | `MLP (64, 32)` | `0.8646` (`±0.0642`) | `0.8632` | `0.8542` (`±0.0466`) | `0.8527` | Combina suavemente ausencia de unidades cuantitativas con errata y tono. |
| **Solo TF-IDF (`1,2`-gramas)** | Árbol (`max_depth=8`) | `0.7760` (`±0.0708`) | `0.7743` | `0.7448` (`±0.0582`) | `0.7412` | Se sobreajusta a palabras específicas de una narrativa y pierde al cambiar de `caso_id`. |
| **Solo TF-IDF (`1,2`-gramas)** | `MLP (64, 32)` | `0.8438` (`±0.0403`) | `0.8422` | `0.7604` (`±0.1062`) | `0.7593` | Cae `-8.3` pts entre narrativas nuevas por depender solo de vocabulario temático. |
| **Híbrido (`TF-IDF + Retórica`)** | Árbol (`max_depth=8`) | `0.8281` (`±0.0393`) | `0.8272` | `0.7500` (`±0.0571`) | `0.7479` | Las particiones rígidas del árbol en alta dimensión sufren alta varianza entre grupos. |
| **Híbrido (`TF-IDF + Retórica`)** | **`MLP (64, 32)`** | **`0.8854` (`±0.0466`)** | **`0.8841`** | **`0.8750` (`±0.0403`)** | **`0.8741`** | **Ganador:** apenas `-1.04` pts al pasar a narrativas inéditas (`168/192` aciertos OOF). |

### Matrices de Confusión y Auditoría de Errores en Narrativas Inéditas (`StratifiedGroupKFold`)

- **Híbrido Árbol:** `[[65, 31], [17, 79]]` (`48/192` errores; `31` falsos positivos sobre noticias verdaderas).
- **Híbrido MLP:** **`[[88, 8], [16, 80]]`** (`24/192` errores; **`91.7%`** de acierto en verdaderas y **`83.3%`** en falsas).

Al auditar los **`24` errores reales del `Híbrido MLP`** sobre narrativas nunca vistas, emergen dos hallazgos didácticos de enorme valor:
1. **`16/16` falsos negativos en noticias falsas son bulos sobrios que escriben `"3I/ATLAS"` correctamente (`usa_variante_31 = 0`, `bulo_sobrio_sin_alarma = 1`):** Por ejemplo, los *preprints* o blogs apócrifos de **`C23`** (`#178` *"Evaluación astrométrica alternativa..."*, `#180` *"Consideraciones técnicas sobre las interrupciones..."*) y notas falsas sin exclamaciones que usan la sigla oficial (`#19`, `#22`, `#114`, `#121`, `#125`). Esto prueba empíricamente el límite del estilo superficial: **cuando un bulo imita la ortografía y la sobriedad académica, hace falta verificación factual externa** (`DOI`, efemérides `JPL`, archivos `MAST/MPC`).
2. **Los *fact-checks* tradicionales (`C21`) resisten la trampa de las palabras sueltas:** De los `8` falsos positivos en clase `verdadera`, `4` pertenecen al caso **`C18`** (`#137`, `#139`, `#142`, `#144`), precisamente artículos educativos donde se repite mucho `'31/ATLAS'` para explicar la errata tipográfica, y **ninguno (`0/8`)** proviene de los desmentidos directos de `C21` (`Verificado MX`, `Maldita.es`, `Newtral.es`, `Chequeado`).

### Reglas Interpretables Extraídas por el Árbol de Decisión (`max_depth=4`)

```text
Árbol Retórico (depth=4):
|--- usa_variante_3i <= 0.50
|   |--- usa_variante_31 <= 0.50
|   |   |--- num_marcadores_clickbait <= 0.50  -> class: 0 (verdadera genérica)
|   |   |--- num_marcadores_clickbait >  0.50  -> class: 1 (falsa)
|   |--- usa_variante_31 >  0.50               -> class: 1 (falsa por errata '31/ATLAS')
|--- usa_variante_3i >  0.50
|   |--- num_exclamaciones <= 1.00             -> class: 0 (verdadera o fact-check sobrio)
|   |--- num_exclamaciones >  1.00             -> class: 1 (falsa alarmista)
```

En el **Árbol Híbrido** sobresalen por importancia `tfidf__31_atlas` (`0.6351`), `tfidf__3i_atlas` (`0.1262`) y `tfidf__virales` (`0.0938`, que rescata hacia `verdadera` los reportes de *fact-checking* que explican *"videos virales aseguran..."* aunque mencionen `31/ATLAS`).

---

## 6. Guion Cronometrado para Exposición en Clase (8–10 minutos)

1. **Apertura y enganche (`1 min` — Diapositiva 1):** Recordar el punto de partida real: el **`1 de julio de 2025` en Río Hurtado, Chile**, el sistema ATLAS detecta un cometa interestelar. Preguntar al grupo: *"¿Cuántos lo vieron en redes escrito como `31/ATLAS`?"* Presentar el corpus (`192` textos únicos, `96` vs `96`, `6` ejes).
2. **Hallazgo `"31/ATLAS"` vs. `3I/ATLAS` (`1.5 min` — Diapositiva 2):** Mostrar `02_nomenclatura_3I_vs_31.svg`: el **`78.1%`** de las noticias falsas reproduce la errata `31` frente al **`12.5%`** de las verdaderas (solo para corregirla). Explicar el origen tipográfico (`I` vs `1`) y cómo se convirtió en mito numerológico (`C19`).
3. **Matriz del Debate en 6 Ejes (`2 min` — Diapositiva 3):** Contrastar la evidencia empírica (**JWST**, **MeerKAT `OH`**, **Hubble `<5.6 km`**, **`1.8 UA = 270M km`**, **`12` misiones NASA/ESA**, **Green Bank `1–12 GHz` nulo**) contra los bulos más virales (nave nodriza, apagón global, *shutdown* como censura, *deepfakes* de Brian Cox / Michio Kaku).
4. **Ciclo Temporal y Marcadores Retóricos (`1.5 min` — Diapositiva 4):** Alternar `05_linea_temporal_hechos_vs_bulos.svg` y `03_marcadores_retoricos_veracidad.svg`: los picos de desinformación siguen los hitos reales (octubre/noviembre/diciembre), los bulos tienen **`0.0%` de datos cuantitativos con unidades físicas** y el `14.6%` de clickbait en notas verdaderas corresponde a *fact-checks* citando el bulo.
5. **Vocabulario TF-IDF y Concordancias KWIC (`1.5 min` — Diapositiva 5):** Mostrar `04_tfidf_verdadera_vs_falsa.svg` y abrir en vivo la pestaña **KWIC** para `"nave"` o `"apagón"`: demostrar por qué conservar `"no"`, `"falso"` y `"desmienten"` evita falsos positivos.
6. **Modelos de Unidad 2 y Demo / Quiz en Vivo (`2 min` — Diapositivas 6 y 7 + Pestaña Quiz):** Presentar `06_modelos_deteccion_bulos.svg`: **`Híbrido MLP` logra `88.5%` (`87.5%` en narrativas inéditas con `StratifiedGroupKFold`)** y auditar sus `24` errores (`16` bulos sobrios que imitan estilo serio, `C23`). Cerrar lanzando `3–5` reactivos del **Quiz de Debate en Vivo** con la clase antes de abrir preguntas con el **Explorador de 192 Noticias**.
