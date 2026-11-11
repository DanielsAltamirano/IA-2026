# 📊 Corpus Argumentativo: *"¿Quién debe votar?"*

> **Unidad 2 — Inteligencia Artificial (2026)**  
> **Fuente analizada:** [`comentarios_no_todos_pueden_votar.csv`](../comentarios_no_todos_pueden_votar.csv) (`N = 1,500` registros)  
> **Artefactos del corpus:** [`corpus_enriquecido.csv`](../corpus/corpus_enriquecido.csv) · [`corpus_argumentos.jsonl`](../corpus/corpus_argumentos.jsonl) · [`plantillas_canonicas.csv`](../corpus/plantillas_canonicas.csv) · [`diccionario_lexico.json`](../corpus/diccionario_lexico.json)

---

## 1. Resumen Ejecutivo: La Paradoja Central del Corpus

El análisis del corpus sobre el debate *"No todos pueden votar"* revela una **divergencia estructural entre el sentir mayoritario de la comunidad y el resultado oficial de la urna**, provocada por la propia regla de restricción que se somete a votación:

| Dimensión analizada | A favor de restringir | En contra / Abrir voto | Neutro / Abstención | Sin permiso (excluidos) |
| :--- | :---: | :---: | :---: | :---: |
| **Sentimiento en comentarios (`N = 1,500`)** | `261` (`17.40%` positivo) | **`689` (`45.93%` negativo)** | `550` (`36.67%` neutro) | — |
| **Postura explícita en texto (`N = 1,500`)** | `261` (`17.40%`) | `272` (`18.13%`) + `417` quejas (`27.80%`) | `344` reglas (`22.93%`) + `206` dudas (`13.73%`) | — |
| **Registro total en urna (`N = 1,500`)** | `243` (`16.20%`) | `196` (`13.07%`) | `257` (`17.13%`) | **`804` (`53.60%`)** |
| **Voto efectivo sin abstención (`n = 439`)** | **`243` (`55.35%`)** | `196` (`44.65%`) | — | — |

![Paradoja Discurso vs Urna](graficas/01_paradoja_discurso_vs_urna.svg)

### ¿Por qué ocurre esta inversión?
1. **Sesgo de exclusión en el censo habilitado:** El `53.60%` de quienes comentan (`804` usuarios) tiene `puede_votar = 0` (`voto = sin_permiso`). Dentro de ese grupo bloqueado se concentra el **`100%` de las quejas (`417/417`)** y el **`39.34%` de quienes están en contra (`107/272`)**, mientras que el **`87.36%` de quienes están a favor (`228/261`)** sí tenía derecho a voto.
2. **El argumento de fondo de los datos:** Aunque en comentarios las expresiones negativas (`689`) superan en `2.64x` a las positivas (`261`), el `100%` de los `804` usuarios bloqueados corresponde a **cuentas no verificadas con mediana de `10` días de antigüedad** (rango `1–32` días), validando al mismo tiempo la preocupación de seguridad anti-bots que motiva la restricción.

---

## 2. Anatomía Lingüística del Corpus y Preprocesamiento

El pipeline [`01_construir_corpus.py`](../src/01_construir_corpus.py) y [`02_analisis_argumentos.py`](../src/02_analisis_argumentos.py) transformó los `1,500` comentarios crudos en un corpus normalizado y auditado:

- **Volumen y compresión:** `1,500` documentos → `344` textos exactos únicos → **`44` plantillas argumentativas canónicas** combinadas con `8` marcadores superficiales (`sin marcador` [328], `pls` [189], `.` [182], `#encuesta` [169], `...` [167], `??` [163], `!` [162], `#voto` [140]).
- **Métricas léxicas (corpus limpio):** `11,367` tokens totales, **`157` palabras únicas** en el vocabulario (`Type-Token Ratio = 0.0138`), longitud media de **`7.58` palabras** por comentario.
- **Preservación de negaciones críticas:** Se filtraron artículos y preposiciones funcionales conservando negaciones y cuantificadores (`no` [687], `todos` [383], `solo` [98], `sí` [86], `sin` [71]), indispensables porque `"no todos pueden votar"` invierte el sentido frente a `"todos los alumnos deberían poder votar"`.

### Distribución por Eje Argumentativo (`eje_argumentativo`)

| Eje argumentativo | Plantillas | Frecuencia (`N=1,500`) | `% Corpus` | `puede_votar=1` | `puede_votar=0` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fricción técnica y opacidad** | 13 | `433` | `28.87%` | `105` | `328` |
| **Legitimidad democrática e inclusión** | 8 | `296` | `19.73%` | `132` | `164` |
| **Verificación e identidad activa** | 6 | `192` | `12.80%` | `114` | `78` |
| **Seguridad anti-bots** | 5 | `177` | `11.80%` | `135` | `42` |
| **Antigüedad mínima (>30 días)** | 5 | `172` | `11.47%` | `71` | `101` |
| **Integridad y reglas del foro** | 4 | `129` | `8.60%` | `106` | `23` |
| **Pertenencia estudiantil / nuevo ingreso** | 3 | `101` | `6.73%` | `33` | `68` |

![Ejes Argumentativos por Permiso](graficas/02_ejes_argumentativos_por_permiso.svg)

---

## 3. Reglas Implícitas de Elegibilidad y Auditoría de Calidad

![Embudo de Elegibilidad](graficas/03_embudo_elegibilidad.svg)

![Distribución de Antigüedad](graficas/05_antiguedad_y_elegibilidad.svg)

El cruce entre `puede_votar`, `cuenta_verificada` y `dias_cuenta` muestra cómo opera el filtro real de la plataforma frente a lo que dicen las reglas en los comentarios:

1. **Verificación = acceso garantizado (`560/560`):** El `100%` de las cuentas verificadas puede votar, incluso `9` cuentas nuevas de entre `1` y `26` días.
2. **Antigüedad sin verificación (`136/940`):** Las cuentas no verificadas requieren antigüedad para votar (mediana `841.5` días entre habilitadas frente a `10.0` días entre bloqueadas).
3. **Anomalías e inconsistencias auditadas:**
   - **`5` cuentas frontera (`31–32` días) bloqueadas:** `@user_0198` (`32d`), `@user_0246` (`31d`), `@user_0446` (`32d`), `@user_0489` (`31d`), `@user_0759` (`32d`). Contradicen la regla textual *"para votar necesitas más de 30 días de antigüedad"* (`P08`).
   - **`1` anomalía sin antigüedad ni verificación habilitada:** `@user_0183` (`dias_cuenta = 1`, `cuenta_verificada = 0`, `puede_votar = 1`, votó `abrir_voto_a_todos`).
   - **`33` contradicciones texto vs. permiso:** Usuarios con `puede_votar = 1` que comentan `"yo pago inscripción y no puedo votar absurdo"` (`20` casos, ej. `@user_0017`) o `"el botón de votar está gris qué significa"` (`13` casos, ej. `@user_0114`).
   - **`33` bloqueados que respaldan el bloqueo:** Usuarios con `puede_votar = 0` (`sin_permiso`) clasificados en `a_favor_restriccion` (ej. `@user_0018`, `23d`).

---

## 4. Fundamentación de Argumentos: *"¿Quién debe votar?"*

A continuación se organizan los argumentos extraídos directamente del corpus (frecuencias, citas textuales por ID de plantilla y huella TF-IDF) para sostener el debate ante la audiencia.

![Huella Léxica TF-IDF](graficas/04_tfidf_terminos_postura.svg)

### 4.1 Postura A — Tesis a Favor de Restringir el Voto (Verificados o Veteranos)

**Tesis central:** *El voto debe restringirse a cuentas verificadas o con antigüedad probada para preservar la integridad estadística frente a bots y cuentas recién creadas.*

- **Argumento A1 — Riesgo tangible de manipulación por bots (`177` menciones en `seguridad_antibots`):**
  - *Evidencia textual:* `"sin filtro de voto gana quien tenga más bots"` (`P11`, `40` menciones), `"está bien que no todos puedan votar así evitan bots"` (`P22`, `33`), `"mejor pocos votos reales que mil votos falsos"` (`P23`, `33`), `"si dejan votar a cualquiera manipulan la encuesta"` (`P37`, `27`), `"si eres sospechoso de bot no te dejan votar"` (`P06`, `44`).
  - *Respaldo cuantitativo:* El `53.60%` de toda la actividad (`804` comentarios) proviene de cuentas **no verificadas con mediana de `10` días** (`429` tienen apenas `1–10` días). Sin filtro, ese segmento superaría en volumen a los `560` usuarios verificados (`37.33%`).
- **Argumento A2 — Protección de la validez y consenso entre votantes activos (`129` menciones en `integridad_y_reglas`):**
  - *Evidencia textual:* `"la restricción de voto protege el resultado"` (`P19`, `35`), `"limitar el voto es necesario en este foro"` (`P21`, `34`), `"concuerdo: no todos deben poder votar aquí"` (`P28`, `31`).
  - *Respaldo cuantitativo:* Entre quienes ejercieron un voto efectivo (`n = 439`), **`55.35%` (`243` votos)** respaldó mantener la restricción (`a_favor_de_restringir`) frente a `44.65%` (`196`). Incluso `33` usuarios bloqueados (`puede_votar = 0`) coincidieron con esta postura.
- **Argumento A3 — Criterio de identidad institucional sobre apertura ciega (`192` menciones en `verificacion_identidad`):**
  - *Evidencia textual:* `"apoyo que solo voten cuentas verificadas"` (`P35`, `28`), `"staff y alumnos verificados sí pueden votar"` (`P27`, `32`), `"hay que tener correo institucional para votar"` (`P29`, `31`), `"solo alumnos activos del semestre pueden votar"` (`P16`, `38`).
  - *Respaldo cuantitativo:* La verificación (`cuenta_verificada = 1`) garantiza `100%` de elegibilidad (`560/560`) sin importar los días de la cuenta.

### 4.2 Postura B — Tesis a Favor de Abrir el Voto a Todos (Sufragio Universal Comunitario)

**Tesis central:** *La restricción actual invalida la legitimidad de la encuesta al excluir a más de la mitad de la comunidad estudiantil, incluidos alumnos inscritos y de nuevo ingreso.*

- **Argumento B1 — Sesgo de selección que invierte el resultado (`296` menciones en `legitimidad_democratica`):**
  - *Evidencia textual:* `"todos los alumnos deberían poder votar"` (`P03`, `46`), `"excluir gente del voto es antidemocrático"` (`P12`, `39`), `"la regla de no todos pueden votar discrimina"` (`P14`, `38`), `"abrir el voto a todos haría más legítima la encuesta"` (`P18`, `36`), `"si no todos pueden votar la encuesta no es válida"` (`P09`, `41`), `"no es justo que no todos puedan votar"` (`P15`, `38`).
  - *Respaldo cuantitativo:* Al bloquear a `804` participantes (`53.60%`), la encuesta deja fuera al **`100%` de `queja` (`417`)** y al **`39.34%` de `en_contra_restriccion` (`107`)**. En términos de opinión total, el sentimiento negativo (`689`, `45.93%`) duplica con creces al positivo (`261`, `17.40%`).
- **Argumento B2 — Derecho de pertenencia estudiantil e inclusión de nuevo ingreso (`101` menciones en `pertenencia_estudiantil`):**
  - *Evidencia textual:* `"soy alumno y aun asi no puedo emitir voto"` (`P02`, `46`), `"yo pago inscripción y no puedo votar absurdo"` (`P32`, `30`), `"esto silencia a los de nuevo ingreso"` (`P39`, `25`).
  - *Respaldo cuantitativo:* La mayoría de las cuentas recientes (`<= 30` días) coincide con el perfil de estudiantes de nuevo ingreso; bloquear por antigüedad confunde a alumnos reales recién inscritos con bots.
- **Argumento B3 — Opacidad operativa y fallos de implementación (`433` menciones en `friccion_y_opacidad`):**
  - *Evidencia textual:* `"quiero votar y la plataforma me bloquea"` (`P01`, `46`), `"me sale error 403 al intentar votar"` (`P04`, `45`), `"quién sí puede votar entonces"` (`P25`, `33`), `"el botón de votar está gris qué significa"` (`P43`, `23`).
  - *Respaldo cuantitativo:* Existen `5` usuarios con `31–32` días bloqueados pese al umbral anunciado de 30 días, `1` usuario de `1` día no verificado sí habilitado (`@user_0183`) y `33` casos donde usuarios con `puede_votar = 1` reportan bloqueo o botón gris.

### 4.3 Síntesis Basada en Datos: ¿Quién debe votar según la evidencia?

Los datos muestran una **falsa dicotomía** entre *"bloquear arbitrariamente por días"* y *"abrir sin control alguno"*:

1. **No se debe abrir el voto de forma anónima sin validación:** `429` comentarios provienen de cuentas no verificadas de `1–10` días; sin identidad verificada, el riesgo de manipulación por bots es real.
2. **Tampoco se debe excluir por antigüedad (`> 30` días) a alumnos verificables:** El propio corpus demuestra que cuando `cuenta_verificada = 1`, **el `100%` puede votar desde el día 1** (`9` cuentas verificadas con `1–26` días votaron sin problema).
3. **Criterio recomendado para la institución / plataforma:**
   - **Quién sí debe votar:** Todo alumno activo y miembro del staff con **correo institucional / verificación de identidad en 1 paso**, sin penalizar a cuentas de nuevo ingreso (`<= 30` días).
   - **Corrección operativa obligatoria:** Unificar la regla técnica (eliminar la brecha de `31–32` días y la anomalía `@user_0183`) y sustituir los errores `403` / botón gris por un indicador claro de verificación antes de cerrar la urna.

---

## 5. Evaluación con Modelos de Unidad 2 (Árbol de Decisión vs. MLP)

El script [`03_modelos_nlp.py`](../src/03_modelos_nlp.py) conecta este corpus con los modelos vistos en la Unidad 2 y aporta una lección metodológica clave sobre **Data Leakage en corpus basados en plantillas**:

![Modelos Unidad 2: StratifiedKFold vs GroupKFold](graficas/06_modelos_leakage_vs_groupkfold.svg)

| Modelo (`TF-IDF` unigramas + bigramas) | `StratifiedKFold` (con fuga de plantillas) | `GroupKFold` por `plantilla_id` (sin fuga) | Lectura técnica |
| :--- | :---: | :---: | :--- |
| **Árbol de Decisión (`max_depth=12`)** | Acc `1.0000` · F1 `1.0000` | Acc `0.2523` · F1 `0.1879` | Al repetirse las `44` plantillas ~34 veces cada una, el split aleatorio memoriza frases exactas; sin fuga, las `8–10` plantillas por clase no bastan para generalizar a vocabulario inédito. |
| **Perceptrón Multicapa (`MLPClassifier 64-32`)** | Acc `1.0000` · F1 `1.0000` | Acc `0.3045` · F1 `0.2331` | Mismo fenómeno de fuga en K-Fold aleatorio; en `GroupKFold` supera ligeramente al árbol (`+5.2` pts) por mayor suavidad sobre combinaciones TF-IDF, pero sigue limitado por la baja diversidad sintáctica (`157` palabras). |

### Reglas Interpretables Extraídas Automáticamente por Árboles de Decisión
1. **Clasificación de texto (`max_depth=5`):** El primer nodo raíz del árbol detecta el marcador personal de queja (`me > 0.097` → `queja`), seguido por negaciones y cuantificadores (`no`, `todos`, `de voto`, `pueden votar`).
2. **Auditoría de la regla de elegibilidad (`puede_votar`, `Accuracy = 99.93%` / `1,499/1,500`):**
   ```text
   |--- dias_cuenta <= 42.0
   |   |--- cuenta_verificada <= 0.5  -> class: 0 (bloqueado, 804 casos; único error: @user_0183)
   |   |--- cuenta_verificada >  0.5  -> class: 1 (habilitado desde el día 1)
   |--- dias_cuenta >  42.0            -> class: 1 (veteranos habilitados aun sin verificar)
   ```
   El árbol descubre automáticamente que la frontera efectiva de los datos está por encima de `32` días (`<= 42.0` en el corte del árbol) y no en los `30` días que repiten los comentarios de los usuarios.

---

## 6. Concordancias Clave en Contexto (KWIC)

Muestra de concordancias extraídas de [`diccionario_lexico.json`](../corpus/diccionario_lexico.json) para ilustrar cómo cambia el sentido según el contexto inmediato:

| Palabra pivote | Contexto izquierdo | Pivote | Contexto derecho | Categoría (`Plantilla`) |
| :--- | :--- | :---: | :--- | :--- |
| **`todos`** | `está bien que no` | **todos** | `puedan votar así evitan bots` | `a_favor_restriccion` (`P22`) |
| **`todos`** | `abrir el voto a` | **todos** | `haría más legítima la encuesta` | `en_contra_restriccion` (`P18`) |
| **`todos`** | `no es justo que no` | **todos** | `puedan votar` | `queja` (`P15`) |
| **`bots`** | `sin filtro de voto gana quien tenga más` | **bots** | — | `a_favor_restriccion` (`P11`) |
| **`verificadas`** | `apoyo que solo voten cuentas` | **verificadas** | — | `a_favor_restriccion` (`P35`) |
| **`inscripción`** | `yo pago` | **inscripción** | `y no puedo votar absurdo` | `en_contra_restriccion` (`P32`) |
| **`error`** | `me sale` | **error** | `403 al intentar votar` | `queja` (`P04`) |

---

## 7. Guion Recomendado para la Exposición (10–12 minutos)

1. **Apertura (1.5 min):** Presentar la encuesta *"No todos pueden votar"* (`1,500` comentarios) y preguntar al público quién creen que ganó.
2. **La paradoja (2.5 min):** Mostrar la gráfica `01_paradoja_discurso_vs_urna.svg`: en la urna gana `a_favor_de_restringir` (`55.35%`), pero en el discurso gana el rechazo (`45.93%` negativo vs `17.40%` positivo) porque el `53.60%` quedó fuera sin permiso.
3. **Ingeniería del Corpus y auditoría (2.5 min):** Explicar la compresión de `1,500` textos a `44` plantillas base, por qué no eliminamos `"no"` ni `"todos"` como *stopwords*, y las anomalías detectadas (`5` casos `31–32d`, `@user_0183` y `33` contradicciones).
4. **Debate con evidencia + IA de Unidad 2 (3.5 min):** Exponer las 2 posturas con citas exactas (`P11`, `P23`, `P03`, `P32`) y mostrar cómo `StratifiedKFold` da `100%` engañoso frente al `25.2%–30.5%` real de `GroupKFold`, más el árbol de reglas que descubre la política real de `dias_cuenta` y `cuenta_verificada`.
5. **Conclusión (1.5 min):** Cerrar con la síntesis híbrida: **sí debe haber filtro de identidad (correo institucional verificado), pero no exclusión ciega por antigüedad ni reglas opacas**.
