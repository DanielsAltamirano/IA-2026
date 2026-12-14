from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

from motor_catastrofes import (
    BASE_DIR,
    CLASES_CATASTROFES,
    CLASES_ORDENADAS,
    CONFIG_MODELOS,
    DATASET_DIR,
    LABELS_PATH,
    METRICAS_PATH,
    MODELOS_DIR,
    RESULTADOS_DIR,
    GestorDatasetCatastrofes,
    calcular_pesos_clase,
    cargar_arrays_dataset,
    construir_cnn_propia,
    construir_mobilenetv2,
    crear_datasets_tf,
    exportar_a_tflite,
    guardar_json_atomico,
    medir_latencia_tflite,
)

NOMBRES_MOSTRAR: List[str] = [str(CLASES_CATASTROFES[c]["nombre"]) for c in CLASES_ORDENADAS]


def _combinar_historiales(h1: keras.callbacks.History, h2: keras.callbacks.History) -> Dict[str, List[float]]:
    combinado: Dict[str, List[float]] = {}
    for clave in ("accuracy", "val_accuracy", "loss", "val_loss"):
        combinado[clave] = [float(v) for v in h1.history.get(clave, [])] + [
            float(v) for v in h2.history.get(clave, [])
        ]
    return combinado


def _graficar_curvas(
    historial: Dict[str, List[float]],
    titulo: str,
    ruta_salida: Path,
    epoca_finetune: int | None = None,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    epocas = range(1, len(historial.get("accuracy", [])) + 1)

    axes[0].plot(epocas, historial["accuracy"], label="Entrenamiento", color="#0071E3", linewidth=2.2)
    axes[0].plot(epocas, historial["val_accuracy"], label="Validación", color="#30D158", linewidth=2.2)
    if epoca_finetune:
        axes[0].axvline(epoca_finetune + 0.5, color="#FF9F0A", linestyle="--", linewidth=1.4, label="Fine-Tuning")
    axes[0].set_title("Precisión (Accuracy)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=True)

    axes[1].plot(epocas, historial["loss"], label="Entrenamiento", color="#0071E3", linewidth=2.2)
    axes[1].plot(epocas, historial["val_loss"], label="Validación", color="#FF453A", linewidth=2.2)
    if epoca_finetune:
        axes[1].axvline(epoca_finetune + 0.5, color="#FF9F0A", linestyle="--", linewidth=1.4, label="Fine-Tuning")
    axes[1].set_title("Pérdida (Loss)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Loss")
    axes[1].legend(frameon=True)

    fig.suptitle(titulo, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _graficar_matriz_confusion(
    cm: np.ndarray,
    titulo: str,
    ruta_salida: Path,
) -> None:
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=180)
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Proporción por clase", fontsize=9)

    ticks = np.arange(len(NOMBRES_MOSTRAR))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(NOMBRES_MOSTRAR, rotation=28, ha="right", fontsize=9.5)
    ax.set_yticklabels(NOMBRES_MOSTRAR, fontsize=9.5)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            pct = cm_norm[i, j] * 100.0
            color_txt = "white" if cm_norm[i, j] > 0.52 else "#1D1D1F"
            ax.text(
                j, i, f"{val}\n({pct:.0f}%)",
                ha="center", va="center", color=color_txt, fontsize=8.5, fontweight="bold"
            )

    ax.set_ylabel("Clase Real", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Predicción del Modelo", fontsize=10.5, fontweight="bold")
    ax.set_title(titulo, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(ruta_salida, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _graficar_comparativa(resultados: Dict[str, Dict[str, object]], ruta_salida: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    modelos = ["MobileNetV2", "CNN Propia"]
    accs = [float(resultados[m]["test_accuracy"]) * 100.0 for m in modelos]
    f1s = [float(resultados[m]["macro_f1"]) * 100.0 for m in modelos]
    lats = [float(resultados[m]["latencia_tflite_ms"]) for m in modelos]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=180)
    x = np.arange(len(modelos))
    ancho = 0.34

    b1 = axes[0].bar(x - ancho / 2, accs, ancho, label="Accuracy Test (%)", color="#0071E3")
    b2 = axes[0].bar(x + ancho / 2, f1s, ancho, label="Macro F1 (%)", color="#30D158")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(modelos, fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Porcentaje (%)")
    axes[0].set_title("Calidad de Clasificación (Test)", fontsize=11, fontweight="bold")
    axes[0].legend()
    for barra in list(b1) + list(b2):
        h = barra.get_height()
        axes[0].text(barra.get_x() + barra.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")

    b3 = axes[1].bar(x, lats, 0.45, color=["#0A84FF", "#BF5AF2"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(modelos, fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, max(lats) * 1.28 + 5)
    axes[1].set_ylabel("Milisegundos por fotograma (CPU)")
    axes[1].set_title("Velocidad de Inferencia TFLite", fontsize=11, fontweight="bold")
    for barra in b3:
        h = barra.get_height()
        axes[1].text(barra.get_x() + barra.get_width() / 2, h + 0.8, f"{h:.1f} ms", ha="center", fontsize=9.5, fontweight="bold")

    fig.suptitle("Comparativa: MobileNetV2 vs CNN Propia (Fotograma Completo)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ruta_salida, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _evaluar_y_guardar_artefactos(
    nombre_modelo: str,
    modelo: keras.Model,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    historial: Dict[str, List[float]],
    tiempo_entrenamiento: float,
    epoca_finetune: int | None = None,
) -> Tuple[Dict[str, object], str]:
    cfg = CONFIG_MODELOS[nombre_modelo]
    img_size: Tuple[int, int] = cfg["img_size"]  # type: ignore[assignment]
    keras_path: Path = cfg["keras_path"]  # type: ignore[assignment]
    tflite_path: Path = cfg["tflite_path"]  # type: ignore[assignment]

    probs_test = modelo.predict(x_test.astype(np.float32), batch_size=32, verbose=0)
    y_pred = np.argmax(probs_test, axis=1)
    y_test_oh = keras.utils.to_categorical(y_test, num_classes=len(CLASES_ORDENADAS))
    loss_test, acc_keras = modelo.evaluate(x_test.astype(np.float32), y_test_oh, verbose=0)
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred)
    reporte = classification_report(y_test, y_pred, target_names=NOMBRES_MOSTRAR, digits=4)

    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_keras = keras_path.with_suffix(".tmp.keras")
    modelo.save(tmp_keras)
    os.replace(tmp_keras, keras_path)

    exportar_a_tflite(modelo, tflite_path, img_size, x_val=x_val, y_val=y_val)
    lat_ms = medir_latencia_tflite(tflite_path, img_size, repeticiones=30)

    slug = "mobilenetv2" if nombre_modelo == "MobileNetV2" else "cnn_propia"
    _graficar_curvas(
        historial,
        f"Curvas de Entrenamiento — {nombre_modelo}",
        RESULTADOS_DIR / f"curvas_{slug}.png",
        epoca_finetune=epoca_finetune,
    )
    _graficar_matriz_confusion(
        cm,
        f"Matriz de Confusión — {nombre_modelo} (Test Acc: {acc * 100:.1f}%)",
        RESULTADOS_DIR / f"matriz_confusion_{slug}.png",
    )

    resumen = {
        "modelo": nombre_modelo,
        "img_size": list(img_size),
        "test_accuracy": round(acc, 4),
        "test_accuracy_keras": round(float(acc_keras), 4),
        "test_loss": round(float(loss_test), 4),
        "macro_f1": round(f1, 4),
        "tiempo_entrenamiento_s": round(tiempo_entrenamiento, 2),
        "latencia_tflite_ms": round(lat_ms, 2),
        "parametros": int(modelo.count_params()),
        "peso_tflite_mb": round(tflite_path.stat().st_size / (1024 * 1024), 2),
        "actualizado_utc": datetime.now(timezone.utc).isoformat(),
    }
    return resumen, reporte


def main() -> None:
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. Cargando dataset y generando partición estratificada compartida (70/15/15) ===")
    # Cargamos a 224x224 una sola vez y derivamos 128x128 para garantizar exactamente la misma partición
    x_224, y_all = cargar_arrays_dataset(DATASET_DIR, img_size=(224, 224))
    indices = np.arange(len(y_all))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y_all, test_size=0.30, random_state=42, stratify=y_all
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    print(f"Total: {len(y_all)} | Train: {len(idx_train)} | Val: {len(idx_val)} | Test: {len(idx_test)}")
    pesos = calcular_pesos_clase(y_train, len(CLASES_ORDENADAS))

    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    # -------------------- Modelo 1: MobileNetV2 (224x224) --------------------
    print("\n=== 2. Entrenando MobileNetV2 (Transfer Learning + Fine-Tuning) ===")
    x_tr_224, x_va_224, x_te_224 = x_224[idx_train], x_224[idx_val], x_224[idx_test]
    ds_tr_224, ds_va_224 = crear_datasets_tf(x_tr_224, y_train, x_va_224, y_val, batch_size=32)

    t0 = time.perf_counter()
    mobilenet = construir_mobilenetv2(len(CLASES_ORDENADAS), img_size=(224, 224))
    mobilenet.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    h1 = mobilenet.fit(
        ds_tr_224,
        validation_data=ds_va_224,
        epochs=12,
        class_weight=pesos,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        ],
        verbose=1,
    )

    ep_fase1 = len(h1.history.get("accuracy", []))
    pesos_f1 = mobilenet.get_weights()
    val_loss_f1 = float(min(h1.history.get("val_loss", [999.0])))

    base = next(c for c in mobilenet.layers if isinstance(c, keras.Model))
    base.trainable = True
    for capa in base.layers[:-25]:
        capa.trainable = False
    for capa in base.layers:
        if isinstance(capa, layers.BatchNormalization):
            capa.trainable = False

    mobilenet.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    h2 = mobilenet.fit(
        ds_tr_224,
        validation_data=ds_va_224,
        epochs=10,
        class_weight=pesos,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        ],
        verbose=1,
    )
    val_loss_f2 = float(min(h2.history.get("val_loss", [999.0])))
    if val_loss_f2 > val_loss_f1:
        print(f"[INFO] Fine-tuning (val_loss={val_loss_f2:.4f}) no supero Fase 1 ({val_loss_f1:.4f}); conservando pesos Fase 1.")
        mobilenet.set_weights(pesos_f1)
    t_mobile = time.perf_counter() - t0
    hist_mobile = _combinar_historiales(h1, h2)
    res_mobile, rep_mobile = _evaluar_y_guardar_artefactos(
        "MobileNetV2", mobilenet, x_va_224, y_val, x_te_224, y_test, hist_mobile, t_mobile, epoca_finetune=ep_fase1
    )

    # -------------------- Modelo 2: CNN Propia (128x128) --------------------
    print("\n=== 3. Entrenando CNN Propia desde cero (128x128) ===")
    x_128 = np.asarray(
        [cv.resize(img, (128, 128), interpolation=cv.INTER_AREA) for img in x_224],
        dtype=np.uint8,
    )
    x_tr_128, x_va_128, x_te_128 = x_128[idx_train], x_128[idx_val], x_128[idx_test]
    ds_tr_128, ds_va_128 = crear_datasets_tf(x_tr_128, y_train, x_va_128, y_val, batch_size=32)

    t1 = time.perf_counter()
    cnn_propia = construir_cnn_propia(len(CLASES_ORDENADAS), img_size=(128, 128))
    cnn_propia.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    h_propia = cnn_propia.fit(
        ds_tr_128,
        validation_data=ds_va_128,
        epochs=28,
        class_weight=pesos,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
        ],
        verbose=1,
    )
    t_propia = time.perf_counter() - t1
    hist_propia = {k: [float(v) for v in vals] for k, vals in h_propia.history.items()}
    res_propia, rep_propia = _evaluar_y_guardar_artefactos(
        "CNN Propia", cnn_propia, x_va_128, y_val, x_te_128, y_test, hist_propia, t_propia
    )

    # -------------------- Guardar metadatos y comparativa --------------------
    gestor = GestorDatasetCatastrofes(DATASET_DIR)
    firma = gestor.firma_dataset()
    res_mobile["total_imagenes"] = int(len(y_all))
    res_mobile["firma_dataset"] = firma
    res_propia["total_imagenes"] = int(len(y_all))
    res_propia["firma_dataset"] = firma

    modelos_resumen = {"MobileNetV2": res_mobile, "CNN Propia": res_propia}
    _graficar_comparativa(modelos_resumen, RESULTADOS_DIR / "comparativa_modelos.png")

    guardar_json_atomico(
        LABELS_PATH,
        {
            "clases": list(CLASES_ORDENADAS),
            "detalle": {
                k: {
                    "nombre": CLASES_CATASTROFES[k]["nombre"],
                    "severidad": CLASES_CATASTROFES[k]["severidad"],
                    "es_catastrofe": CLASES_CATASTROFES[k]["es_catastrofe"],
                    "color_rgb": list(CLASES_CATASTROFES[k]["color_rgb"]),  # type: ignore[arg-type]
                }
                for k in CLASES_ORDENADAS
            },
        },
    )
    guardar_json_atomico(
        METRICAS_PATH,
        {
            "clases": list(CLASES_ORDENADAS),
            "particion": {"train": int(len(idx_train)), "val": int(len(idx_val)), "test": int(len(idx_test))},
            "modelos": modelos_resumen,
        },
    )

    texto_reporte = (
        "REPORTE DE CLASIFICACIÓN — RECONOCIMIENTO DE CATÁSTROFES (CNN)\n"
        f"Fecha UTC: {datetime.now(timezone.utc).isoformat()}\n"
        f"Dataset total: {len(y_all)} imágenes (Train {len(idx_train)} / Val {len(idx_val)} / Test {len(idx_test)})\n\n"
        "==================== 1. MobileNetV2 (Transfer Learning) ====================\n"
        f"Accuracy Test: {res_mobile['test_accuracy']*100:.2f}% | Macro F1: {res_mobile['macro_f1']*100:.2f}% | "
        f"Latencia TFLite CPU: {res_mobile['latencia_tflite_ms']:.2f} ms/frame | "
        f"Tiempo entreno: {res_mobile['tiempo_entrenamiento_s']:.1f} s\n\n"
        f"{rep_mobile}\n\n"
        "==================== 2. CNN Propia (Desde Cero) ====================\n"
        f"Accuracy Test: {res_propia['test_accuracy']*100:.2f}% | Macro F1: {res_propia['macro_f1']*100:.2f}% | "
        f"Latencia TFLite CPU: {res_propia['latencia_tflite_ms']:.2f} ms/frame | "
        f"Tiempo entreno: {res_propia['tiempo_entrenamiento_s']:.1f} s\n\n"
        f"{rep_propia}\n"
    )
    (RESULTADOS_DIR / "reporte_clasificacion.txt").write_text(texto_reporte, encoding="utf-8")

    print("\n=== RESUMEN FINAL ===")
    print(f"MobileNetV2 -> Test Acc: {res_mobile['test_accuracy']*100:.2f}% | Macro F1: {res_mobile['macro_f1']*100:.2f}% | TFLite: {res_mobile['latencia_tflite_ms']:.1f} ms")
    print(f"CNN Propia  -> Test Acc: {res_propia['test_accuracy']*100:.2f}% | Macro F1: {res_propia['macro_f1']*100:.2f}% | TFLite: {res_propia['latencia_tflite_ms']:.1f} ms")


if __name__ == "__main__":
    main()
