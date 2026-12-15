from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from tensorflow import keras

from motor_catastrofes import (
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
    crear_datasets_tf,
    exportar_a_tflite,
    guardar_json_atomico,
    medir_latencia_tflite,
)

NOMBRES_MOSTRAR: List[str] = [str(CLASES_CATASTROFES[c]["nombre"]) for c in CLASES_ORDENADAS]


def _graficar_curvas(historial: Dict[str, List[float]], ruta_salida: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    epocas = range(1, len(historial.get("accuracy", [])) + 1)

    axes[0].plot(epocas, historial["accuracy"], label="Entrenamiento", color="#0071E3", linewidth=2.2)
    axes[0].plot(epocas, historial["val_accuracy"], label="Validación", color="#30D158", linewidth=2.2)
    axes[0].set_title("Precisión (Accuracy)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=True)

    axes[1].plot(epocas, historial["loss"], label="Entrenamiento", color="#0071E3", linewidth=2.2)
    axes[1].plot(epocas, historial["val_loss"], label="Validación", color="#FF453A", linewidth=2.2)
    axes[1].set_title("Pérdida (Loss)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Loss")
    axes[1].legend(frameon=True)

    fig.suptitle("Curvas de Entrenamiento — CNN Propia desde Cero (96×96×3)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _graficar_matriz_confusion(cm: np.ndarray, acc: float, ruta_salida: Path) -> None:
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
    ax.set_title(
        f"Matriz de Confusión — CNN Propia 96×96×3 (Test Acc: {acc * 100:.1f}%)",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    fig.tight_layout()
    fig.savefig(ruta_salida, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _graficar_metricas_por_clase(reporte_dict: Dict[str, dict], ruta_salida: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    prec = [float(reporte_dict[n]["precision"]) * 100.0 for n in NOMBRES_MOSTRAR]
    rec = [float(reporte_dict[n]["recall"]) * 100.0 for n in NOMBRES_MOSTRAR]
    f1s = [float(reporte_dict[n]["f1-score"]) * 100.0 for n in NOMBRES_MOSTRAR]

    x = np.arange(len(NOMBRES_MOSTRAR))
    ancho = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.5), dpi=180)
    b1 = ax.bar(x - ancho, prec, ancho, label="Precision (%)", color="#0071E3")
    b2 = ax.bar(x, rec, ancho, label="Recall (%)", color="#30D158")
    b3 = ax.bar(x + ancho, f1s, ancho, label="F1-Score (%)", color="#BF5AF2")

    ax.set_xticks(x)
    ax.set_xticklabels(NOMBRES_MOSTRAR, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("Rendimiento por Catástrofe — CNN Propia desde Cero (Test)", fontsize=12, fontweight="bold")
    ax.legend(ncol=3, loc="upper right", frameon=True)

    for barra in list(b1) + list(b2) + list(b3):
        h = barra.get_height()
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            h + 1.2,
            f"{h:.0f}%",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(ruta_salida, bbox_inches="tight", dpi=180)
    plt.close(fig)


def main() -> None:
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)

    cfg = CONFIG_MODELOS["CNN Propia"]
    img_size: Tuple[int, int] = cfg["img_size"]  # type: ignore[assignment]
    keras_path: Path = cfg["keras_path"]  # type: ignore[assignment]
    tflite_path: Path = cfg["tflite_path"]  # type: ignore[assignment]

    print(f"=== 1. Cargando dataset ({img_size[0]}×{img_size[1]} RGB) y partición 75/12.5/12.5 ===", flush=True)
    keras.utils.set_random_seed(42)
    x_all, y_all = cargar_arrays_dataset(DATASET_DIR, img_size=img_size)
    x_train, x_temp, y_train, y_temp = train_test_split(
        x_all, y_all, test_size=0.25, random_state=42, stratify=y_all
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    print(f"Total: {len(y_all)} | Train: {len(x_train)} | Val: {len(x_val)} | Test: {len(x_test)}", flush=True)

    ds_train, ds_val = crear_datasets_tf(x_train, y_train, x_val, y_val, batch_size=32)
    pesos = calcular_pesos_clase(y_train, len(CLASES_ORDENADAS))

    print("\n=== 2. Entrenando CNN Propia 100% desde cero (hasta 70 épocas) ===", flush=True)
    t0 = time.perf_counter()
    modelo = construir_cnn_propia(len(CLASES_ORDENADAS), img_size=img_size)
    modelo.summary()

    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    hist_obj = modelo.fit(
        ds_train,
        validation_data=ds_val,
        epochs=70,
        class_weight=pesos,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
        ],
        verbose=1,
    )
    tiempo_entreno = time.perf_counter() - t0
    historial = {k: [float(v) for v in vals] for k, vals in hist_obj.history.items()}

    print("\n=== 3. Evaluando y exportando pesos propios (.keras + .tflite XNNPACK) ===", flush=True)
    probs_test = modelo.predict(x_test.astype(np.float32), batch_size=32, verbose=0)
    y_pred = np.argmax(probs_test, axis=1)
    y_test_oh = keras.utils.to_categorical(y_test, num_classes=len(CLASES_ORDENADAS))
    loss_test, acc_keras = modelo.evaluate(x_test.astype(np.float32), y_test_oh, verbose=0)

    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred)
    reporte_txt = classification_report(y_test, y_pred, target_names=NOMBRES_MOSTRAR, digits=4)
    reporte_dict = classification_report(
        y_test, y_pred, target_names=NOMBRES_MOSTRAR, digits=4, output_dict=True
    )

    tmp_keras = keras_path.with_suffix(".tmp.keras")
    modelo.save(tmp_keras)
    os.replace(tmp_keras, keras_path)
    exportar_a_tflite(modelo, tflite_path, img_size, x_val=x_val, y_val=y_val)
    lat_ms = medir_latencia_tflite(tflite_path, img_size, repeticiones=30)

    _graficar_curvas(historial, RESULTADOS_DIR / "curvas_cnn_propia.png")
    _graficar_matriz_confusion(cm, acc, RESULTADOS_DIR / "matriz_confusion_cnn_propia.png")
    _graficar_metricas_por_clase(reporte_dict, RESULTADOS_DIR / "metricas_por_clase_cnn_propia.png")

    gestor = GestorDatasetCatastrofes(DATASET_DIR)
    f1_por_clase = {
        nombre: round(float(reporte_dict[nombre]["f1-score"]), 4)
        for nombre in NOMBRES_MOSTRAR
    }
    resumen = {
        "modelo": "CNN Propia",
        "img_size": list(img_size),
        "test_accuracy": round(acc, 4),
        "test_accuracy_keras": round(float(acc_keras), 4),
        "test_loss": round(float(loss_test), 4),
        "macro_f1": round(f1, 4),
        "epocas_entrenadas": int(len(historial.get("loss", []))),
        "tiempo_entrenamiento_s": round(tiempo_entreno, 2),
        "latencia_tflite_ms": round(lat_ms, 2),
        "parametros": int(modelo.count_params()),
        "peso_tflite_mb": round(tflite_path.stat().st_size / (1024 * 1024), 2),
        "total_imagenes": int(len(y_all)),
        "firma_dataset": gestor.firma_dataset(),
        "f1_por_clase": f1_por_clase,
        "actualizado_utc": datetime.now(timezone.utc).isoformat(),
    }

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
            "particion": {"train": int(len(x_train)), "val": int(len(x_val)), "test": int(len(x_test))},
            "modelos": {"CNN Propia": resumen},
        },
    )

    texto_reporte = (
        "REPORTE DE CLASIFICACIÓN — RECONOCIMIENTO DE CATÁSTROFES (CNN PROPIA DESDE CERO)\n"
        f"Fecha UTC: {datetime.now(timezone.utc).isoformat()}\n"
        f"Arquitectura: 96×96×3 · 4 bloques Conv2D(32,64,128×2,192)+BN(0.9)+LeakyReLU(0.1)+MaxPool -> GAP+GMP -> Dense(128)+LeakyReLU -> Softmax(6)\n"
        f"Dataset total: {len(y_all)} imágenes (Train {len(x_train)} / Val {len(x_val)} / Test {len(x_test)})\n\n"
        f"Accuracy Test: {acc*100:.2f}% | Macro F1: {f1*100:.2f}% | Test Loss: {loss_test:.4f}\n"
        f"Épocas ejecutadas: {resumen['epocas_entrenadas']} | Tiempo entreno: {tiempo_entreno:.1f} s\n"
        f"Latencia TFLite CPU (XNNPACK): {lat_ms:.2f} ms/frame | Parámetros: {resumen['parametros']:,} | Peso .tflite: {resumen['peso_tflite_mb']} MB\n\n"
        f"{reporte_txt}\n"
    )
    (RESULTADOS_DIR / "reporte_clasificacion.txt").write_text(texto_reporte, encoding="utf-8")

    print("\n=== RESUMEN FINAL (CNN PROPIA DESDE CERO) ===", flush=True)
    print(
        f"Test Acc: {acc*100:.2f}% | Macro F1: {f1*100:.2f}% | "
        f"Épocas: {resumen['epocas_entrenadas']} | TFLite CPU: {lat_ms:.2f} ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
