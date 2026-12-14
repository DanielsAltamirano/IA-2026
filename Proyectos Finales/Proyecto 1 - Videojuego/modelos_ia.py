"""
Modelos de Inteligencia Artificial para el videojuego de esquivar.

Incluye:
- ModeloMLP: Red neuronal multicapa (scikit-learn).
- ModeloArbolDecision: Árbol de decisión CART con criterio Gini (scikit-learn).
- ModeloCNN: Red convolucional 2D (TensorFlow/Keras, opcional).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Mínimo bajo (~0.7s a 45 FPS) para poder probar grabaciones cortas como quedarse quieto
MIN_MUESTRAS = 30
NUM_CLASES = 9
GRID_SIZE = 24
RADAR_RADIUS_BASE = 460.0 


@dataclass
class ResultadoEntrenamiento:
    ok: bool
    mensaje: str
    accuracy: Optional[float] = None
    n_muestras: int = 0
    detalles: str = ""


def extraer_features_tabulares(sample: Any, w: int, h: int, scale: float) -> np.ndarray:
    """Arma el vector de 17 entradas (X) normalizadas para el MLP y el Árbol."""
    w_safe = max(1.0, float(w))
    h_safe = max(1.0, float(h))
    v_scale = max(1.0, 10.0 * max(1.0, float(scale)))
    diag = max(1.0, math.hypot(w_safe, h_safe))

    b1_dx = float(sample.ball1_dx)
    b1_dy = float(sample.ball1_dy)
    b1_vx = float(sample.ball1_vx)
    b1_vy = float(sample.ball1_vy)
    d1 = math.hypot(b1_dx, b1_dy)

    b2_dx = float(sample.ball2_dx)
    b2_dy = float(sample.ball2_dy)
    b2_vx = float(sample.ball2_vx)
    b2_vy = float(sample.ball2_vy)
    d2 = math.hypot(b2_dx, b2_dy)

    # Ponemos primero la pelota más cercana al jugador para no confundir al modelo por el orden
    if d1 <= d2:
        near = (b1_dx, b1_dy, b1_vx, b1_vy, d1)
        far = (b2_dx, b2_dy, b2_vx, b2_vy, d2)
    else:
        near = (b2_dx, b2_dy, b2_vx, b2_vy, d2)
        far = (b1_dx, b1_dy, b1_vx, b1_vy, d1)

    c_dx = float(sample.chase_dx)
    c_dy = float(sample.chase_dy)
    c_dist = math.hypot(c_dx, c_dy)

    px = float(sample.player_x)
    py = float(sample.player_y)

    # Vector final X: pelotas (10), perseguidor (3) y distancia a los 4 bordes (4)
    return np.array(
        [
            near[0] / w_safe,
            near[1] / h_safe,
            near[2] / v_scale,
            near[3] / v_scale,
            near[4] / diag,
            far[0] / w_safe,
            far[1] / h_safe,
            far[2] / v_scale,
            far[3] / v_scale,
            far[4] / diag,
            c_dx / w_safe,
            c_dy / h_safe,
            c_dist / diag,
            px / w_safe,
            (w_safe - px) / w_safe,
            py / h_safe,
            (h_safe - py) / h_safe,
        ],
        dtype=np.float32,
    )


@lru_cache(maxsize=8)
def _plantilla_radar(grid_size: int, span: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precalcula mallas de desplazamiento espacial y canal radial de proximidad."""
    coords = np.linspace(-span, span, grid_size, dtype=np.float32)
    dx_grid, dy_grid = np.meshgrid(coords, coords)
    max_r = math.sqrt(2.0) * span
    r = np.hypot(dx_grid, dy_grid)
    prox = np.clip(1.0 - (r / max(1.0, max_r)), 0.0, 1.0).astype(np.float32)
    return dx_grid, dy_grid, prox


def construir_rejilla_cnn(
    sample: Any,
    w: int,
    h: int,
    scale: float,
    grid_size: int = GRID_SIZE,
) -> np.ndarray:
    """
    Construye una rejilla egocéntrica (grid_size, grid_size, 4) centrada en el jugador:
      - Canal 0: Paredes / fuera de la arena.
      - Canal 1: Pelotas y su trayectoria proyectada a t+5 y t+10 frames.
      - Canal 2: Perseguidor rojo.
      - Canal 3: Mapa radial de proximidad al centro (jugador).
    """
    scale_safe = max(1.0, float(scale))
    span = round(RADAR_RADIUS_BASE * scale_safe, 2)
    dx_grid, dy_grid, canal_prox = _plantilla_radar(grid_size, span)

    # Canal 0: Límites de la pantalla relativos al jugador
    wx = float(sample.player_x) + dx_grid
    wy = float(sample.player_y) + dy_grid
    canal_paredes = ((wx < 0.0) | (wx > float(w)) | (wy < 0.0) | (wy > float(h))).astype(np.float32)

    # Canal 1: Pelotas + estela futura (velocidad)
    sigma_ball = span / (grid_size * 0.55)
    inv_2s2_ball = 1.0 / (2.0 * sigma_ball * sigma_ball)
    canal_pelotas = np.zeros((grid_size, grid_size), dtype=np.float32)

    pelotas = (
        (float(sample.ball1_dx), float(sample.ball1_dy), float(sample.ball1_vx), float(sample.ball1_vy)),
        (float(sample.ball2_dx), float(sample.ball2_dy), float(sample.ball2_vx), float(sample.ball2_vy)),
    )
    pasos = ((0.0, 1.0), (5.0, 0.65), (10.0, 0.35))
    for bx, by, vx, vy in pelotas:
        for dt, peso in pasos:
            tx = bx + dt * vx
            ty = by + dt * vy
            dist2 = (dx_grid - tx) ** 2 + (dy_grid - ty) ** 2
            blob = peso * np.exp(-dist2 * inv_2s2_ball, dtype=np.float32)
            np.maximum(canal_pelotas, blob, out=canal_pelotas)
    np.clip(canal_pelotas, 0.0, 1.0, out=canal_pelotas)

    # Canal 2: Perseguidor
    sigma_chase = max(28.0 * scale_safe, span / (grid_size * 0.45))
    inv_2s2_chase = 1.0 / (2.0 * sigma_chase * sigma_chase)
    cx = float(sample.chase_dx)
    cy = float(sample.chase_dy)
    canal_chase = np.exp(-((dx_grid - cx) ** 2 + (dy_grid - cy) ** 2) * inv_2s2_chase, dtype=np.float32)

    return np.stack((canal_paredes, canal_pelotas, canal_chase, canal_prox), axis=-1)


def construir_batch_rejillas_cnn(
    datos: Sequence[Any],
    w: int,
    h: int,
    scale: float,
    grid_size: int = GRID_SIZE,
) -> np.ndarray:
    """Convierte una secuencia de Samples en un tensor (N, grid_size, grid_size, 4)."""
    n = len(datos)
    X = np.empty((n, grid_size, grid_size, 4), dtype=np.float32)
    for i, s in enumerate(datos):
        X[i] = construir_rejilla_cnn(s, w, h, scale, grid_size=grid_size)
    return X


def _split_seguro(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Separa entrenamiento (80%) y prueba (20%); estratifica solo si alcanza cada clase."""
    clases, conteos = np.unique(y, return_counts=True)
    n_test = int(len(y) * test_size)
    # train_test_split falla si una acción rara salió solo 1 vez y se intenta estratificar
    puede_estratificar = (
        len(clases) >= 2
        and int(np.min(conteos)) >= 2
        and n_test >= len(clases)
    )
    stratify = y if puede_estratificar else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


class ModeloMLP:
    """Red Neuronal Multicapa (MLPClassifier) con escalado previo."""

    nombre = "Red Neuronal Multicapa (MLP)"
    nombre_corto = "MLP"

    def __init__(self) -> None:
        self.modelo: Optional[MLPClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.clase_unica: Optional[int] = None
        self.entrenado: bool = False
        self.accuracy: Optional[float] = None
        self.out_activation: str = "softmax"

    def reset(self) -> None:
        self.modelo = None
        self.scaler = None
        self.clase_unica = None
        self.entrenado = False
        self.accuracy = None
        self.out_activation = "softmax"

    def entrenar(self, datos: Sequence[Any], w: int, h: int, scale: float) -> ResultadoEntrenamiento:
        n = len(datos)
        if n < MIN_MUESTRAS:
            return ResultadoEntrenamiento(
                ok=False,
                mensaje=f"Necesitas al menos {MIN_MUESTRAS} muestras (tienes {n}). Juega en M o carga CSV (L).",
                n_muestras=n,
            )

        # X = entradas del estado del juego (17 features), y = acción tomada (0..8)
        X = np.vstack([extraer_features_tabulares(s, w, h, scale) for s in datos]).astype(np.float32)
        y = np.array([int(s.accion) for s in datos], dtype=np.int64)
        clases = np.unique(y)

        # Si el jugador siempre hizo lo mismo (ej. quedarse quieto = 0), fijamos esa única respuesta
        if len(clases) < 2:
            self.reset()
            self.clase_unica = int(clases[0])
            self.entrenado = True
            self.accuracy = 1.0
            return ResultadoEntrenamiento(
                ok=True,
                mensaje=f"MLP trivial entrenado (solo clase {self.clase_unica}). Graba más movimientos si deseas.",
                accuracy=1.0,
                n_muestras=n,
                detalles=f"Entrenado ({n} muestras, 1 clase)",
            )

        # Separamos 80% para entrenar la red y 20% para medir precisión en datos no vistos
        X_train, X_test, y_train, y_test = _split_seguro(X, y)

        # La red necesita entradas centradas en media 0 y varianza 1; fit solo en train para no filtrar datos
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Capas ocultas con ReLU para relaciones no lineales; en multiclase sklearn usa Softmax al final
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=2000,
            random_state=42,
        )
        clf.fit(X_train, y_train)

        acc = float(clf.score(X_test, y_test))
        out_act = str(getattr(clf, "out_activation_", "softmax"))

        self.reset()
        self.scaler = scaler
        self.modelo = clf
        self.out_activation = out_act
        self.entrenado = True
        self.accuracy = acc
        return ResultadoEntrenamiento(
            ok=True,
            mensaje=f"MLP entrenado ({n} muestras) | acc test: {acc * 100:.1f}% | salida={out_act}",
            accuracy=acc,
            n_muestras=n,
            detalles=f"Entrenado (acc {acc * 100:.1f}%, {n} m)",
        )

    def predecir(self, sample: Any, w: int, h: int, scale: float) -> Tuple[int, float]:
        if not self.entrenado:
            return 0, 0.0
        if self.clase_unica is not None and self.modelo is None:
            return self.clase_unica, 1.0
        if self.modelo is None or self.scaler is None:
            return 0, 0.0

        # Escalamos el frame actual con la misma escala del entrenamiento y pedimos probabilidades (Softmax)
        X = extraer_features_tabulares(sample, w, h, scale)[np.newaxis, :]
        Xs = self.scaler.transform(X)
        probs = self.modelo.predict_proba(Xs)[0]
        idx = int(np.argmax(probs))
        accion = int(self.modelo.classes_[idx])
        return accion, float(probs[idx])


class ModeloArbolDecision:
    """Agente autónomo basado en DecisionTreeClassifier (criterio Gini)."""

    nombre = "Árbol de Decisión"
    nombre_corto = "ÁRBOL"

    def __init__(self) -> None:
        self.modelo: Optional[DecisionTreeClassifier] = None
        self.clase_unica: Optional[int] = None
        self.entrenado: bool = False
        self.accuracy: Optional[float] = None

    def reset(self) -> None:
        self.modelo = None
        self.clase_unica = None
        self.entrenado = False
        self.accuracy = None

    def entrenar(self, datos: Sequence[Any], w: int, h: int, scale: float) -> ResultadoEntrenamiento:
        n = len(datos)
        if n < MIN_MUESTRAS:
            return ResultadoEntrenamiento(
                ok=False,
                mensaje=f"Necesitas al menos {MIN_MUESTRAS} muestras (tienes {n}). Juega en M o carga CSV (L).",
                n_muestras=n,
            )

        X = np.vstack([extraer_features_tabulares(s, w, h, scale) for s in datos]).astype(np.float32)
        y = np.array([int(s.accion) for s in datos], dtype=np.int64)
        clases = np.unique(y)

        # Caso de una sola clase (ej. prueba de quedarse quieto)
        if len(clases) < 2:
            self.reset()
            self.clase_unica = int(clases[0])
            self.entrenado = True
            self.accuracy = 1.0
            return ResultadoEntrenamiento(
                ok=True,
                mensaje=f"Árbol trivial entrenado (solo clase {self.clase_unica}). Graba más movimientos si deseas.",
                accuracy=1.0,
                n_muestras=n,
                detalles=f"Entrenado ({n} muestras, 1 clase)",
            )

        X_train, X_test, y_train, y_test = _split_seguro(X, y)

        # Árbol CART sin límite de profundidad usando impureza de Gini para particiones puras
        clf = DecisionTreeClassifier(
            criterion="gini",
            max_depth=None,
            min_samples_leaf=1,
            random_state=42,
        )
        clf.fit(X_train, y_train)
        acc = float(clf.score(X_test, y_test))
        depth = int(clf.get_depth())

        self.reset()
        self.modelo = clf
        self.entrenado = True
        self.accuracy = acc
        return ResultadoEntrenamiento(
            ok=True,
            mensaje=f"Árbol entrenado ({n} muestras) | acc test: {acc * 100:.1f}% | prof={depth}",
            accuracy=acc,
            n_muestras=n,
            detalles=f"Entrenado (acc {acc * 100:.1f}%, {n} m)",
        )

    def predecir(self, sample: Any, w: int, h: int, scale: float) -> Tuple[int, float]:
        if not self.entrenado:
            return 0, 0.0
        if self.clase_unica is not None and self.modelo is None:
            return self.clase_unica, 1.0
        if self.modelo is None:
            return 0, 0.0

        # Al árbol no le hace falta escalar porque solo compara umbrales por variable
        X = extraer_features_tabulares(sample, w, h, scale)[np.newaxis, :]
        probs = self.modelo.predict_proba(X)[0]
        idx = int(np.argmax(probs))
        accion = int(self.modelo.classes_[idx])
        return accion, float(probs[idx])


class ModeloCNN:
    """Agente autónomo basado en una CNN 2D (Conv2D) en TensorFlow/Keras."""

    nombre = "Red Neuronal Convolucional (CNN)"
    nombre_corto = "CNN"

    def __init__(self, grid_size: int = GRID_SIZE) -> None:
        self.grid_size = grid_size
        self.model: Any = None
        self.clase_unica: Optional[int] = None
        self.entrenado: bool = False
        self.accuracy: Optional[float] = None

    def reset(self) -> None:
        self.model = None
        self.clase_unica = None
        self.entrenado = False
        self.accuracy = None

    def entrenar(self, datos: Sequence[Any], w: int, h: int, scale: float) -> ResultadoEntrenamiento:
        n = len(datos)
        if n < MIN_MUESTRAS:
            return ResultadoEntrenamiento(
                ok=False,
                mensaje=f"Necesitas al menos {MIN_MUESTRAS} muestras (tienes {n}). Juega en M o carga CSV (L).",
                n_muestras=n,
            )

        y = np.array([int(s.accion) for s in datos], dtype=np.int64)
        clases = np.unique(y)

        if len(clases) < 2:
            self.reset()
            self.clase_unica = int(clases[0])
            self.entrenado = True
            self.accuracy = 1.0
            return ResultadoEntrenamiento(
                ok=True,
                mensaje=f"CNN trivial entrenada (solo clase {self.clase_unica}). Graba más movimientos.",
                accuracy=1.0,
                n_muestras=n,
                detalles=f"Entrenada ({n} muestras, 1 clase)",
            )

        # Importamos TensorFlow solo si el usuario entrena la CNN para que el juego abra rápido
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            return ResultadoEntrenamiento(
                ok=False,
                mensaje="TensorFlow no disponible en este Python. Usa ejecutar_juego.bat (Python 3.12).",
                n_muestras=n,
            )

        tf.random.set_seed(42)
        X = construir_batch_rejillas_cnn(datos, w, h, scale, grid_size=self.grid_size)
        X_train, X_test, y_train, y_test = _split_seguro(X, y)

        # Pesos balanceados por muestra para que acciones menos frecuentes también importen.
        clases_tr, conteos_tr = np.unique(y_train, return_counts=True)
        total_tr = float(len(y_train))
        n_clases_tr = float(len(clases_tr))
        peso_por_clase = {
            int(c): float(np.clip(total_tr / (n_clases_tr * float(cnt)), 0.5, 5.0))
            for c, cnt in zip(clases_tr, conteos_tr)
        }
        sample_weights = np.array([peso_por_clase[int(lbl)] for lbl in y_train], dtype=np.float32)

        model = keras.Sequential(
            [
                keras.Input(shape=(self.grid_size, self.grid_size, 4)),
                keras.layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
                keras.layers.MaxPooling2D((2, 2)),
                keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
                keras.layers.MaxPooling2D((2, 2)),
                keras.layers.Flatten(),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dropout(0.25),
                keras.layers.Dense(NUM_CLASES, activation="softmax"),
            ]
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        )
        hist = model.fit(
            X_train,
            y_train,
            validation_data=(X_test, y_test),
            epochs=20,
            batch_size=32,
            sample_weight=sample_weights,
            callbacks=[early_stop],
            verbose=0,
        )
        epochs_run = len(hist.history.get("loss", []))

        preds_test = model(X_test, training=False).numpy()
        val_acc = float(np.mean(np.argmax(preds_test, axis=1) == y_test))
        # Warm-up para inferencia por frame sin latencia en el loop de Pygame.
        _ = model(X_test[:1], training=False)

        self.reset()
        self.model = model
        self.entrenado = True
        self.accuracy = val_acc
        return ResultadoEntrenamiento(
            ok=True,
            mensaje=f"CNN entrenada ({n} muestras, {epochs_run} ep) | acc test: {val_acc * 100:.1f}%",
            accuracy=val_acc,
            n_muestras=n,
            detalles=f"Entrenada (acc {val_acc * 100:.1f}%, {n} m)",
        )

    def predecir(self, sample: Any, w: int, h: int, scale: float) -> Tuple[int, float]:
        if not self.entrenado:
            return 0, 0.0
        if self.clase_unica is not None and self.model is None:
            return self.clase_unica, 1.0
        if self.model is None:
            return 0, 0.0

        # Evitamos model.predict() por frame porque añade latencia en Pygame; llamada directa al grafo
        x = construir_rejilla_cnn(sample, w, h, scale, grid_size=self.grid_size)[np.newaxis, ...]
        probs = self.model(x, training=False).numpy()[0]
        return int(np.argmax(probs)), float(np.max(probs))
