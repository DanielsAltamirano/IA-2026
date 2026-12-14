from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from tkinter import filedialog, messagebox
from typing import Dict, List, Optional, Tuple

import customtkinter as ctk
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from motor_catastrofes import (
    BASE_DIR,
    CLASES_CATASTROFES,
    CLASES_ORDENADAS,
    CONFIG_MODELOS,
    ClaseInfo,
    MotorCatastrofes,
    ResultadoCatastrofe,
    WorkerInferenciaAsync,
)

# Paleta adaptativa (Modo Claro, Modo Oscuro) inspirada en Apple / Google Material 3
PALETA = {
    "fondo": ("#F5F5F7", "#0D0F14"),
    "tarjeta": ("#FFFFFF", "#161922"),
    "subtarjeta": ("#F2F4F7", "#1D212D"),
    "borde": ("#E5E7EB", "#262B38"),
    "texto": ("#1D1D1F", "#F5F5F7"),
    "texto_sec": ("#6E6E73", "#98989F"),
    "acento": ("#0071E3", "#0A84FF"),
    "acento_hover": ("#005BB5", "#3399FF"),
    "verde": ("#248A3D", "#30D158"),
    "rojo": ("#D70015", "#FF453A"),
    "ambar": ("#B25000", "#FF9F0A"),
    "btn_sec": ("#E5E7EB", "#252A36"),
    "btn_sec_hover": ("#D1D5DB", "#323848"),
    "video_bg": ("#111318", "#08090C"),
}

FUENTE_UI = "Segoe UI"
MAX_EVENTOS_HISTORIAL = 40


def _cargar_fuente_pil(tamano: int, negrita: bool = False) -> ImageFont.ImageFont:
    rutas = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if negrita
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for ruta in rutas:
        if os.path.exists(ruta):
            try:
                return ImageFont.truetype(ruta, tamano)
            except OSError:
                continue
    return ImageFont.load_default()


def _crear_miniatura_clase(
    ruta: Optional[Path], color_rgb: Tuple[int, int, int], tamano: int = 38
) -> Image.Image:
    if ruta and ruta.exists():
        try:
            with Image.open(ruta) as img:
                img_rgb = img.convert("RGB").resize((tamano, tamano), Image.Resampling.LANCZOS)
        except OSError:
            img_rgb = Image.new("RGB", (tamano, tamano), color_rgb)
    else:
        img_rgb = Image.new("RGB", (tamano, tamano), color_rgb)

    mascara = Image.new("L", (tamano, tamano), 0)
    draw = ImageDraw.Draw(mascara)
    draw.rounded_rectangle((0, 0, tamano - 1, tamano - 1), radius=10, fill=255)

    salida = Image.new("RGBA", (tamano, tamano), (0, 0, 0, 0))
    salida.paste(img_rgb, (0, 0), mascara)
    return salida


def _formatear_tiempo(segundos: float) -> str:
    total = max(0, int(round(segundos)))
    mins, segs = divmod(total, 60)
    horas, mins = divmod(mins, 60)
    if horas > 0:
        return f"{horas:d}:{mins:02d}:{segs:02d}"
    return f"{mins:02d}:{segs:02d}"


class AppReconocimientoCatastrofes(ctk.CTk):
    """Interfaz gráfica todo-en-uno para reconocimiento de catástrofes con CNN."""

    def __init__(self, abrir_camara_al_inicio: bool = True) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Reconocimiento de Catástrofes · CNN")
        self._configurar_ventana()
        self.configure(fg_color=PALETA["fondo"])

        self.motor = MotorCatastrofes(BASE_DIR, modelo_inicial="MobileNetV2")
        self.worker = WorkerInferenciaAsync(self.motor)

        # Estado de fuente de entrada y reproducción
        self.modo_fuente = "camara"  # "camara" | "video"
        self.cap_camara: Optional[cv.VideoCapture] = None
        self.camara_disponible = False
        self.camara_activa = True
        self.modo_espejo = False

        self.cap_video: Optional[cv.VideoCapture] = None
        self.ruta_video: Optional[Path] = None
        self.video_cargado = False
        self.video_reproduciendo = False
        self.video_fps = 30.0
        self.video_total_frames = 0
        self.video_duracion_s = 0.0
        self.video_pos_s = 0.0
        self.video_velocidad = 1.0
        self._reloj_video_base = 0.0
        self._frame_base_video = 0
        self._ultimo_frame_bgr: Optional[np.ndarray] = None
        self._arrastrando_slider = False

        # Estado de interfaz y tareas en segundo plano
        self._cerrando = False
        self._ocupado_modelo = False
        self._ultimo_refresco_panel = 0.0
        self._ultimo_evento_clave: Optional[str] = None
        self._ultimo_evento_ts = 0.0
        self._eventos_widgets: List[ctk.CTkFrame] = []
        self._clases_widgets: List[ctk.CTkFrame] = []
        self._miniaturas_refs: List[ctk.CTkImage] = []
        self._img_video_ref: Optional[ctk.CTkImage] = None
        self._serial_dataset = 0

        self._fuente_hud = _cargar_fuente_pil(15, negrita=True)
        self._fuente_badge = _cargar_fuente_pil(13, negrita=True)

        self._construir_interfaz()
        self._actualizar_info_metricas()
        self._refrescar_dataset_async()
        self._cambiar_pestana("Análisis")

        if abrir_camara_al_inicio:
            self._iniciar_camara()
        else:
            self._actualizar_overlays_fuente()

        self.protocol("WM_DELETE_WINDOW", self._al_cerrar)
        self.after(25, self._bucle_principal)

    def _configurar_ventana(self) -> None:
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w = min(1320, max(1080, int(sw * 0.86)))
        h = min(840, max(700, int(sh * 0.86)))
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(1060, 680)

    # ------------------------------------------------------------------
    # Construcción de la interfaz estilo Apple / Google Material 3
    # ------------------------------------------------------------------
    def _construir_interfaz(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._construir_header()

        contenido = ctk.CTkFrame(self, fg_color="transparent")
        contenido.grid(row=1, column=0, sticky="nsew", padx=20, pady=(2, 18))
        contenido.grid_columnconfigure(0, weight=1)
        contenido.grid_columnconfigure(1, weight=0)
        contenido.grid_rowconfigure(0, weight=1)

        self._construir_panel_visor(contenido)
        self._construir_sidebar(contenido)

    def _construir_header(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent", height=58)
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(12, 6))
        header.grid_columnconfigure(0, weight=1)

        bloque_izq = ctk.CTkFrame(header, fg_color="transparent")
        bloque_izq.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            bloque_izq,
            text="Reconocimiento de Catástrofes",
            font=(FUENTE_UI, 22, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            bloque_izq,
            text="CNN de fotograma completo · Tiempo real en cámara y video",
            font=(FUENTE_UI, 12),
            text_color=PALETA["texto_sec"],
        ).grid(row=1, column=0, sticky="w")

        bloque_der = ctk.CTkFrame(header, fg_color="transparent")
        bloque_der.grid(row=0, column=1, sticky="e")

        self.pill_estado = ctk.CTkFrame(
            bloque_der,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=16,
        )
        self.pill_estado.pack(side="left", padx=(0, 12))

        self.lbl_estado_top = ctk.CTkLabel(
            self.pill_estado,
            text="● Inicializando...",
            font=(FUENTE_UI, 12, "bold"),
            text_color=PALETA["verde"],
            padx=14,
            pady=6,
        )
        self.lbl_estado_top.pack()

        self.seg_tema = ctk.CTkSegmentedButton(
            bloque_der,
            values=["Oscuro", "Claro"],
            command=self._cambiar_tema,
            font=(FUENTE_UI, 12, "bold"),
            corner_radius=12,
            height=32,
            width=140,
        )
        self.seg_tema.set("Oscuro")
        self.seg_tema.pack(side="left")

    def _construir_panel_visor(self, parent: ctk.CTkFrame) -> None:
        tarjeta = ctk.CTkFrame(
            parent,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=20,
        )
        tarjeta.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        tarjeta.grid_columnconfigure(0, weight=1)
        tarjeta.grid_rowconfigure(1, weight=1)

        # Barra superior de selección de fuente
        barra_fuente = ctk.CTkFrame(tarjeta, fg_color="transparent")
        barra_fuente.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 8))
        barra_fuente.grid_columnconfigure(2, weight=1)

        self.seg_fuente = ctk.CTkSegmentedButton(
            barra_fuente,
            values=["Cámara en vivo", "Analizar video"],
            command=self._al_cambiar_fuente,
            font=(FUENTE_UI, 12, "bold"),
            corner_radius=12,
            height=34,
            width=240,
        )
        self.seg_fuente.set("Cámara en vivo")
        self.seg_fuente.grid(row=0, column=0, sticky="w")

        self.btn_subir_video = ctk.CTkButton(
            barra_fuente,
            text="Subir video...",
            command=self._seleccionar_video,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            corner_radius=12,
            height=34,
            width=126,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_subir_video.grid(row=0, column=1, padx=(10, 10))

        self.lbl_archivo_video = ctk.CTkLabel(
            barra_fuente,
            text="Sin video seleccionado",
            font=(FUENTE_UI, 12),
            text_color=PALETA["texto_sec"],
            anchor="e",
        )
        self.lbl_archivo_video.grid(row=0, column=2, sticky="e")

        # Marco de video / cámara
        self.marco_video = ctk.CTkFrame(
            tarjeta,
            fg_color=PALETA["video_bg"],
            corner_radius=16,
        )
        self.marco_video.grid(row=1, column=0, sticky="nsew", padx=14, pady=(2, 10))
        self.marco_video.grid_columnconfigure(0, weight=1)
        self.marco_video.grid_rowconfigure(0, weight=1)

        self.lbl_video = ctk.CTkLabel(self.marco_video, text="", fg_color="transparent")
        self.lbl_video.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        # Overlay: cámara no disponible
        self.panel_sin_camara = ctk.CTkFrame(self.marco_video, fg_color="transparent")
        ctk.CTkLabel(
            self.panel_sin_camara,
            text="Cámara no disponible",
            font=(FUENTE_UI, 18, "bold"),
            text_color="#F5F5F7",
        ).pack(pady=(0, 6))
        ctk.CTkLabel(
            self.panel_sin_camara,
            text="Conecta una cámara web, cierra otra app que la use o cambia a Analizar video.",
            font=(FUENTE_UI, 13),
            text_color="#98989F",
        ).pack(pady=(0, 14))
        ctk.CTkButton(
            self.panel_sin_camara,
            text="Reintentar cámara",
            command=self._iniciar_camara,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            corner_radius=12,
            height=36,
            font=(FUENTE_UI, 13, "bold"),
        ).pack()

        # Overlay: sin video cargado
        self.panel_sin_video = ctk.CTkFrame(self.marco_video, fg_color="transparent")
        ctk.CTkLabel(
            self.panel_sin_video,
            text="Modo Análisis de Video",
            font=(FUENTE_UI, 18, "bold"),
            text_color="#F5F5F7",
        ).pack(pady=(0, 6))
        ctk.CTkLabel(
            self.panel_sin_video,
            text="Sube un archivo (.mp4, .avi, .mov, .mkv, .webm) para clasificar cada fotograma en tiempo real.",
            font=(FUENTE_UI, 13),
            text_color="#98989F",
        ).pack(pady=(0, 16))
        ctk.CTkButton(
            self.panel_sin_video,
            text="Seleccionar archivo de video",
            command=self._seleccionar_video,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            corner_radius=12,
            height=38,
            font=(FUENTE_UI, 13, "bold"),
        ).pack()

        # Dock inferior adaptativo (Cámara o Video)
        self.dock_contenedor = ctk.CTkFrame(tarjeta, fg_color="transparent")
        self.dock_contenedor.grid(row=2, column=0, sticky="ew", padx=16, pady=(2, 14))
        self.dock_contenedor.grid_columnconfigure(0, weight=1)

        # Dock Cámara
        self.dock_camara = ctk.CTkFrame(self.dock_contenedor, fg_color="transparent")
        self.dock_camara.grid_columnconfigure(2, weight=1)

        self.btn_pausa_cam = ctk.CTkButton(
            self.dock_camara,
            text="Pausar cámara",
            command=self._alternar_camara,
            fg_color=PALETA["btn_sec"],
            hover_color=PALETA["btn_sec_hover"],
            text_color=PALETA["texto"],
            corner_radius=12,
            height=34,
            width=138,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_pausa_cam.grid(row=0, column=0, padx=(0, 8))

        self.btn_espejo = ctk.CTkButton(
            self.dock_camara,
            text="Espejo: Desactivado",
            command=self._alternar_espejo,
            fg_color=PALETA["btn_sec"],
            hover_color=PALETA["btn_sec_hover"],
            text_color=PALETA["texto"],
            corner_radius=12,
            height=34,
            width=148,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_espejo.grid(row=0, column=1)

        self.lbl_resumen_dataset = ctk.CTkLabel(
            self.dock_camara,
            text="Dataset listo",
            font=(FUENTE_UI, 12),
            text_color=PALETA["texto_sec"],
            anchor="e",
        )
        self.lbl_resumen_dataset.grid(row=0, column=2, sticky="e")

        # Dock Video
        self.dock_video = ctk.CTkFrame(self.dock_contenedor, fg_color="transparent")
        self.dock_video.grid_columnconfigure(2, weight=1)

        self.btn_play_video = ctk.CTkButton(
            self.dock_video,
            text="Reproducir",
            command=self._alternar_play_video,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            corner_radius=12,
            height=34,
            width=110,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_play_video.grid(row=0, column=0, padx=(0, 8))

        self.btn_reiniciar_video = ctk.CTkButton(
            self.dock_video,
            text="Reiniciar",
            command=self._reiniciar_video,
            fg_color=PALETA["btn_sec"],
            hover_color=PALETA["btn_sec_hover"],
            text_color=PALETA["texto"],
            corner_radius=12,
            height=34,
            width=88,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_reiniciar_video.grid(row=0, column=1, padx=(0, 10))

        self.slider_video = ctk.CTkSlider(
            self.dock_video,
            from_=0.0,
            to=1.0,
            command=self._al_mover_slider_video,
            height=16,
            button_color=PALETA["acento"],
            progress_color=PALETA["acento"],
        )
        self.slider_video.set(0.0)
        self.slider_video.grid(row=0, column=2, sticky="ew", padx=(0, 10))
        self.slider_video.bind("<ButtonPress-1>", lambda _e: setattr(self, "_arrastrando_slider", True))
        self.slider_video.bind("<ButtonRelease-1>", self._al_soltar_slider_video)

        self.lbl_tiempo_video = ctk.CTkLabel(
            self.dock_video,
            text="00:00 / 00:00",
            font=(FUENTE_UI, 12, "bold"),
            text_color=PALETA["texto_sec"],
            width=92,
        )
        self.lbl_tiempo_video.grid(row=0, column=3, padx=(0, 10))

        self.seg_velocidad = ctk.CTkSegmentedButton(
            self.dock_video,
            values=["0.5x", "1x", "1.5x", "2x"],
            command=self._al_cambiar_velocidad,
            font=(FUENTE_UI, 11, "bold"),
            corner_radius=10,
            height=30,
            width=164,
        )
        self.seg_velocidad.set("1x")
        self.seg_velocidad.grid(row=0, column=4)

        self.dock_camara.grid(row=0, column=0, sticky="ew")

    def _construir_sidebar(self, parent: ctk.CTkFrame) -> None:
        sidebar = ctk.CTkFrame(parent, fg_color="transparent", width=415)
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(1, weight=1)

        self.seg_pestanas = ctk.CTkSegmentedButton(
            sidebar,
            values=["Análisis", "Modelo", "Dataset"],
            command=self._cambiar_pestana,
            font=(FUENTE_UI, 12, "bold"),
            corner_radius=14,
            height=36,
        )
        self.seg_pestanas.set("Análisis")
        self.seg_pestanas.grid(row=0, column=0, sticky="ew", pady=(0, 12))

        self.contenedor_pestanas = ctk.CTkFrame(sidebar, fg_color="transparent")
        self.contenedor_pestanas.grid(row=1, column=0, sticky="nsew")
        self.contenedor_pestanas.grid_columnconfigure(0, weight=1)
        self.contenedor_pestanas.grid_rowconfigure(0, weight=1)

        self.tab_analisis = ctk.CTkFrame(self.contenedor_pestanas, fg_color="transparent")
        self.tab_modelo = ctk.CTkFrame(self.contenedor_pestanas, fg_color="transparent")
        self.tab_dataset = ctk.CTkFrame(self.contenedor_pestanas, fg_color="transparent")

        self._construir_tab_analisis(self.tab_analisis)
        self._construir_tab_modelo(self.tab_modelo)
        self._construir_tab_dataset(self.tab_dataset)

    def _construir_tab_analisis(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(2, weight=1)

        # Card 1: Detección actual
        card_hero = ctk.CTkFrame(
            tab,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        card_hero.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        card_hero.grid_columnconfigure(0, weight=1)

        fila_top = ctk.CTkFrame(card_hero, fg_color="transparent")
        fila_top.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 4))
        fila_top.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            fila_top,
            text="DETECCIÓN ACTUAL",
            font=(FUENTE_UI, 11, "bold"),
            text_color=PALETA["texto_sec"],
        ).grid(row=0, column=0, sticky="w")

        self.lbl_badge_severidad = ctk.CTkLabel(
            fila_top,
            text="En espera",
            font=(FUENTE_UI, 11, "bold"),
            fg_color=PALETA["subtarjeta"],
            text_color=PALETA["texto_sec"],
            corner_radius=10,
            padx=10,
            pady=2,
        )
        self.lbl_badge_severidad.grid(row=0, column=1, sticky="e")

        fila_main = ctk.CTkFrame(card_hero, fg_color="transparent")
        fila_main.grid(row=1, column=0, sticky="ew", padx=16, pady=(2, 6))
        fila_main.grid_columnconfigure(0, weight=1)

        self.lbl_clase_hero = ctk.CTkLabel(
            fila_main,
            text="Analizando...",
            font=(FUENTE_UI, 23, "bold"),
            text_color=PALETA["texto"],
            anchor="w",
        )
        self.lbl_clase_hero.grid(row=0, column=0, sticky="w")

        self.lbl_conf_hero = ctk.CTkLabel(
            fila_main,
            text="--%",
            font=(FUENTE_UI, 21, "bold"),
            text_color=PALETA["acento"],
        )
        self.lbl_conf_hero.grid(row=0, column=1, sticky="e")

        self.barra_hero = ctk.CTkProgressBar(
            card_hero,
            height=8,
            corner_radius=4,
            progress_color=PALETA["acento"],
        )
        self.barra_hero.set(0.0)
        self.barra_hero.grid(row=2, column=0, sticky="ew", padx=16, pady=(2, 14))

        # Card 2: Probabilidades en tiempo real
        card_probs = ctk.CTkFrame(
            tab,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        card_probs.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        card_probs.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card_probs,
            text="Probabilidades en vivo",
            font=(FUENTE_UI, 14, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(12, 8))

        self._barras_prob: Dict[str, ctk.CTkProgressBar] = {}
        self._labels_prob: Dict[str, ctk.CTkLabel] = {}

        contenedor_bars = ctk.CTkFrame(card_probs, fg_color="transparent")
        contenedor_bars.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))
        contenedor_bars.grid_columnconfigure(1, weight=1)

        for idx, clave in enumerate(CLASES_ORDENADAS):
            meta = CLASES_CATASTROFES[clave]
            ctk.CTkLabel(
                contenedor_bars,
                text=str(meta["nombre"]),
                font=(FUENTE_UI, 12),
                text_color=PALETA["texto"],
                width=96,
                anchor="w",
            ).grid(row=idx, column=0, sticky="w", pady=3)

            barra = ctk.CTkProgressBar(
                contenedor_bars,
                height=8,
                corner_radius=4,
                progress_color=meta["color_hex"],  # type: ignore[arg-type]
            )
            barra.set(0.0)
            barra.grid(row=idx, column=1, sticky="ew", padx=(8, 8), pady=3)
            self._barras_prob[clave] = barra

            lbl_pct = ctk.CTkLabel(
                contenedor_bars,
                text="0%",
                font=(FUENTE_UI, 12, "bold"),
                text_color=PALETA["texto_sec"],
                width=38,
                anchor="e",
            )
            lbl_pct.grid(row=idx, column=2, sticky="e", pady=3)
            self._labels_prob[clave] = lbl_pct

        # Card 3: Registro de eventos / línea de tiempo
        card_eventos = ctk.CTkFrame(
            tab,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        card_eventos.grid(row=2, column=0, sticky="nsew")
        card_eventos.grid_columnconfigure(0, weight=1)
        card_eventos.grid_rowconfigure(1, weight=1)

        cab_ev = ctk.CTkFrame(card_eventos, fg_color="transparent")
        cab_ev.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 4))
        cab_ev.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            cab_ev,
            text="Registro de eventos",
            font=(FUENTE_UI, 14, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            cab_ev,
            text="Limpiar",
            command=self._limpiar_eventos,
            fg_color=PALETA["btn_sec"],
            hover_color=PALETA["btn_sec_hover"],
            text_color=PALETA["texto"],
            width=66,
            height=26,
            corner_radius=9,
            font=(FUENTE_UI, 11, "bold"),
        ).grid(row=0, column=1, sticky="e")

        self.scroll_eventos = ctk.CTkScrollableFrame(
            card_eventos, fg_color="transparent", corner_radius=12
        )
        self.scroll_eventos.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 10))
        self.scroll_eventos.grid_columnconfigure(0, weight=1)

        self.lbl_eventos_vacio = ctk.CTkLabel(
            self.scroll_eventos,
            text="Aquí aparecerán las catástrofes detectadas.\nEn modo video, haz clic para saltar al instante.",
            font=(FUENTE_UI, 12),
            text_color=PALETA["texto_sec"],
            justify="center",
        )
        self.lbl_eventos_vacio.grid(row=0, column=0, pady=24, padx=12)

    def _construir_tab_modelo(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)

        card = ctk.CTkFrame(
            tab,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card,
            text="Arquitectura CNN activa",
            font=(FUENTE_UI, 15, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(14, 8))

        self.seg_modelo = ctk.CTkSegmentedButton(
            card,
            values=["MobileNetV2", "CNN Propia"],
            command=self._al_cambiar_modelo,
            height=34,
            corner_radius=11,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.seg_modelo.set(self.motor.tipo_modelo)
        self.seg_modelo.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 8))

        self.lbl_desc_modelo = ctk.CTkLabel(
            card,
            text=str(CONFIG_MODELOS[self.motor.tipo_modelo]["descripcion"]),
            font=(FUENTE_UI, 11.5),
            text_color=PALETA["texto_sec"],
            wraplength=360,
            justify="left",
            anchor="w",
        )
        self.lbl_desc_modelo.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 10))

        self.lbl_metricas_modelo = ctk.CTkLabel(
            card,
            text="Cargando métricas...",
            font=(FUENTE_UI, 12, "bold"),
            fg_color=PALETA["subtarjeta"],
            text_color=PALETA["texto"],
            corner_radius=12,
            padx=12,
            pady=10,
            anchor="w",
            justify="left",
        )
        self.lbl_metricas_modelo.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 14))

        # Calibración en tiempo real
        card_cal = ctk.CTkFrame(
            tab,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        card_cal.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        card_cal.grid_columnconfigure(0, weight=1)

        fila_u = ctk.CTkFrame(card_cal, fg_color="transparent")
        fila_u.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 0))
        fila_u.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            fila_u, text="Umbral de confianza", font=(FUENTE_UI, 12, "bold"), text_color=PALETA["texto"]
        ).grid(row=0, column=0, sticky="w")
        self.lbl_umbral = ctk.CTkLabel(
            fila_u, text="55%", font=(FUENTE_UI, 12, "bold"), text_color=PALETA["acento"]
        )
        self.lbl_umbral.grid(row=0, column=1, sticky="e")

        self.slider_umbral = ctk.CTkSlider(
            card_cal,
            from_=0.35,
            to=0.90,
            command=self._al_mover_umbral,
            height=16,
            button_color=PALETA["acento"],
            progress_color=PALETA["acento"],
        )
        self.slider_umbral.set(0.55)
        self.slider_umbral.grid(row=1, column=0, sticky="ew", padx=16, pady=(6, 12))

        fila_s = ctk.CTkFrame(card_cal, fg_color="transparent")
        fila_s.grid(row=2, column=0, sticky="ew", padx=16)
        fila_s.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            fila_s, text="Suavizado temporal (EMA)", font=(FUENTE_UI, 12, "bold"), text_color=PALETA["texto"]
        ).grid(row=0, column=0, sticky="w")
        self.lbl_ema = ctk.CTkLabel(
            fila_s, text="0.35", font=(FUENTE_UI, 12, "bold"), text_color=PALETA["acento"]
        )
        self.lbl_ema.grid(row=0, column=1, sticky="e")

        self.slider_ema = ctk.CTkSlider(
            card_cal,
            from_=0.15,
            to=0.85,
            command=self._al_mover_ema,
            height=16,
            button_color=PALETA["acento"],
            progress_color=PALETA["acento"],
        )
        self.slider_ema.set(0.35)
        self.slider_ema.grid(row=3, column=0, sticky="ew", padx=16, pady=(6, 2))

        leyenda = ctk.CTkFrame(card_cal, fg_color="transparent")
        leyenda.grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 14))
        leyenda.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(leyenda, text="Más estable", font=(FUENTE_UI, 10), text_color=PALETA["texto_sec"]).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(leyenda, text="Más reactivo", font=(FUENTE_UI, 10), text_color=PALETA["texto_sec"]).grid(row=0, column=1, sticky="e")

        # Reentrenamiento en segundo plano
        card_train = ctk.CTkFrame(
            tab,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        card_train.grid(row=2, column=0, sticky="ew")
        card_train.grid_columnconfigure(0, weight=1)

        self.btn_reentrenar = ctk.CTkButton(
            card_train,
            text="Reentrenar modelo activo",
            command=self._lanzar_reentrenamiento,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            height=38,
            corner_radius=12,
            font=(FUENTE_UI, 13, "bold"),
        )
        self.btn_reentrenar.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 8))

        self.barra_entreno = ctk.CTkProgressBar(
            card_train, height=8, corner_radius=4, progress_color=PALETA["verde"]
        )
        self.barra_entreno.set(0.0)
        self.barra_entreno.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 6))

        self.lbl_estado_entreno = ctk.CTkLabel(
            card_train,
            text="Listo para inferencia o reentrenamiento incremental.",
            font=(FUENTE_UI, 11.5),
            text_color=PALETA["texto_sec"],
            wraplength=360,
            anchor="w",
            justify="left",
        )
        self.lbl_estado_entreno.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 14))

    def _construir_tab_dataset(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        card_acc = ctk.CTkFrame(
            tab,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        card_acc.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        card_acc.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card_acc,
            text="Enriquecer dataset",
            font=(FUENTE_UI, 15, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(14, 8))

        nombres_opciones = [str(CLASES_CATASTROFES[c]["nombre"]) for c in CLASES_ORDENADAS]
        self._mapa_nombre_a_clave = {
            str(CLASES_CATASTROFES[c]["nombre"]): c for c in CLASES_ORDENADAS
        }
        self.opt_clase_destino = ctk.CTkOptionMenu(
            card_acc,
            values=nombres_opciones,
            height=36,
            corner_radius=11,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.opt_clase_destino.set(nombres_opciones[0])
        self.opt_clase_destino.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 10))

        fila_btns = ctk.CTkFrame(card_acc, fg_color="transparent")
        fila_btns.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 8))
        fila_btns.grid_columnconfigure((0, 1), weight=1)

        self.btn_agregar_imgs = ctk.CTkButton(
            fila_btns,
            text="Agregar imágenes...",
            command=self._agregar_imagenes_dataset,
            fg_color=PALETA["btn_sec"],
            hover_color=PALETA["btn_sec_hover"],
            text_color=PALETA["texto"],
            height=36,
            corner_radius=11,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_agregar_imgs.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_capturar_frame = ctk.CTkButton(
            fila_btns,
            text="Capturar fotograma",
            command=self._capturar_fotograma_actual,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            height=36,
            corner_radius=11,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_capturar_frame.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        self.lbl_aviso_dataset = ctk.CTkLabel(
            card_acc,
            text="Las imágenes nuevas se normalizan automáticamente a fotograma completo.",
            font=(FUENTE_UI, 11),
            text_color=PALETA["texto_sec"],
            wraplength=360,
            anchor="w",
            justify="left",
        )
        self.lbl_aviso_dataset.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 12))

        # Lista de clases
        card_clases = ctk.CTkFrame(
            tab,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        card_clases.grid(row=1, column=0, sticky="nsew")
        card_clases.grid_columnconfigure(0, weight=1)
        card_clases.grid_rowconfigure(1, weight=1)

        cab_ds = ctk.CTkFrame(card_clases, fg_color="transparent")
        cab_ds.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 4))
        cab_ds.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            cab_ds,
            text="Clases en dataset",
            font=(FUENTE_UI, 14, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w")

        self.badge_total_ds = ctk.CTkLabel(
            cab_ds,
            text="0",
            font=(FUENTE_UI, 12, "bold"),
            fg_color=PALETA["subtarjeta"],
            text_color=PALETA["texto_sec"],
            corner_radius=10,
            padx=10,
            pady=2,
        )
        self.badge_total_ds.grid(row=0, column=1, sticky="e")

        self.scroll_clases = ctk.CTkScrollableFrame(
            card_clases, fg_color="transparent", corner_radius=12
        )
        self.scroll_clases.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 10))
        self.scroll_clases.grid_columnconfigure(0, weight=1)

    # ------------------------------------------------------------------
    # Navegación, fuentes de video/cámara y bucle principal
    # ------------------------------------------------------------------
    def _cambiar_pestana(self, nombre: str) -> None:
        self.tab_analisis.grid_forget()
        self.tab_modelo.grid_forget()
        self.tab_dataset.grid_forget()
        if nombre == "Análisis":
            self.tab_analisis.grid(row=0, column=0, sticky="nsew")
        elif nombre == "Modelo":
            self.tab_modelo.grid(row=0, column=0, sticky="nsew")
        else:
            self.tab_dataset.grid(row=0, column=0, sticky="nsew")

    def _cambiar_tema(self, valor: str) -> None:
        ctk.set_appearance_mode("dark" if valor == "Oscuro" else "light")

    def _al_cambiar_fuente(self, valor: str) -> None:
        nuevo_modo = "camara" if valor == "Cámara en vivo" else "video"
        if nuevo_modo == self.modo_fuente:
            return
        self.modo_fuente = nuevo_modo
        self.worker.reiniciar_estado()
        self._ultimo_evento_clave = None

        if self.modo_fuente == "camara":
            self.video_reproduciendo = False
            self.dock_video.grid_forget()
            self.dock_camara.grid(row=0, column=0, sticky="ew")
            if not self.camara_disponible:
                self._iniciar_camara()
        else:
            self._liberar_camara()
            self.camara_disponible = False
            self.dock_camara.grid_forget()
            self.dock_video.grid(row=0, column=0, sticky="ew")
            if self.video_cargado:
                self._mostrar_frame_actual_video()

        self._actualizar_overlays_fuente()
        self._actualizar_pill_estado()

    def _actualizar_overlays_fuente(self) -> None:
        self.panel_sin_camara.grid_forget()
        self.panel_sin_video.grid_forget()
        if self.modo_fuente == "camara" and not self.camara_disponible:
            self.lbl_video.configure(image=None)
            self._img_video_ref = None
            self.panel_sin_camara.grid(row=0, column=0)
        elif self.modo_fuente == "video" and not self.video_cargado:
            self.lbl_video.configure(image=None)
            self._img_video_ref = None
            self.panel_sin_video.grid(row=0, column=0)

    def _iniciar_camara(self) -> None:
        self._liberar_camara()
        cap = cv.VideoCapture(0, cv.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv.VideoCapture(0)

        if cap.isOpened():
            cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap_camara = cap
            self.camara_disponible = True
            self.camara_activa = True
            self.btn_pausa_cam.configure(text="Pausar cámara")
        else:
            cap.release()
            self.cap_camara = None
            self.camara_disponible = False

        self._actualizar_overlays_fuente()
        self._actualizar_pill_estado()

    def _liberar_camara(self) -> None:
        if self.cap_camara is not None:
            try:
                self.cap_camara.release()
            except Exception:
                pass
            self.cap_camara = None

    def _alternar_camara(self) -> None:
        if not self.camara_disponible:
            self._iniciar_camara()
            return
        self.camara_activa = not self.camara_activa
        self.btn_pausa_cam.configure(
            text="Pausar cámara" if self.camara_activa else "Reanudar cámara"
        )
        self._actualizar_pill_estado()

    def _alternar_espejo(self) -> None:
        self.modo_espejo = not self.modo_espejo
        self.btn_espejo.configure(
            text="Espejo: Activado" if self.modo_espejo else "Espejo: Desactivado"
        )

    def _seleccionar_video(self) -> None:
        ruta = filedialog.askopenfilename(
            title="Seleccionar video de catástrofe",
            filetypes=[
                ("Videos compatibles", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not ruta:
            return
        self.cargar_archivo_video(Path(ruta))

    def cargar_archivo_video(self, ruta: Path) -> bool:
        cap = cv.VideoCapture(str(ruta))
        if not cap.isOpened():
            cap.release()
            messagebox.showerror("Error al abrir video", f"No se pudo abrir el archivo:\n{ruta}")
            return False

        self._liberar_video()
        self._liberar_camara()
        self.camara_disponible = False

        fps = float(cap.get(cv.CAP_PROP_FPS) or 0.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 30.0
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT) or 0)

        self.cap_video = cap
        self.ruta_video = ruta
        self.video_fps = fps
        self.video_total_frames = max(1, total_frames)
        self.video_duracion_s = self.video_total_frames / fps
        self.video_pos_s = 0.0
        self.video_cargado = True
        self.video_reproduciendo = True
        self._frame_base_video = 0
        self._reloj_video_base = time.perf_counter()

        self.modo_fuente = "video"
        self.seg_fuente.set("Analizar video")
        self.dock_camara.grid_forget()
        self.dock_video.grid(row=0, column=0, sticky="ew")
        self.btn_play_video.configure(text="Pausar")
        self.lbl_archivo_video.configure(text=ruta.name)
        self.slider_video.configure(from_=0.0, to=max(1.0, self.video_duracion_s))
        self.slider_video.set(0.0)

        self.worker.reiniciar_estado()
        self._ultimo_evento_clave = None
        self._actualizar_overlays_fuente()
        self._actualizar_pill_estado()
        return True

    def _liberar_video(self) -> None:
        if self.cap_video is not None:
            try:
                self.cap_video.release()
            except Exception:
                pass
            self.cap_video = None

    def _alternar_play_video(self) -> None:
        if not self.video_cargado or self.cap_video is None:
            self._seleccionar_video()
            return
        if not self.video_reproduciendo and self.video_pos_s >= max(0.0, self.video_duracion_s - 0.15):
            self._saltar_a_segundo(0.0)
        self.video_reproduciendo = not self.video_reproduciendo
        if self.video_reproduciendo:
            self._frame_base_video = int(self.cap_video.get(cv.CAP_PROP_POS_FRAMES) or 0)
            self._reloj_video_base = time.perf_counter()
        self.btn_play_video.configure(text="Pausar" if self.video_reproduciendo else "Reproducir")
        self._actualizar_pill_estado()

    def _reiniciar_video(self) -> None:
        if not self.video_cargado:
            return
        self._saltar_a_segundo(0.0)
        if not self.video_reproduciendo:
            self.video_reproduciendo = True
            self.btn_play_video.configure(text="Pausar")
            self._actualizar_pill_estado()

    def _al_cambiar_velocidad(self, valor: str) -> None:
        try:
            self.video_velocidad = float(valor.replace("x", ""))
        except ValueError:
            self.video_velocidad = 1.0
        if self.video_cargado and self.cap_video is not None:
            self._frame_base_video = int(self.cap_video.get(cv.CAP_PROP_POS_FRAMES) or 0)
            self._reloj_video_base = time.perf_counter()

    def _al_mover_slider_video(self, valor: float) -> None:
        if self._arrastrando_slider:
            self.lbl_tiempo_video.configure(
                text=f"{_formatear_tiempo(float(valor))} / {_formatear_tiempo(self.video_duracion_s)}"
            )

    def _al_soltar_slider_video(self, _evento) -> None:
        self._arrastrando_slider = False
        if self.video_cargado:
            self._saltar_a_segundo(float(self.slider_video.get()))

    def _saltar_a_segundo(self, segundo: float) -> None:
        if not self.video_cargado or self.cap_video is None:
            return
        segundo_clamped = max(0.0, min(segundo, self.video_duracion_s))
        frame_obj = min(self.video_total_frames - 1, max(0, int(round(segundo_clamped * self.video_fps))))
        self.cap_video.set(cv.CAP_PROP_POS_FRAMES, frame_obj)
        self._frame_base_video = frame_obj
        self._reloj_video_base = time.perf_counter()
        self.video_pos_s = frame_obj / self.video_fps
        self.worker.reiniciar_estado()
        self._ultimo_evento_clave = None
        self._mostrar_frame_actual_video()

    def _mostrar_frame_actual_video(self) -> None:
        if self.cap_video is None:
            return
        ok, frame = self.cap_video.read()
        if ok and frame is not None:
            self._ultimo_frame_bgr = frame
            self.worker.enviar_frame(frame)
            resultado = self.motor.analizar_frame_sincrono(frame) if self.motor.modelo_listo else None
            img_render = self._componer_frame_con_hud(frame, resultado)
            self._mostrar_imagen_en_visor(img_render)
            if resultado is not None:
                self._actualizar_panel_analisis(resultado, registrar_evento=False)
        self.lbl_tiempo_video.configure(
            text=f"{_formatear_tiempo(self.video_pos_s)} / {_formatear_tiempo(self.video_duracion_s)}"
        )
        if not self._arrastrando_slider:
            self.slider_video.set(self.video_pos_s)

    def _bucle_principal(self) -> None:
        if self._cerrando:
            return

        if self.modo_fuente == "camara":
            if self.camara_disponible and self.camara_activa and self.cap_camara is not None:
                ok, frame = self.cap_camara.read()
                if not ok or frame is None:
                    self.camara_disponible = False
                    self._liberar_camara()
                    self._actualizar_overlays_fuente()
                    self._actualizar_pill_estado()
                else:
                    if self.modo_espejo:
                        frame = cv.flip(frame, 1)
                    self._ultimo_frame_bgr = frame
                    self.worker.enviar_frame(frame)
                    res = self.worker.obtener_ultimo_resultado()
                    self._mostrar_imagen_en_visor(self._componer_frame_con_hud(frame, res))
                    if res is not None:
                        self._actualizar_panel_analisis(res, registrar_evento=True)
        else:
            if self.video_cargado and self.video_reproduciendo and self.cap_video is not None:
                transcurrido = (time.perf_counter() - self._reloj_video_base) * self.video_velocidad
                frame_esperado = self._frame_base_video + int(transcurrido * self.video_fps)
                pos_actual = int(self.cap_video.get(cv.CAP_PROP_POS_FRAMES) or 0)

                if frame_esperado >= pos_actual:
                    saltos = min(8, frame_esperado - pos_actual)
                    for _ in range(saltos):
                        if not self.cap_video.grab():
                            break
                    ok, frame = self.cap_video.read()
                    if not ok or frame is None:
                        self.video_reproduciendo = False
                        self.video_pos_s = self.video_duracion_s
                        self.btn_play_video.configure(text="Reproducir")
                        self._actualizar_pill_estado()
                    else:
                        self._ultimo_frame_bgr = frame
                        self.video_pos_s = min(
                            self.video_duracion_s,
                            (self.cap_video.get(cv.CAP_PROP_POS_FRAMES) or 0) / self.video_fps,
                        )
                        self.worker.enviar_frame(frame)
                        res = self.worker.obtener_ultimo_resultado()
                        self._mostrar_imagen_en_visor(self._componer_frame_con_hud(frame, res))
                        if res is not None:
                            self._actualizar_panel_analisis(res, registrar_evento=True)
                        self.lbl_tiempo_video.configure(
                            text=f"{_formatear_tiempo(self.video_pos_s)} / {_formatear_tiempo(self.video_duracion_s)}"
                        )
                        if not self._arrastrando_slider:
                            self.slider_video.set(self.video_pos_s)
            elif self.video_cargado and self._ultimo_frame_bgr is not None:
                res = self.worker.obtener_ultimo_resultado()
                if res is not None:
                    self._mostrar_imagen_en_visor(self._componer_frame_con_hud(self._ultimo_frame_bgr, res))
                    self._actualizar_panel_analisis(res, registrar_evento=False)

        self.after(22, self._bucle_principal)

    # ------------------------------------------------------------------
    # Renderizado optimizado (pre-resize en OpenCV + HUD translúcido Pillow)
    # ------------------------------------------------------------------
    def _componer_frame_con_hud(
        self, frame_bgr: np.ndarray, res: Optional[ResultadoCatastrofe]
    ) -> Image.Image:
        cw = max(320, self.marco_video.winfo_width() - 12)
        ch = max(240, self.marco_video.winfo_height() - 12)
        fh, fw = frame_bgr.shape[:2]
        escala = min(cw / max(1, fw), ch / max(1, fh))
        nw = max(1, int(round(fw * escala)))
        nh = max(1, int(round(fh * escala)))

        frame_vis = cv.resize(frame_bgr, (nw, nh), interpolation=cv.INTER_LINEAR)
        rgb = cv.cvtColor(frame_vis, cv.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).convert("RGBA")
        overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        if res is None:
            texto_izq = "Inicializando CNN..." if self.motor.modelo_listo else "Modelo no entrenado"
            color_izq = (152, 152, 159)
            texto_der = f"{self.motor.tipo_modelo}"
        else:
            if res.reconocido:
                texto_izq = f"{res.nombre} · {res.confianza_pct}%"
                color_izq = res.color_rgb
            else:
                texto_izq = f"Incierto ({res.nombre} · {res.confianza_pct}%)"
                color_izq = (152, 152, 159)
            texto_der = f"{res.modelo} · {res.latencia_ms:.0f} ms"

            if res.es_catastrofe:
                draw.rounded_rectangle(
                    (2, 2, nw - 3, nh - 3),
                    radius=14,
                    outline=(*color_izq, 210),
                    width=3,
                )

        # Pill superior izquierda (estado de catástrofe)
        self._dibujar_pill_hud(draw, 14, 14, texto_izq, color_izq, self._fuente_hud, alinear_der=False, ancho_total=nw)
        # Pill superior derecha (modelo + latencia)
        self._dibujar_pill_hud(draw, 14, 14, texto_der, (10, 132, 255), self._fuente_badge, alinear_der=True, ancho_total=nw)

        return Image.alpha_composite(pil_img, overlay).convert("RGB")

    def _dibujar_pill_hud(
        self,
        draw: ImageDraw.ImageDraw,
        margen_x: int,
        margen_y: int,
        texto: str,
        color_punto: Tuple[int, int, int],
        fuente: ImageFont.ImageFont,
        alinear_der: bool,
        ancho_total: int,
    ) -> None:
        bbox = draw.textbbox((0, 0), texto, font=fuente)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 14, 8
        pill_w = tw + pad_x * 2 + 16
        pill_h = th + pad_y * 2
        x0 = (ancho_total - pill_w - margen_x) if alinear_der else margen_x
        x0 = max(8, x0)
        y0 = margen_y

        draw.rounded_rectangle(
            (x0, y0, x0 + pill_w, y0 + pill_h),
            radius=14,
            fill=(14, 17, 24, 198),
            outline=(255, 255, 255, 38),
            width=1,
        )
        cy = y0 + pill_h // 2
        draw.ellipse((x0 + 12, cy - 4, x0 + 20, cy + 4), fill=(*color_punto, 255))
        draw.text((x0 + 27, y0 + pad_y - 1), texto, font=fuente, fill=(245, 245, 247, 255))

    def _mostrar_imagen_en_visor(self, img_rgb: Image.Image) -> None:
        iw, ih = img_rgb.size
        ctk_img = ctk.CTkImage(light_image=img_rgb, dark_image=img_rgb, size=(iw, ih))
        self._img_video_ref = ctk_img
        self.lbl_video.configure(image=ctk_img)

    # ------------------------------------------------------------------
    # Actualización de análisis en vivo y registro de eventos
    # ------------------------------------------------------------------
    def _actualizar_panel_analisis(
        self, res: ResultadoCatastrofe, registrar_evento: bool
    ) -> None:
        ahora = time.monotonic()
        if ahora - self._ultimo_refresco_panel < 0.08:
            return
        self._ultimo_refresco_panel = ahora

        if res.reconocido:
            self.lbl_clase_hero.configure(text=res.nombre, text_color=res.color_hex)
            self.lbl_conf_hero.configure(text=f"{res.confianza_pct}%", text_color=res.color_hex)
            self.lbl_badge_severidad.configure(text=res.severidad, text_color=res.color_hex)
            self.barra_hero.configure(progress_color=res.color_hex)
        else:
            self.lbl_clase_hero.configure(text=f"Posible {res.nombre}", text_color=PALETA["texto_sec"])
            self.lbl_conf_hero.configure(text=f"{res.confianza_pct}%", text_color=PALETA["texto_sec"])
            self.lbl_badge_severidad.configure(text="Confianza Baja", text_color=PALETA["ambar"])
            self.barra_hero.configure(progress_color=PALETA["ambar"])
        self.barra_hero.set(res.confianza)

        for clave, prob in res.probabilidades.items():
            self._barras_prob[clave].set(prob)
            self._labels_prob[clave].configure(text=f"{int(round(prob * 100.0))}%")

        if registrar_evento and res.es_catastrofe:
            cambio_clase = res.clave != self._ultimo_evento_clave
            paso_cooldown = (ahora - self._ultimo_evento_ts) >= 4.0
            if cambio_clase or paso_cooldown:
                self._ultimo_evento_clave = res.clave
                self._ultimo_evento_ts = ahora
                self._agregar_evento_historial(res)

    def _agregar_evento_historial(self, res: ResultadoCatastrofe) -> None:
        if self.lbl_eventos_vacio.winfo_manager():
            self.lbl_eventos_vacio.grid_forget()

        es_video = self.modo_fuente == "video" and self.video_cargado
        segundo_video = self.video_pos_s if es_video else None
        marca = (
            _formatear_tiempo(segundo_video)
            if segundo_video is not None
            else time.strftime("%H:%M:%S")
        )

        fila = ctk.CTkFrame(
            self.scroll_eventos,
            fg_color=PALETA["subtarjeta"],
            corner_radius=12,
            height=42,
        )
        fila.grid_columnconfigure(1, weight=1)

        punto = ctk.CTkLabel(
            fila, text="●", font=(FUENTE_UI, 14), text_color=res.color_hex, width=20
        )
        punto.grid(row=0, column=0, padx=(10, 4), pady=7)

        lbl_info = ctk.CTkLabel(
            fila,
            text=f"{marca}  ·  {res.nombre}",
            font=(FUENTE_UI, 12, "bold"),
            text_color=PALETA["texto"],
            anchor="w",
        )
        lbl_info.grid(row=0, column=1, sticky="ew", pady=7)

        lbl_pct = ctk.CTkLabel(
            fila,
            text=f"{res.confianza_pct}%",
            font=(FUENTE_UI, 12, "bold"),
            text_color=res.color_hex,
            padx=10,
        )
        lbl_pct.grid(row=0, column=2, sticky="e", pady=7)

        if segundo_video is not None:
            for w in (fila, punto, lbl_info, lbl_pct):
                w.configure(cursor="hand2")
                w.bind("<Button-1>", lambda _e, s=segundo_video: self._saltar_a_segundo(s))

        self._eventos_widgets.insert(0, fila)
        if len(self._eventos_widgets) > MAX_EVENTOS_HISTORIAL:
            viejo = self._eventos_widgets.pop()
            viejo.destroy()

        for idx, widget in enumerate(self._eventos_widgets):
            widget.grid(row=idx, column=0, sticky="ew", padx=4, pady=3)

    def _limpiar_eventos(self) -> None:
        for w in self._eventos_widgets:
            w.destroy()
        self._eventos_widgets.clear()
        self._ultimo_evento_clave = None
        self.lbl_eventos_vacio.grid(row=0, column=0, pady=24, padx=12)

    # ------------------------------------------------------------------
    # Control de modelo, calibración y reentrenamiento en hilo secundario
    # ------------------------------------------------------------------
    def _al_cambiar_modelo(self, nuevo_modelo: str) -> None:
        if self._ocupado_modelo or nuevo_modelo == self.motor.tipo_modelo:
            return
        self._ocupado_modelo = True
        self.seg_modelo.configure(state="disabled")
        self.btn_reentrenar.configure(state="disabled")
        self.lbl_estado_entreno.configure(text=f"Cargando {nuevo_modelo}...")
        self._actualizar_pill_estado()

        def tarea() -> None:
            ok = self.motor.cargar_modelo(nuevo_modelo)
            self._programar_ui(lambda: self._al_terminar_cambio_modelo(nuevo_modelo, ok))

        threading.Thread(target=tarea, daemon=True).start()

    def _al_terminar_cambio_modelo(self, nombre_modelo: str, ok: bool) -> None:
        self._ocupado_modelo = False
        self.seg_modelo.configure(state="normal")
        self.btn_reentrenar.configure(state="normal")
        self.worker.reiniciar_estado()
        self.lbl_desc_modelo.configure(text=str(CONFIG_MODELOS[nombre_modelo]["descripcion"]))
        self._actualizar_info_metricas()
        if ok:
            self.lbl_estado_entreno.configure(text=f"Modelo activo: {nombre_modelo}")
        else:
            self.lbl_estado_entreno.configure(
                text=f"{nombre_modelo} aún no tiene pesos guardados. Pulsa Reentrenar."
            )
        self._actualizar_pill_estado()

    def _actualizar_info_metricas(self) -> None:
        metricas = self.motor.leer_metricas()
        info = metricas.get(self.motor.tipo_modelo)
        if not info:
            self.lbl_metricas_modelo.configure(
                text=f"Estado: {self.motor.mensaje_estado}\nSin reporte guardado aún."
            )
            return
        acc = float(info.get("test_accuracy", 0.0)) * 100.0
        f1 = float(info.get("macro_f1", 0.0)) * 100.0
        lat = float(info.get("latencia_tflite_ms", 0.0))
        peso = float(info.get("peso_tflite_mb", 0.0))
        self.lbl_metricas_modelo.configure(
            text=(
                f"Precisión Test: {acc:.1f}%   ·   Macro F1: {f1:.1f}%\n"
                f"Latencia TFLite CPU: {lat:.1f} ms/frame   ·   Peso: {peso:.1f} MB"
            )
        )

    def _al_mover_umbral(self, valor: float) -> None:
        pct = int(round(float(valor) * 100))
        self.lbl_umbral.configure(text=f"{pct}%")
        self.motor.suavizador.configurar(umbral=float(valor))

    def _al_mover_ema(self, valor: float) -> None:
        val = float(valor)
        self.lbl_ema.configure(text=f"{val:.2f}")
        self.motor.suavizador.configurar(alpha=val)

    def _lanzar_reentrenamiento(self) -> None:
        if self._ocupado_modelo:
            return
        objetivo = self.motor.tipo_modelo
        self._ocupado_modelo = True
        self.seg_modelo.configure(state="disabled")
        self.btn_reentrenar.configure(state="disabled")
        self.barra_entreno.set(0.02)
        self.lbl_estado_entreno.configure(text=f"Iniciando reentrenamiento de {objetivo}...")
        self._actualizar_pill_estado()

        def cb(progreso: float, texto: str) -> None:
            self._programar_ui(lambda p=progreso, t=texto: self._progreso_entreno_ui(p, t))

        def tarea() -> None:
            try:
                resumen = self.motor.reentrenar_modelo(
                    tipo_modelo=objetivo,
                    callback_progreso=cb,
                    epocas_rapidas=True,
                )
                self._programar_ui(lambda: self._al_terminar_reentrenamiento(resumen, None))
            except Exception as exc:
                self._programar_ui(lambda err=str(exc): self._al_terminar_reentrenamiento(None, err))

        threading.Thread(target=tarea, daemon=True).start()

    def _progreso_entreno_ui(self, progreso: float, texto: str) -> None:
        self.barra_entreno.set(progreso)
        self.lbl_estado_entreno.configure(text=texto)

    def _al_terminar_reentrenamiento(
        self, resumen: Optional[Dict[str, object]], error: Optional[str]
    ) -> None:
        self._ocupado_modelo = False
        self.seg_modelo.configure(state="normal")
        self.btn_reentrenar.configure(state="normal")
        self.worker.reiniciar_estado()
        if error:
            self.barra_entreno.set(0.0)
            self.lbl_estado_entreno.configure(text=f"Error al entrenar: {error}")
            messagebox.showerror("Error de entrenamiento", error)
        elif resumen:
            self.barra_entreno.set(1.0)
            acc = float(resumen.get("test_accuracy", 0.0)) * 100.0
            lat = float(resumen.get("latencia_tflite_ms", 0.0))
            self.lbl_estado_entreno.configure(
                text=f"Listo · Test: {acc:.1f}% · Latencia TFLite: {lat:.1f} ms"
            )
            self._actualizar_info_metricas()
        self._actualizar_pill_estado()

    # ------------------------------------------------------------------
    # Gestión de dataset en segundo plano
    # ------------------------------------------------------------------
    def _refrescar_dataset_async(self) -> None:
        self._serial_dataset += 1
        serial = self._serial_dataset

        def tarea() -> None:
            clases = self.motor.gestor.listar_clases()
            minis: Dict[str, Image.Image] = {}
            for c in clases:
                rgb = CLASES_CATASTROFES[c.clave]["color_rgb"]
                minis[c.clave] = _crear_miniatura_clase(c.primera_foto, rgb)  # type: ignore[arg-type]
            self._programar_ui(lambda: self._render_lista_dataset(serial, clases, minis))

        threading.Thread(target=tarea, daemon=True).start()

    def _render_lista_dataset(
        self,
        serial: int,
        clases: List[ClaseInfo],
        minis: Dict[str, Image.Image],
    ) -> None:
        if serial != self._serial_dataset or self._cerrando:
            return

        for w in self._clases_widgets:
            w.destroy()
        self._clases_widgets.clear()
        self._miniaturas_refs.clear()

        total = sum(c.conteo for c in clases)
        self.badge_total_ds.configure(text=f"{total} imgs")
        self.lbl_resumen_dataset.configure(text=f"{len(clases)} clases · {total} muestras")

        for idx, info in enumerate(clases):
            fila = ctk.CTkFrame(
                self.scroll_clases,
                fg_color=PALETA["subtarjeta"],
                corner_radius=12,
            )
            fila.grid(row=idx, column=0, sticky="ew", padx=4, pady=4)
            fila.grid_columnconfigure(1, weight=1)

            pil_mini = minis[info.clave]
            ctk_mini = ctk.CTkImage(light_image=pil_mini, dark_image=pil_mini, size=(38, 38))
            self._miniaturas_refs.append(ctk_mini)

            ctk.CTkLabel(fila, text="", image=ctk_mini).grid(row=0, column=0, padx=(10, 10), pady=8)

            bloque_txt = ctk.CTkFrame(fila, fg_color="transparent")
            bloque_txt.grid(row=0, column=1, sticky="ew", pady=6)
            ctk.CTkLabel(
                bloque_txt,
                text=info.nombre,
                font=(FUENTE_UI, 13, "bold"),
                text_color=PALETA["texto"],
                anchor="w",
            ).pack(anchor="w")
            ctk.CTkLabel(
                bloque_txt,
                text=str(CLASES_CATASTROFES[info.clave]["descripcion"]),
                font=(FUENTE_UI, 10.5),
                text_color=PALETA["texto_sec"],
                anchor="w",
            ).pack(anchor="w")

            ctk.CTkLabel(
                fila,
                text=f"{info.conteo}",
                font=(FUENTE_UI, 13, "bold"),
                text_color=info.color_hex,
                padx=12,
            ).grid(row=0, column=2, sticky="e")

            self._clases_widgets.append(fila)

    def _agregar_imagenes_dataset(self) -> None:
        rutas = filedialog.askopenfilenames(
            title="Seleccionar imágenes de catástrofes",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if not rutas:
            return
        nombre_sel = self.opt_clase_destino.get()
        clave = self._mapa_nombre_a_clave[nombre_sel]
        self.lbl_aviso_dataset.configure(text=f"Importando {len(rutas)} imágenes a {nombre_sel}...")

        def tarea() -> None:
            agregadas, omitidas = self.motor.gestor.agregar_imagenes_desde_rutas(
                clave, [Path(r) for r in rutas]
            )
            self._programar_ui(lambda: self._al_importar_dataset(nombre_sel, agregadas, omitidas))

        threading.Thread(target=tarea, daemon=True).start()

    def _al_importar_dataset(self, nombre_clase: str, agregadas: int, omitidas: int) -> None:
        msg = f"Se agregaron {agregadas} imágenes a {nombre_clase}"
        if omitidas > 0:
            msg += f" ({omitidas} omitidas por formato/tamaño)."
        else:
            msg += ". Pulsa Reentrenar en la pestaña Modelo cuando termines."
        self.lbl_aviso_dataset.configure(text=msg)
        self._refrescar_dataset_async()

    def _capturar_fotograma_actual(self) -> None:
        if self._ultimo_frame_bgr is None:
            self.lbl_aviso_dataset.configure(
                text="No hay fotograma activo en cámara ni en video para capturar."
            )
            return
        nombre_sel = self.opt_clase_destino.get()
        clave = self._mapa_nombre_a_clave[nombre_sel]
        copia = self._ultimo_frame_bgr.copy()

        def tarea() -> None:
            self.motor.gestor.guardar_fotograma_en_clase(clave, copia)
            self._programar_ui(
                lambda: (
                    self.lbl_aviso_dataset.configure(
                        text=f"Fotograma guardado en {nombre_sel}. Puedes seguir capturando o reentrenar."
                    ),
                    self._refrescar_dataset_async(),
                )
            )

        threading.Thread(target=tarea, daemon=True).start()

    # ------------------------------------------------------------------
    # Estado superior y cierre limpio
    # ------------------------------------------------------------------
    def _programar_ui(self, fn) -> None:
        if self._cerrando:
            return
        try:
            self.after(0, fn)
        except RuntimeError:
            pass

    def _actualizar_pill_estado(self) -> None:
        if self._ocupado_modelo:
            self.lbl_estado_top.configure(
                text=f"● Procesando · {self.motor.tipo_modelo}",
                text_color=PALETA["ambar"],
            )
            return

        if not self.motor.modelo_listo:
            self.lbl_estado_top.configure(
                text=f"● Sin pesos · {self.motor.tipo_modelo}",
                text_color=PALETA["rojo"],
            )
            return

        if self.modo_fuente == "video":
            if not self.video_cargado:
                texto, color = "● Video · Esperando archivo", PALETA["texto_sec"]
            elif self.video_reproduciendo:
                texto, color = f"● Video · {self.motor.tipo_modelo}", PALETA["verde"]
            else:
                texto, color = f"● Video en pausa · {self.motor.tipo_modelo}", PALETA["ambar"]
        else:
            if not self.camara_disponible:
                texto, color = "● Cámara no disponible", PALETA["rojo"]
            elif self.camara_activa:
                texto, color = f"● En vivo · {self.motor.tipo_modelo}", PALETA["verde"]
            else:
                texto, color = f"● Cámara en pausa · {self.motor.tipo_modelo}", PALETA["ambar"]

        self.lbl_estado_top.configure(text=texto, text_color=color)

    def _al_cerrar(self) -> None:
        self._cerrando = True
        self.worker.detener()
        self._liberar_camara()
        self._liberar_video()
        self.destroy()


def main() -> None:
    app = AppReconocimientoCatastrofes(abrir_camara_al_inicio=True)
    app.mainloop()


if __name__ == "__main__":
    main()
