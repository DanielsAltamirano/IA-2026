from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from tkinter import messagebox
from typing import Dict, List, Optional, Tuple

import customtkinter as ctk
import cv2 as cv
from PIL import Image, ImageDraw, ImageFont

from motor_facial import (
    BASE_DIR,
    CONFIG_MODELOS,
    MotorReconocimiento,
    PersonaInfo,
    ResultadoRostro,
    ResumenEntrenamiento,
    UMBRAL_NITIDEZ,
    calcular_nitidez,
    enumerar_camaras_windows,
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
    "rojo_fondo": ("#FDECEC", "#33181C"),
    "rojo_hover": ("#FAD4D4", "#4A2026"),
    "ambar": ("#B25000", "#FF9F0A"),
    "btn_sec": ("#E5E7EB", "#252A36"),
    "btn_sec_hover": ("#D1D5DB", "#323848"),
    "video_bg": ("#111318", "#08090C"),
}

FUENTE_UI = "Segoe UI"

ETIQUETA_A_MODELO = {
    "CNN": "CNN",
    "LBPH": "LBPH",
    "Eigen": "Eigenfaces",
    "Fisher": "Fisherfaces",
}
MODELO_A_ETIQUETA = {v: k for k, v in ETIQUETA_A_MODELO.items()}


def _cargar_fuente_pil(tamano: int, negrita: bool = False) -> ImageFont.ImageFont:
    """Carga Segoe UI desde Windows para dibujar etiquetas nítidas con acentos y ñ."""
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


def _crear_avatar_redondeado(ruta: Optional[Path], tamano: int = 38) -> Image.Image:
    """Genera miniatura redondeada a partir de la primera foto de la persona."""
    if ruta and ruta.exists():
        try:
            with Image.open(ruta) as img:
                img_rgb = img.convert("RGB").resize((tamano, tamano), Image.Resampling.LANCZOS)
        except OSError:
            img_rgb = Image.new("RGB", (tamano, tamano), (60, 68, 86))
    else:
        img_rgb = Image.new("RGB", (tamano, tamano), (60, 68, 86))

    mascara = Image.new("L", (tamano, tamano), 0)
    draw = ImageDraw.Draw(mascara)
    draw.rounded_rectangle((0, 0, tamano - 1, tamano - 1), radius=11, fill=255)

    salida = Image.new("RGBA", (tamano, tamano), (0, 0, 0, 0))
    salida.paste(img_rgb, (0, 0), mascara)
    return salida


class AppReconocimientoFacial(ctk.CTk):
    """Interfaz gráfica responsiva para reconocimiento facial con CNN propia y modelos clásicos."""

    def __init__(
        self,
        abrir_camara_al_inicio: bool = True,
        tamano_inicial: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Reconocimiento Facial — CNN Propia")
        self._configurar_ventana(tamano_inicial)
        self.configure(fg_color=PALETA["fondo"])

        # Arranque instantáneo: diferimos la carga de TensorFlow/Keras a un hilo secundario
        self.motor = MotorReconocimiento(BASE_DIR, cargar_en_inicio=False)

        self.cap: Optional[cv.VideoCapture] = None
        self.camara_activa = True
        self.camara_disponible = False
        self.modo_espejo = True
        self._cerrando = False
        self._camaras: List[Tuple[int, str]] = []
        self._camara_idx: int = 0
        self._camara_nombre: str = ""
        self._camara_etiqueta_a_idx: Dict[str, int] = {}

        self._ocupado_async = True
        self._capturando = False
        self._captura_nombre = ""
        self._captura_meta = 120
        self._captura_actual = 0
        self._ultimo_guardado_ts = 0.0
        self._frames_borrosos_seguidos = 0
        self._aviso_nitidez = ""

        self._fuente_etiqueta = _cargar_fuente_pil(14, negrita=True)
        self._fuente_hud = _cargar_fuente_pil(13, negrita=True)
        self._avatar_pil_cache: Dict[Tuple[str, str], Image.Image] = {}
        self._avatar_ctk_refs: List[ctk.CTkImage] = []
        self._img_video_ref: Optional[ctk.CTkImage] = None
        self._filas_widgets: List[ctk.CTkFrame] = []
        self._switches_personas: List[ctk.CTkSwitch] = []
        self._botones_eliminar: List[ctk.CTkButton] = []
        self._serial_lista = 0
        self._after_video_id: Optional[str] = None

        self._construir_interfaz()
        self._sincronizar_controles_modelo()
        self._aplicar_estado_controles()
        self._actualizar_pill_estado("⟳ Cargando CNN...")

        if abrir_camara_al_inicio:
            self._refrescar_lista_camaras(seleccionar_preferida=True)
            self._iniciar_camara(self._camara_idx)
        else:
            self._camaras = [(0, "USB Camera")]
            self._camara_etiqueta_a_idx = {"0 · USB Camera": 0}
            self.opt_camara.configure(values=["0 · USB Camera", "↻ Detectar cámaras"])
            self.opt_camara.set("0 · USB Camera")

        self.after(40, self._iniciar_carga_asincrona)
        self.protocol("WM_DELETE_WINDOW", self._al_cerrar)
        self._after_video_id = self.after(30, self._bucle_video)

    def _configurar_ventana(self, tamano_inicial: Optional[Tuple[int, int]]) -> None:
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        if tamano_inicial is not None:
            w, h = tamano_inicial
        else:
            w = min(1240, max(880, int(sw * 0.88)))
            h = min(760, max(560, int(sh * 0.85)))

        self.compacto = (w <= 1120 or h <= 670 or sw <= 1400 or sh <= 820)
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 12)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(860, 560)

    # ------------------------------------------------------------------
    # Construcción de interfaz responsiva (Laptop + Monitor grande)
    # ------------------------------------------------------------------
    def _construir_interfaz(self) -> None:
        pad_ext = 14 if self.compacto else 20
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._construir_header(pad_ext)

        contenido = ctk.CTkFrame(self, fg_color="transparent")
        contenido.grid(row=1, column=0, sticky="nsew", padx=pad_ext, pady=(2, pad_ext))
        contenido.grid_columnconfigure(0, weight=1)
        contenido.grid_columnconfigure(1, weight=0)
        contenido.grid_rowconfigure(0, weight=1)

        self._construir_panel_video(contenido)
        self._construir_panel_lateral_tabulado(contenido)

    def _construir_header(self, pad_ext: int) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=pad_ext + 2, pady=(10 if self.compacto else 14, 6))
        header.grid_columnconfigure(0, weight=1)

        bloque_titulo = ctk.CTkFrame(header, fg_color="transparent")
        bloque_titulo.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            bloque_titulo,
            text="Reconocimiento Facial",
            font=(FUENTE_UI, 19 if self.compacto else 22, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            bloque_titulo,
            text="CNN propia desde cero (Keras) · Detección Haar multifacial",
            font=(FUENTE_UI, 11 if self.compacto else 12),
            text_color=PALETA["texto_sec"],
        ).grid(row=1, column=0, sticky="w")

        controles_der = ctk.CTkFrame(header, fg_color="transparent")
        controles_der.grid(row=0, column=1, sticky="e")

        self.pill_estado = ctk.CTkFrame(
            controles_der,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=14,
        )
        self.pill_estado.pack(side="left", padx=(0, 10))

        self.lbl_estado_top = ctk.CTkLabel(
            self.pill_estado,
            text="⟳ Cargando CNN...",
            font=(FUENTE_UI, 11 if self.compacto else 12, "bold"),
            text_color=PALETA["ambar"],
            padx=12,
            pady=5,
        )
        self.lbl_estado_top.pack()

        self.seg_tema = ctk.CTkSegmentedButton(
            controles_der,
            values=["Oscuro", "Claro"],
            command=self._cambiar_tema,
            font=(FUENTE_UI, 11 if self.compacto else 12, "bold"),
            corner_radius=11,
            height=30,
            width=126,
        )
        self.seg_tema.set("Oscuro")
        self.seg_tema.pack(side="left")

    def _construir_panel_video(self, parent: ctk.CTkFrame) -> None:
        gap = 12 if self.compacto else 16
        pad_in = 10 if self.compacto else 14

        tarjeta = ctk.CTkFrame(
            parent,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
        )
        tarjeta.grid(row=0, column=0, sticky="nsew", padx=(0, gap))
        tarjeta.grid_columnconfigure(0, weight=1)
        tarjeta.grid_rowconfigure(0, weight=1)

        self.marco_video = ctk.CTkFrame(
            tarjeta,
            fg_color=PALETA["video_bg"],
            corner_radius=14,
        )
        self.marco_video.grid(row=0, column=0, sticky="nsew", padx=pad_in, pady=(pad_in, 8))
        self.marco_video.grid_columnconfigure(0, weight=1)
        self.marco_video.grid_rowconfigure(0, weight=1)

        self.lbl_video = ctk.CTkLabel(self.marco_video, text="", fg_color="transparent")
        self.lbl_video.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        self.panel_sin_camara = ctk.CTkFrame(self.marco_video, fg_color="transparent")
        ctk.CTkLabel(
            self.panel_sin_camara,
            text="Cámara no disponible",
            font=(FUENTE_UI, 17, "bold"),
            text_color="#F5F5F7",
        ).pack(pady=(0, 6))
        ctk.CTkLabel(
            self.panel_sin_camara,
            text="Conecta una cámara web o cierra otra app que la esté usando.",
            font=(FUENTE_UI, 12),
            text_color="#98989F",
        ).pack(pady=(0, 12))
        ctk.CTkButton(
            self.panel_sin_camara,
            text="Reintentar cámara",
            command=self._iniciar_camara,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            corner_radius=11,
            height=34,
            font=(FUENTE_UI, 12, "bold"),
        ).pack()

        # Barra de captura guiada (visible solo durante registro)
        self.banner_captura = ctk.CTkFrame(
            tarjeta,
            fg_color=PALETA["subtarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=13,
        )
        self.banner_captura.grid_columnconfigure(0, weight=1)

        fila_cap_top = ctk.CTkFrame(self.banner_captura, fg_color="transparent")
        fila_cap_top.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 4))
        fila_cap_top.grid_columnconfigure(0, weight=1)

        self.lbl_guia_captura = ctk.CTkLabel(
            fila_cap_top,
            text="Capturando rostro...",
            font=(FUENTE_UI, 12, "bold"),
            text_color=PALETA["texto"],
            anchor="w",
        )
        self.lbl_guia_captura.grid(row=0, column=0, sticky="w")

        self.lbl_contador_captura = ctk.CTkLabel(
            fila_cap_top,
            text="0 / 120",
            font=(FUENTE_UI, 12, "bold"),
            text_color=PALETA["acento"],
        )
        self.lbl_contador_captura.grid(row=0, column=1, sticky="e", padx=(8, 10))

        ctk.CTkButton(
            fila_cap_top,
            text="Cancelar",
            command=self._cancelar_captura,
            width=78,
            height=26,
            corner_radius=9,
            fg_color=PALETA["rojo_fondo"],
            hover_color=PALETA["rojo_hover"],
            text_color=PALETA["rojo"],
            font=(FUENTE_UI, 11, "bold"),
        ).grid(row=0, column=2, sticky="e")

        self.barra_captura = ctk.CTkProgressBar(
            self.banner_captura,
            height=7,
            corner_radius=4,
            progress_color=PALETA["acento"],
        )
        self.barra_captura.grid(row=1, column=0, sticky="ew", padx=12, pady=(2, 8))
        self.barra_captura.set(0)

        dock = ctk.CTkFrame(tarjeta, fg_color="transparent")
        dock.grid(row=2, column=0, sticky="ew", padx=pad_in, pady=(0, pad_in))
        dock.grid_columnconfigure(2, weight=1)

        btn_w = 120 if self.compacto else 132
        self.btn_pausa = ctk.CTkButton(
            dock,
            text="Pausar cámara",
            command=self._alternar_camara,
            fg_color=PALETA["btn_sec"],
            hover_color=PALETA["btn_sec_hover"],
            text_color=PALETA["texto"],
            corner_radius=11,
            height=30 if self.compacto else 32,
            width=btn_w,
            font=(FUENTE_UI, 11 if self.compacto else 12, "bold"),
        )
        self.btn_pausa.grid(row=0, column=0, padx=(0, 8))

        self.btn_espejo = ctk.CTkButton(
            dock,
            text="Espejo: Sí",
            command=self._alternar_espejo,
            fg_color=PALETA["btn_sec"],
            hover_color=PALETA["btn_sec_hover"],
            text_color=PALETA["texto"],
            corner_radius=11,
            height=30 if self.compacto else 32,
            width=98,
            font=(FUENTE_UI, 11 if self.compacto else 12, "bold"),
        )
        self.btn_espejo.grid(row=0, column=1)

        self.lbl_resumen_dataset = ctk.CTkLabel(
            dock,
            text="Cargando dataset...",
            font=(FUENTE_UI, 11 if self.compacto else 12),
            text_color=PALETA["texto_sec"],
            anchor="e",
        )
        self.lbl_resumen_dataset.grid(row=0, column=2, sticky="e")

        fila_cam = ctk.CTkFrame(dock, fg_color="transparent")
        fila_cam.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(7, 0))
        fila_cam.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            fila_cam,
            text="Cámara",
            font=(FUENTE_UI, 11 if self.compacto else 12, "bold"),
            text_color=PALETA["texto_sec"],
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))

        self.opt_camara = ctk.CTkOptionMenu(
            fila_cam,
            values=["0 · USB Camera", "↻ Detectar cámaras"],
            command=self._al_seleccionar_camara,
            height=29 if self.compacto else 31,
            corner_radius=10,
            fg_color=PALETA["btn_sec"],
            button_color=PALETA["acento"],
            button_hover_color=PALETA["acento_hover"],
            text_color=PALETA["texto"],
            font=(FUENTE_UI, 11 if self.compacto else 12),
            dynamic_resizing=False,
        )
        self.opt_camara.grid(row=0, column=1, sticky="ew", padx=(0, 8))

        self.btn_cambiar_camara = ctk.CTkButton(
            fila_cam,
            text="↻ Cambiar",
            command=self._cambiar_siguiente_camara,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            text_color="#FFFFFF",
            corner_radius=10,
            height=29 if self.compacto else 31,
            width=96,
            font=(FUENTE_UI, 11 if self.compacto else 12, "bold"),
        )
        self.btn_cambiar_camara.grid(row=0, column=2, sticky="e")

    def _construir_panel_lateral_tabulado(self, parent: ctk.CTkFrame) -> None:
        ancho_sidebar = 335 if self.compacto else 385
        sidebar = ctk.CTkFrame(
            parent,
            fg_color=PALETA["tarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=18,
            width=ancho_sidebar,
        )
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(0, weight=1)

        self.tabs = ctk.CTkTabview(
            sidebar,
            fg_color="transparent",
            segmented_button_fg_color=PALETA["subtarjeta"],
            segmented_button_selected_color=PALETA["acento"],
            segmented_button_selected_hover_color=PALETA["acento_hover"],
            corner_radius=14,
        )
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=10, pady=(4, 10))
        self.tabs.add("Personas")
        self.tabs.add("Modelo IA")

        self._construir_tab_personas(self.tabs.tab("Personas"))
        self._construir_tab_modelo(self.tabs.tab("Modelo IA"))

    def _construir_tab_personas(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        # Subtarjeta compacta de alta por nombre
        reg_card = ctk.CTkFrame(
            tab,
            fg_color=PALETA["subtarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=14,
        )
        reg_card.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 10))
        reg_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            reg_card,
            text="Registrar nueva persona",
            font=(FUENTE_UI, 13 if self.compacto else 14, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 6))

        self.entry_nombre = ctk.CTkEntry(
            reg_card,
            placeholder_text="Nombre completo (ej. Sofía)",
            height=34,
            corner_radius=10,
            font=(FUENTE_UI, 12),
            border_width=1,
        )
        self.entry_nombre.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        self.entry_nombre.bind("<Return>", lambda _e: self._iniciar_captura())

        fila_m = ctk.CTkFrame(reg_card, fg_color="transparent")
        fila_m.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 8))
        fila_m.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            fila_m,
            text="Muestras",
            font=(FUENTE_UI, 11),
            text_color=PALETA["texto_sec"],
        ).grid(row=0, column=0, sticky="w")

        self.seg_muestras = ctk.CTkSegmentedButton(
            fila_m,
            values=["80", "120", "180"],
            height=26,
            width=145,
            corner_radius=9,
            font=(FUENTE_UI, 11, "bold"),
        )
        self.seg_muestras.set("120")
        self.seg_muestras.grid(row=0, column=1, sticky="e")

        self.btn_capturar = ctk.CTkButton(
            reg_card,
            text="Capturar rostro",
            command=self._iniciar_captura,
            fg_color=PALETA["acento"],
            hover_color=PALETA["acento_hover"],
            height=34,
            corner_radius=10,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_capturar.grid(row=3, column=0, sticky="ew", padx=12, pady=(0, 6))

        self.lbl_aviso_registro = ctk.CTkLabel(
            reg_card,
            text="Varía ángulos, distancia y expresión al capturar.",
            font=(FUENTE_UI, 10 if self.compacto else 11),
            text_color=PALETA["texto_sec"],
            anchor="w",
        )
        self.lbl_aviso_registro.grid(row=4, column=0, sticky="ew", padx=12, pady=(0, 9))

        # Lista amplia con scroll para usuarios registrados
        lista_wrap = ctk.CTkFrame(tab, fg_color="transparent")
        lista_wrap.grid(row=1, column=0, sticky="nsew", padx=2)
        lista_wrap.grid_columnconfigure(0, weight=1)
        lista_wrap.grid_rowconfigure(1, weight=1)

        cab = ctk.CTkFrame(lista_wrap, fg_color="transparent")
        cab.grid(row=0, column=0, sticky="ew", padx=6, pady=(0, 4))
        cab.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            cab,
            text="Personas registradas",
            font=(FUENTE_UI, 13 if self.compacto else 14, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w")

        self.badge_personas = ctk.CTkLabel(
            cab,
            text="0",
            font=(FUENTE_UI, 11, "bold"),
            fg_color=PALETA["subtarjeta"],
            text_color=PALETA["texto_sec"],
            corner_radius=9,
            padx=9,
            pady=1,
        )
        self.badge_personas.grid(row=0, column=1, sticky="e")

        self.scroll_personas = ctk.CTkScrollableFrame(lista_wrap, fg_color="transparent")
        self.scroll_personas.grid(row=1, column=0, sticky="nsew")
        self.scroll_personas.grid_columnconfigure(0, weight=1)

    def _construir_tab_modelo(self, tab: ctk.CTkFrame) -> None:
        tab.grid_columnconfigure(0, weight=1)

        card_alg = ctk.CTkFrame(
            tab,
            fg_color=PALETA["subtarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=14,
        )
        card_alg.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 10))
        card_alg.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card_alg,
            text="Algoritmo de reconocimiento",
            font=(FUENTE_UI, 13 if self.compacto else 14, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(12, 8))

        self.seg_modelo = ctk.CTkSegmentedButton(
            card_alg,
            values=["CNN", "LBPH", "Eigen", "Fisher"],
            command=self._al_cambiar_modelo,
            height=30,
            corner_radius=10,
            font=(FUENTE_UI, 11, "bold"),
        )
        self.seg_modelo.set(MODELO_A_ETIQUETA[self.motor.tipo_modelo])
        self.seg_modelo.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 10))

        fila_u = ctk.CTkFrame(card_alg, fg_color="transparent")
        fila_u.grid(row=2, column=0, sticky="ew", padx=12)
        fila_u.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            fila_u,
            text="Umbral de aceptación",
            font=(FUENTE_UI, 12),
            text_color=PALETA["texto_sec"],
        ).grid(row=0, column=0, sticky="w")

        self.lbl_umbral_val = ctk.CTkLabel(
            fila_u,
            text="75%",
            font=(FUENTE_UI, 12, "bold"),
            text_color=PALETA["acento"],
        )
        self.lbl_umbral_val.grid(row=0, column=1, sticky="e")

        self.slider_umbral = ctk.CTkSlider(
            card_alg,
            from_=0.50,
            to=0.95,
            command=self._al_mover_umbral,
            height=16,
            button_color=PALETA["acento"],
            progress_color=PALETA["acento"],
        )
        self.slider_umbral.grid(row=3, column=0, sticky="ew", padx=12, pady=(4, 0))

        leyenda = ctk.CTkFrame(card_alg, fg_color="transparent")
        leyenda.grid(row=4, column=0, sticky="ew", padx=12, pady=(2, 10))
        leyenda.grid_columnconfigure(0, weight=1)
        self.lbl_leyenda_izq = ctk.CTkLabel(
            leyenda, text="Más flexible", font=(FUENTE_UI, 10), text_color=PALETA["texto_sec"]
        )
        self.lbl_leyenda_izq.grid(row=0, column=0, sticky="w")
        self.lbl_leyenda_der = ctk.CTkLabel(
            leyenda, text="Más estricto", font=(FUENTE_UI, 10), text_color=PALETA["texto_sec"]
        )
        self.lbl_leyenda_der.grid(row=0, column=1, sticky="e")

        self.btn_reentrenar = ctk.CTkButton(
            card_alg,
            text="Reentrenar modelo activo",
            command=lambda: self._lanzar_entrenamiento(
                f"Reentrenando {self.motor.tipo_modelo}...",
                solo_modelo=self.motor.tipo_modelo,
            ),
            fg_color=PALETA["btn_sec"],
            hover_color=PALETA["btn_sec_hover"],
            text_color=PALETA["texto"],
            height=34,
            corner_radius=10,
            font=(FUENTE_UI, 12, "bold"),
        )
        self.btn_reentrenar.grid(row=5, column=0, sticky="ew", padx=12, pady=(0, 6))

        self.lbl_estado_modelo = ctk.CTkLabel(
            card_alg,
            text="Inicializando...",
            font=(FUENTE_UI, 11),
            text_color=PALETA["texto_sec"],
            anchor="w",
            wraplength=290,
            justify="left",
        )
        self.lbl_estado_modelo.grid(row=6, column=0, sticky="ew", padx=12, pady=(0, 12))

        # Tarjeta de métricas de la CNN propia
        card_met = ctk.CTkFrame(
            tab,
            fg_color=PALETA["subtarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=14,
        )
        card_met.grid(row=1, column=0, sticky="ew", padx=4)
        card_met.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card_met,
            text="Métricas del modelo (CNN propia)",
            font=(FUENTE_UI, 13 if self.compacto else 14, "bold"),
            text_color=PALETA["texto"],
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 6))

        self.lbl_metricas_cnn = ctk.CTkLabel(
            card_met,
            text="Sin métricas registradas aún.",
            font=(FUENTE_UI, 11),
            text_color=PALETA["texto_sec"],
            justify="left",
            anchor="w",
        )
        self.lbl_metricas_cnn.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))

    # ------------------------------------------------------------------
    # Arranque diferido de TensorFlow + carga de lista sin congelar UI
    # ------------------------------------------------------------------
    def _iniciar_carga_asincrona(self) -> None:
        def tarea() -> None:
            personas, avatares = self._preparar_datos_lista()
            if not self._cerrando:
                self.after(0, lambda p=personas, av=avatares: self._aplicar_lista_personas(p, av))

            if self.motor.necesita_entrenar("CNN"):
                self._notificar_estado_async("Entrenando CNN propia inicial...")
                resumen = self.motor.entrenar(
                    callback_estado=lambda m: self._notificar_estado_async(m),
                    solo_modelo="CNN",
                )
            else:
                ok = self.motor.cargar_modelo_activo(self.motor.tipo_modelo)
                if not ok and any(p.activo and p.total_fotos > 0 for p in personas):
                    # Si solo hay 1 persona activa o falta archivo, cae a LBPH o entrena
                    activas = [p for p in personas if p.activo and p.total_fotos > 0]
                    modelo_fallback = "LBPH" if len(activas) == 1 else self.motor.tipo_modelo
                    if len(activas) == 1 and self.motor.tipo_modelo == "CNN":
                        self.motor._auto_fallback_lbph = True
                    self.motor.tipo_modelo = modelo_fallback
                    resumen = self.motor.entrenar(
                        callback_estado=lambda m: self._notificar_estado_async(m),
                        solo_modelo=modelo_fallback,
                    )
                else:
                    resumen = ResumenEntrenamiento(
                        exito=True,
                        mensaje=f"{self.motor.tipo_modelo} listo",
                        personas_activas=sum(1 for p in personas if p.activo and p.total_fotos > 0),
                        total_imagenes=sum(p.total_fotos for p in personas if p.activo),
                        modelos_entrenados=[self.motor.tipo_modelo],
                        tiempo_seg=0.0,
                    )

            personas2, avatares2 = self._preparar_datos_lista()
            if not self._cerrando:
                self.after(
                    0,
                    lambda r=resumen, p=personas2, av=avatares2: self._al_terminar_operacion(r, p, av),
                )

        threading.Thread(target=tarea, daemon=True).start()

    # ------------------------------------------------------------------
    # Gestión de cámaras (Laptop / Galaxy S26 Ultra) y bucle de video
    # ------------------------------------------------------------------
    @staticmethod
    def _etiqueta_camara(idx: int, nombre: str) -> str:
        corto = nombre if len(nombre) <= 34 else nombre[:31].rstrip() + "..."
        return f"{idx} · {corto}"

    def _refrescar_lista_camaras(self, seleccionar_preferida: bool = False) -> None:
        camaras = enumerar_camaras_windows()
        if not camaras:
            camaras = [(0, "USB Camera")]
        self._camaras = camaras

        etiquetas: List[str] = []
        mapa: Dict[str, int] = {}
        for idx, nombre in camaras:
            et = self._etiqueta_camara(idx, nombre)
            etiquetas.append(et)
            mapa[et] = idx

        self._camara_etiqueta_a_idx = mapa
        self.opt_camara.configure(values=etiquetas + ["↻ Detectar cámaras"])

        if seleccionar_preferida:
            pref = self.motor.gestor.obtener_camara_preferida().strip().casefold()
            encontrado = None
            if pref:
                for idx, nombre in camaras:
                    if nombre.casefold() == pref or pref in nombre.casefold():
                        encontrado = (idx, nombre)
                        break
            if encontrado is not None:
                self._camara_idx, self._camara_nombre = encontrado
            else:
                self._camara_idx, self._camara_nombre = camaras[0]
        else:
            actual = next((c for c in camaras if c[0] == self._camara_idx), camaras[0])
            self._camara_idx, self._camara_nombre = actual

        self.opt_camara.set(self._etiqueta_camara(self._camara_idx, self._camara_nombre))

    def _al_seleccionar_camara(self, etiqueta: str) -> None:
        if self._capturando:
            self.opt_camara.set(self._etiqueta_camara(self._camara_idx, self._camara_nombre))
            return
        if "Detectar" in etiqueta:
            self._refrescar_lista_camaras(seleccionar_preferida=False)
            self._iniciar_camara(self._camara_idx)
            return
        idx = self._camara_etiqueta_a_idx.get(etiqueta, 0)
        if idx != self._camara_idx or not self.camara_disponible:
            self._iniciar_camara(idx)

    def _cambiar_siguiente_camara(self) -> None:
        if self._capturando:
            return
        self._refrescar_lista_camaras(seleccionar_preferida=False)
        if len(self._camaras) <= 1:
            self._iniciar_camara(self._camara_idx)
            return
        indices = [c[0] for c in self._camaras]
        pos = indices.index(self._camara_idx) if self._camara_idx in indices else 0
        siguiente_idx = indices[(pos + 1) % len(indices)]
        self._iniciar_camara(siguiente_idx)

    def _iniciar_camara(self, indice: Optional[int] = None) -> None:
        self._liberar_camara()
        if indice is not None:
            self._camara_idx = int(indice)
        if not self._camaras:
            self._camaras = [(self._camara_idx, f"Cámara {self._camara_idx}")]

        nombre = next((n for i, n in self._camaras if i == self._camara_idx), f"Cámara {self._camara_idx}")
        self._camara_nombre = nombre
        es_virtual = any(k in nombre.lower() for k in ("virtual", "s26", "galaxy", "phone"))

        apis = [cv.CAP_MSMF, cv.CAP_DSHOW, cv.CAP_ANY] if os.name == "nt" else [cv.CAP_ANY]
        cap_valido = None
        for api in apis:
            cap = cv.VideoCapture(self._camara_idx, api)
            if not cap.isOpened():
                cap.release()
                continue
            resoluciones = [(1920, 1080), (1280, 720)] if es_virtual else [(1280, 720)]
            abrio_frame = False
            for rw, rh in resoluciones:
                cap.set(cv.CAP_PROP_FRAME_WIDTH, rw)
                cap.set(cv.CAP_PROP_FRAME_HEIGHT, rh)
                ok, frame_prueba = cap.read()
                if ok and frame_prueba is not None:
                    abrio_frame = True
                    break
            if abrio_frame:
                cap_valido = cap
                break
            cap.release()

        if cap_valido is not None:
            self.cap = cap_valido
            self.camara_disponible = True
            self.camara_activa = True
            self.panel_sin_camara.grid_forget()
            self.btn_pausa.configure(text="Pausar cámara")
            et = self._etiqueta_camara(self._camara_idx, self._camara_nombre)
            if self._camara_nombre:
                self.motor.gestor.guardar_camara_preferida(self._camara_nombre)
            self.opt_camara.set(et)
        else:
            self.cap = None
            self.camara_disponible = False
            self.panel_sin_camara.grid(row=0, column=0)
        self._actualizar_pill_estado()

    def _liberar_camara(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def _alternar_camara(self) -> None:
        if not self.camara_disponible:
            self._iniciar_camara()
            return
        self.camara_activa = not self.camara_activa
        self.btn_pausa.configure(
            text="Pausar cámara" if self.camara_activa else "Reanudar cámara"
        )
        self._actualizar_pill_estado()

    def _alternar_espejo(self) -> None:
        self.modo_espejo = not self.modo_espejo
        self.btn_espejo.configure(text="Espejo: Sí" if self.modo_espejo else "Espejo: No")

    def _cambiar_tema(self, valor: str) -> None:
        ctk.set_appearance_mode("dark" if valor == "Oscuro" else "light")

    def _escalar_para_render(self, frame_bgr) -> Tuple[object, float]:
        """Escala manteniendo proporción tanto en video horizontal como vertical (teléfono)."""
        h, w = frame_bgr.shape[:2]
        max_w, max_h = (540, 960) if h > w else (960, 540)
        if w <= max_w and h <= max_h:
            return frame_bgr, 1.0
        escala = min(max_w / w, max_h / h)
        nw = max(1, int(w * escala))
        nh = max(1, int(h * escala))
        return cv.resize(frame_bgr, (nw, nh), interpolation=cv.INTER_AREA), escala

    def _bucle_video(self) -> None:
        if self._cerrando:
            return

        if self.camara_disponible and self.camara_activa and self.cap is not None:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.camara_disponible = False
                self._liberar_camara()
                self.panel_sin_camara.grid(row=0, column=0)
                self._actualizar_pill_estado()
            else:
                if self.modo_espejo:
                    frame = cv.flip(frame, 1)

                if self._capturando:
                    imagen_render = self._procesar_frame_captura(frame)
                else:
                    resultados = self.motor.analizar_frame(frame)
                    imagen_render = self._dibujar_overlays_reconocimiento(frame, resultados)

                self._mostrar_imagen_en_video(imagen_render)

        self._after_video_id = self.after(28, self._bucle_video)

    def _procesar_frame_captura(self, frame_bgr) -> Image.Image:
        gris = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
        caras = self.motor.detectar_rostros(gris)
        frame_vis, esc = self._escalar_para_render(frame_bgr)
        rgb = cv.cvtColor(frame_vis, cv.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).convert("RGBA")
        overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        if caras:
            x, y, w, h = caras[0]
            ahora = time.monotonic()
            roi_gris = self.motor.extraer_rostro_alineado(gris, (x, y, w, h))
            nitidez = calcular_nitidez(roi_gris)

            if ahora - self._ultimo_guardado_ts >= 0.13 and self._captura_actual < self._captura_meta:
                if nitidez >= UMBRAL_NITIDEZ or self._frames_borrosos_seguidos >= 8:
                    self.motor.gestor.guardar_rostro(self._captura_nombre, roi_gris)
                    self._captura_actual += 1
                    self._ultimo_guardado_ts = ahora
                    self._frames_borrosos_seguidos = 0
                    self._aviso_nitidez = ""
                else:
                    self._frames_borrosos_seguidos += 1
                    self._aviso_nitidez = "Mantén el rostro firme (poca nitidez)"

            self._dibujar_caja_rostro(
                draw,
                int(x * esc), int(y * esc), int(w * esc), int(h * esc),
                f"Capturando · {self._captura_actual}/{self._captura_meta}",
                (10, 132, 255),
            )
            for (ox, oy, ow, oh) in caras[1:]:
                self._dibujar_caja_rostro(
                    draw, int(ox * esc), int(oy * esc), int(ow * esc), int(oh * esc),
                    "Ignorado", (142, 142, 147),
                )

        progreso = self._captura_actual / max(self._captura_meta, 1)
        if progreso < 0.20:
            consejo = "Paso 1/5: Mira de frente a la cámara"
        elif progreso < 0.40:
            consejo = "Paso 2/5: Gira suavemente hacia la izquierda"
        elif progreso < 0.60:
            consejo = "Paso 3/5: Gira suavemente hacia la derecha"
        elif progreso < 0.80:
            consejo = "Paso 4/5: Inclina un poco y varía distancia"
        else:
            consejo = "Paso 5/5: Cambia expresión (y lentes/luz si usas)"

        if self._aviso_nitidez:
            consejo = self._aviso_nitidez

        self.lbl_guia_captura.configure(text=consejo)
        self.lbl_contador_captura.configure(text=f"{self._captura_actual} / {self._captura_meta}")
        self.barra_captura.set(progreso)

        self._dibujar_hud_superior(
            draw,
            f"Capturando a {self._captura_nombre} · {self._captura_actual}/{self._captura_meta}",
            (10, 132, 255),
        )

        if self._captura_actual >= self._captura_meta:
            self.after(10, lambda: self._finalizar_captura(completada=True))

        return Image.alpha_composite(pil_img, overlay).convert("RGB")

    def _dibujar_overlays_reconocimiento(
        self, frame_bgr, resultados: List[ResultadoRostro]
    ) -> Image.Image:
        frame_vis, esc = self._escalar_para_render(frame_bgr)
        rgb = cv.cvtColor(frame_vis, cv.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).convert("RGBA")
        overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        reconocidos = 0
        desconocidos = 0
        for res in resultados:
            if res.reconocido:
                reconocidos += 1
                color = (48, 209, 88)
                etiqueta = f"{res.nombre} · {res.confianza_pct}%"
            else:
                desconocidos += 1
                color = (255, 69, 58)
                etiqueta = "Desconocido"
            self._dibujar_caja_rostro(
                draw,
                int(res.x * esc), int(res.y * esc), int(res.w * esc), int(res.h * esc),
                etiqueta, color,
            )

        total = len(resultados)
        if total == 0:
            hud_texto = "Sin rostros detectados"
            hud_color = (152, 152, 159)
        else:
            hud_texto = (
                f"{total} {'rostro' if total == 1 else 'rostros'}  ·  "
                f"{reconocidos} {'reconocido' if reconocidos == 1 else 'reconocidos'}  ·  "
                f"{desconocidos} {'desconocido' if desconocidos == 1 else 'desconocidos'}"
            )
            hud_color = (48, 209, 88) if desconocidos == 0 else (255, 69, 58)

        self._dibujar_hud_superior(draw, hud_texto, hud_color)
        return Image.alpha_composite(pil_img, overlay).convert("RGB")

    def _dibujar_hud_superior(
        self, draw: ImageDraw.ImageDraw, texto: str, color_punto: Tuple[int, int, int]
    ) -> None:
        bbox = draw.textbbox((0, 0), texto, font=self._fuente_hud)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x0, y0 = 12, 12
        pad_x, pad_y = 12, 7
        draw.rounded_rectangle(
            (x0, y0, x0 + tw + pad_x * 2 + 16, y0 + th + pad_y * 2),
            radius=13,
            fill=(16, 19, 26, 195),
            outline=(255, 255, 255, 35),
            width=1,
        )
        cy = y0 + pad_y + th // 2 + 1
        draw.ellipse((x0 + 11, cy - 4, x0 + 19, cy + 4), fill=(*color_punto, 255))
        draw.text((x0 + 26, y0 + pad_y - 1), texto, font=self._fuente_hud, fill=(245, 245, 247, 255))

    def _dibujar_caja_rostro(
        self,
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        w: int,
        h: int,
        etiqueta: str,
        color: Tuple[int, int, int],
    ) -> None:
        draw.rounded_rectangle((x, y, x + w, y + h), radius=10, outline=(*color, 110), width=1)

        largo = max(12, min(w, h) // 4)
        grosor = 3
        c = (*color, 245)
        draw.line([(x, y + largo), (x, y), (x + largo, y)], fill=c, width=grosor)
        draw.line([(x + w - largo, y), (x + w, y), (x + w, y + largo)], fill=c, width=grosor)
        draw.line([(x, y + h - largo), (x, y + h), (x + largo, y + h)], fill=c, width=grosor)
        draw.line([(x + w - largo, y + h), (x + w, y + h), (x + w, y + h - largo)], fill=c, width=grosor)

        tb = draw.textbbox((0, 0), etiqueta, font=self._fuente_etiqueta)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        px, py = 9, 4
        pill_w = tw + px * 2
        pill_h = th + py * 2
        pill_x = max(8, x + (w - pill_w) // 2)
        pill_y = y - pill_h - 6 if y - pill_h - 6 >= 6 else y + h + 6

        draw.rounded_rectangle(
            (pill_x, pill_y, pill_x + pill_w, pill_y + pill_h),
            radius=10,
            fill=(*color, 225),
        )
        draw.text((pill_x + px, pill_y + py - 1), etiqueta, font=self._fuente_etiqueta, fill=(255, 255, 255, 255))

    def _mostrar_imagen_en_video(self, img_rgb: Image.Image) -> None:
        cw = max(300, self.marco_video.winfo_width() - 10)
        ch = max(220, self.marco_video.winfo_height() - 10)
        iw, ih = img_rgb.size
        escala = min(cw / iw, ch / ih)
        nw = max(1, int(iw * escala))
        nh = max(1, int(ih * escala))

        ctk_img = ctk.CTkImage(light_image=img_rgb, dark_image=img_rgb, size=(nw, nh))
        self._img_video_ref = ctk_img
        self.lbl_video.configure(image=ctk_img)

    # ------------------------------------------------------------------
    # Captura de persona nueva o refuerzo de dataset
    # ------------------------------------------------------------------
    def _iniciar_captura(self) -> None:
        if self._capturando or self._ocupado_async:
            return
        if not self.camara_disponible:
            self._mostrar_aviso_registro("Necesitas una cámara activa para capturar rostros.", error=True)
            return

        valido, resultado = self.motor.gestor.validar_nombre(self.entry_nombre.get())
        if not valido:
            self._mostrar_aviso_registro(resultado, error=True)
            return

        nombre = resultado
        existente = self.motor.gestor.existe_persona(nombre)
        if existente:
            continuar = messagebox.askyesno(
                "Persona ya registrada",
                f'"{existente}" ya existe en el dataset.\n¿Deseas capturar más fotos para reforzar su perfil?',
            )
            if not continuar:
                return
            nombre = existente

        if not self.camara_activa:
            self._alternar_camara()

        self._captura_nombre = nombre
        self._captura_meta = int(self.seg_muestras.get())
        self._captura_actual = 0
        self._ultimo_guardado_ts = 0.0
        self._frames_borrosos_seguidos = 0
        self._aviso_nitidez = ""
        self._capturando = True

        self.banner_captura.grid(row=1, column=0, sticky="ew", padx=10 if self.compacto else 14, pady=(0, 8))
        self.barra_captura.set(0)
        self._aplicar_estado_controles()
        self._actualizar_pill_estado()
        self._mostrar_aviso_registro(f"Capturando muestras de {nombre}...", error=False)

    def _cancelar_captura(self) -> None:
        if self._capturando:
            self._finalizar_captura(completada=False)

    def _finalizar_captura(self, completada: bool) -> None:
        if not self._capturando:
            return
        self._capturando = False
        self.banner_captura.grid_forget()
        capturadas = self._captura_actual
        nombre = self._captura_nombre

        if completada:
            self.entry_nombre.delete(0, "end")
            self._mostrar_aviso_registro(
                f"Se guardaron {capturadas} fotos de {nombre}.", error=False
            )
        else:
            self._mostrar_aviso_registro(
                f"Captura detenida ({capturadas} fotos guardadas).", error=False
            )

        self._aplicar_estado_controles()
        self._actualizar_pill_estado()

        if capturadas >= 10:
            self._lanzar_entrenamiento(
                f"Entrenando modelo con {nombre}...",
                solo_modelo=None,
            )
        else:
            self._refrescar_lista_async()

    def _mostrar_aviso_registro(self, texto: str, error: bool) -> None:
        self.lbl_aviso_registro.configure(
            text=texto,
            text_color=PALETA["rojo"] if error else PALETA["texto_sec"],
        )

    # ------------------------------------------------------------------
    # Lista asíncrona y operaciones de disco fuera del hilo UI
    # ------------------------------------------------------------------
    def _preparar_datos_lista(self) -> Tuple[List[PersonaInfo], Dict[str, Image.Image]]:
        personas = self.motor.gestor.listar_personas()
        avatares: Dict[str, Image.Image] = {}
        claves_vigentes = set()
        for p in personas:
            clave = (p.nombre, str(p.ruta_miniatura or ""))
            claves_vigentes.add(clave)
            if clave not in self._avatar_pil_cache:
                self._avatar_pil_cache[clave] = _crear_avatar_redondeado(p.ruta_miniatura, 38)
            avatares[p.nombre] = self._avatar_pil_cache[clave]

        for k in [k for k in self._avatar_pil_cache if k not in claves_vigentes]:
            del self._avatar_pil_cache[k]

        return personas, avatares

    def _refrescar_lista_async(self) -> None:
        self._serial_lista += 1
        ticket = self._serial_lista

        def tarea() -> None:
            personas, avatares = self._preparar_datos_lista()
            if not self._cerrando:
                self.after(
                    0,
                    lambda t=ticket, p=personas, av=avatares: self._aplicar_si_vigente(t, p, av),
                )

        threading.Thread(target=tarea, daemon=True).start()

    def _aplicar_si_vigente(
        self, ticket: int, personas: List[PersonaInfo], avatares: Dict[str, Image.Image]
    ) -> None:
        if ticket != self._serial_lista:
            return
        self._aplicar_lista_personas(personas, avatares)

    def _aplicar_lista_personas(
        self, personas: List[PersonaInfo], avatares: Dict[str, Image.Image]
    ) -> None:
        for w in self._filas_widgets:
            w.destroy()
        self._filas_widgets.clear()
        self._switches_personas.clear()
        self._botones_eliminar.clear()
        self._avatar_ctk_refs.clear()

        activas = sum(1 for p in personas if p.activo and p.total_fotos > 0)
        total_fotos = sum(p.total_fotos for p in personas)

        self.badge_personas.configure(text=str(len(personas)))
        self.lbl_resumen_dataset.configure(
            text=f"{activas} activas · {total_fotos:,} muestras"
        )

        if not personas:
            vacio = ctk.CTkFrame(
                self.scroll_personas,
                fg_color=PALETA["subtarjeta"],
                corner_radius=12,
            )
            vacio.grid(row=0, column=0, sticky="ew", padx=4, pady=6)
            ctk.CTkLabel(
                vacio,
                text="Aún no hay personas registradas.\nAgrega un nombre arriba para comenzar.",
                font=(FUENTE_UI, 11),
                text_color=PALETA["texto_sec"],
                justify="center",
            ).pack(padx=12, pady=18)
            self._filas_widgets.append(vacio)
            return

        for idx, p in enumerate(personas):
            fila = self._crear_fila_persona(p, avatares.get(p.nombre))
            fila.grid(row=idx, column=0, sticky="ew", padx=2, pady=3)
            self._filas_widgets.append(fila)

    def _crear_fila_persona(
        self, persona: PersonaInfo, avatar_pil: Optional[Image.Image]
    ) -> ctk.CTkFrame:
        fila = ctk.CTkFrame(
            self.scroll_personas,
            fg_color=PALETA["subtarjeta"],
            border_width=1,
            border_color=PALETA["borde"],
            corner_radius=13,
        )
        fila.grid_columnconfigure(1, weight=1)

        img_av = avatar_pil or _crear_avatar_redondeado(None, 38)
        avatar_ctk = ctk.CTkImage(light_image=img_av, dark_image=img_av, size=(38, 38))
        self._avatar_ctk_refs.append(avatar_ctk)

        ctk.CTkLabel(fila, text="", image=avatar_ctk).grid(
            row=0, column=0, rowspan=2, padx=(8, 8), pady=7
        )

        ctk.CTkLabel(
            fila,
            text=persona.nombre,
            font=(FUENTE_UI, 12 if self.compacto else 13, "bold"),
            text_color=PALETA["texto"] if persona.activo else PALETA["texto_sec"],
            anchor="w",
        ).grid(row=0, column=1, sticky="sw", pady=(7, 0))

        estado_txt = (
            f"{persona.total_fotos} fotos · Activo"
            if persona.activo
            else f"{persona.total_fotos} fotos · Desactivado"
        )
        ctk.CTkLabel(
            fila,
            text=estado_txt,
            font=(FUENTE_UI, 10 if self.compacto else 11),
            text_color=PALETA["verde"] if persona.activo else PALETA["texto_sec"],
            anchor="w",
        ).grid(row=1, column=1, sticky="nw", pady=(0, 7))

        sw = ctk.CTkSwitch(
            fila,
            text="",
            width=40,
            height=20,
            progress_color=PALETA["verde"],
        )
        if persona.activo:
            sw.select()
        else:
            sw.deselect()
        sw.configure(
            command=lambda n=persona.nombre, s=sw: self._al_alternar_persona(n, bool(s.get())),
            state="disabled" if (self._ocupado_async or self._capturando) else "normal",
        )
        sw.grid(row=0, column=2, rowspan=2, padx=(4, 4))
        self._switches_personas.append(sw)

        btn_del = ctk.CTkButton(
            fila,
            text="Eliminar",
            width=60,
            height=26,
            corner_radius=8,
            fg_color=PALETA["rojo_fondo"],
            hover_color=PALETA["rojo_hover"],
            text_color=PALETA["rojo"],
            font=(FUENTE_UI, 11, "bold"),
            state="disabled" if (self._ocupado_async or self._capturando) else "normal",
            command=lambda n=persona.nombre: self._confirmar_eliminar(n),
        )
        btn_del.grid(row=0, column=3, rowspan=2, padx=(0, 8))
        self._botones_eliminar.append(btn_del)

        return fila

    def _al_alternar_persona(self, nombre: str, nuevo_estado: bool) -> None:
        if self._ocupado_async or self._capturando:
            return
        self._ocupado_async = True
        self._aplicar_estado_controles()
        self._actualizar_pill_estado()

        accion = "Activando" if nuevo_estado else "Desactivando"
        self.lbl_estado_modelo.configure(
            text=f"{accion} a {nombre}...", text_color=PALETA["ambar"]
        )

        def tarea() -> None:
            self.motor.gestor.establecer_activo(nombre, nuevo_estado)
            resumen = self.motor.entrenar(
                callback_estado=lambda m: self._notificar_estado_async(m),
                solo_modelo=self.motor.tipo_modelo,
            )
            personas, avatares = self._preparar_datos_lista()
            if not self._cerrando:
                self.after(
                    0,
                    lambda r=resumen, p=personas, av=avatares: self._al_terminar_operacion(r, p, av),
                )

        threading.Thread(target=tarea, daemon=True).start()

    def _confirmar_eliminar(self, nombre: str) -> None:
        if self._ocupado_async or self._capturando:
            return
        confirmado = messagebox.askyesno(
            "Eliminar persona",
            f'¿Seguro que deseas eliminar permanentemente a "{nombre}" y todas sus fotos del dataset?\n\n'
            "Si solo quieres que deje de reconocerse temporalmente, usa el interruptor en lugar de eliminar.",
        )
        if not confirmado:
            return

        self._ocupado_async = True
        self._aplicar_estado_controles()
        self._actualizar_pill_estado()
        self.lbl_estado_modelo.configure(
            text=f"Eliminando carpeta de {nombre}...", text_color=PALETA["ambar"]
        )

        def tarea() -> None:
            self.motor.gestor.eliminar_persona(nombre)
            resumen = self.motor.entrenar(
                callback_estado=lambda m: self._notificar_estado_async(m),
                solo_modelo=self.motor.tipo_modelo,
            )
            personas, avatares = self._preparar_datos_lista()
            if not self._cerrando:
                self.after(
                    0,
                    lambda r=resumen, p=personas, av=avatares: self._al_terminar_operacion(r, p, av),
                )

        threading.Thread(target=tarea, daemon=True).start()

    # ------------------------------------------------------------------
    # Selector de modelo, umbral, métricas CNN y entrenamiento
    # ------------------------------------------------------------------
    def _sincronizar_controles_modelo(self) -> None:
        tipo = self.motor.tipo_modelo
        self.seg_modelo.set(MODELO_A_ETIQUETA[tipo])
        cfg = CONFIG_MODELOS[tipo]
        es_prob = bool(cfg["es_probabilidad"])
        u_min = float(cfg["umbral_min"])
        u_max = float(cfg["umbral_max"])
        u_act = self.motor.obtener_umbral(tipo)

        self.slider_umbral.configure(from_=u_min, to=u_max)
        self.slider_umbral.set(u_act)
        self.lbl_umbral_val.configure(
            text=f"{int(round(u_act * 100))}%" if es_prob else f"{int(round(u_act))}"
        )

        if es_prob:
            self.lbl_leyenda_izq.configure(text="Más flexible")
            self.lbl_leyenda_der.configure(text="Más estricto")
        else:
            self.lbl_leyenda_izq.configure(text="Más estricto")
            self.lbl_leyenda_der.configure(text="Más flexible")

        self._actualizar_tarjeta_metricas()

    def _actualizar_tarjeta_metricas(self) -> None:
        met = self.motor.metricas_cnn
        if met:
            val_acc = float(met.get("val_accuracy", 0.0)) * 100.0
            test_acc = float(met.get("test_accuracy", 0.0)) * 100.0
            epocas = met.get("epocas", "-")
            tiempo = met.get("tiempo_seg", "-")
            activas = met.get("personas_activas", "-")
            total = met.get("total_imagenes", "-")
            texto = (
                f"Precisión Test: {test_acc:.1f}%   |   Validación: {val_acc:.1f}%\n"
                f"Épocas: {epocas}   |   Tiempo: {tiempo}s\n"
                f"Personas entrenadas: {activas}   |   Muestras: {total}"
            )
        else:
            texto = "La CNN propia aún no se ha entrenado con el dataset actual."
        self.lbl_metricas_cnn.configure(text=texto)

    def _al_cambiar_modelo(self, etiqueta: str) -> None:
        if self._ocupado_async:
            self.seg_modelo.set(MODELO_A_ETIQUETA[self.motor.tipo_modelo])
            return

        nuevo_modelo = ETIQUETA_A_MODELO[etiqueta]
        ok, msg, requiere_entreno = self.motor.cambiar_modelo(nuevo_modelo)
        if not ok:
            self.seg_modelo.set(MODELO_A_ETIQUETA[self.motor.tipo_modelo])
            self.lbl_estado_modelo.configure(text=msg, text_color=PALETA["ambar"])
            return

        self._sincronizar_controles_modelo()
        self._actualizar_pill_estado()

        if requiere_entreno:
            self._lanzar_entrenamiento(msg, solo_modelo=nuevo_modelo)
        else:
            self.lbl_estado_modelo.configure(text=msg, text_color=PALETA["texto_sec"])

    def _al_mover_umbral(self, valor: float) -> None:
        self.motor.establecer_umbral(valor)
        es_prob = bool(CONFIG_MODELOS[self.motor.tipo_modelo]["es_probabilidad"])
        self.lbl_umbral_val.configure(
            text=f"{int(round(valor * 100))}%" if es_prob else f"{int(round(valor))}"
        )

    def _notificar_estado_async(self, msg: str) -> None:
        if not self._cerrando:
            self.after(0, lambda m=msg: self.lbl_estado_modelo.configure(text=m))

    def _lanzar_entrenamiento(self, motivo: str, solo_modelo: Optional[str] = None) -> None:
        if self._ocupado_async:
            return
        self._ocupado_async = True
        self._aplicar_estado_controles()
        self._actualizar_pill_estado()
        self.lbl_estado_modelo.configure(text=motivo, text_color=PALETA["ambar"])

        def tarea() -> None:
            resumen = self.motor.entrenar(
                callback_estado=lambda m: self._notificar_estado_async(m),
                solo_modelo=solo_modelo or self.motor.tipo_modelo,
            )
            personas, avatares = self._preparar_datos_lista()
            if not self._cerrando:
                self.after(
                    0,
                    lambda r=resumen, p=personas, av=avatares: self._al_terminar_operacion(r, p, av),
                )

        threading.Thread(target=tarea, daemon=True).start()

    def _al_terminar_operacion(
        self,
        resumen: ResumenEntrenamiento,
        personas: List[PersonaInfo],
        avatares: Dict[str, Image.Image],
    ) -> None:
        self._ocupado_async = False
        self._serial_lista += 1
        self._aplicar_lista_personas(personas, avatares)
        self._sincronizar_controles_modelo()
        self._aplicar_estado_controles()
        self._actualizar_pill_estado()
        color = PALETA["verde"] if resumen.exito else PALETA["rojo"]
        self.lbl_estado_modelo.configure(text=resumen.mensaje, text_color=color)

    def _aplicar_estado_controles(self) -> None:
        ocupado = self._ocupado_async or self._capturando
        estado = "disabled" if ocupado else "normal"
        self.btn_capturar.configure(state=estado)
        self.btn_reentrenar.configure(state=estado)
        self.entry_nombre.configure(state=estado)
        self.seg_muestras.configure(state=estado)
        self.seg_modelo.configure(state="disabled" if self._ocupado_async else "normal")
        self.opt_camara.configure(state="disabled" if self._capturando else "normal")
        self.btn_cambiar_camara.configure(state="disabled" if self._capturando else "normal")
        for sw in self._switches_personas:
            sw.configure(state=estado)
        for btn in self._botones_eliminar:
            btn.configure(state=estado)

    def _actualizar_pill_estado(self, texto_forzado: Optional[str] = None) -> None:
        if texto_forzado:
            self.lbl_estado_top.configure(text=texto_forzado, text_color=PALETA["ambar"])
            return
        if self._ocupado_async:
            self.lbl_estado_top.configure(text="⟳ Entrenando...", text_color=PALETA["ambar"])
        elif self._capturando:
            self.lbl_estado_top.configure(
                text=f"● Capturando · {self._captura_nombre}", text_color=PALETA["acento"]
            )
        elif not self.camara_disponible:
            self.lbl_estado_top.configure(text="○ Sin cámara", text_color=PALETA["rojo"])
        elif not self.camara_activa:
            self.lbl_estado_top.configure(text="○ Cámara pausada", text_color=PALETA["texto_sec"])
        else:
            self.lbl_estado_top.configure(
                text=f"● En vivo · {self.motor.tipo_modelo}", text_color=PALETA["verde"]
            )

    def _al_cerrar(self) -> None:
        self._cerrando = True
        self._capturando = False
        if self._after_video_id is not None:
            try:
                self.after_cancel(self._after_video_id)
            except Exception:
                pass
            self._after_video_id = None
        self._liberar_camara()
        self.destroy()


if __name__ == "__main__":
    app = AppReconocimientoFacial()
    app.mainloop()
