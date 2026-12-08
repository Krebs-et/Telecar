"""
ui_dashboard.py
Interfaz Grafica Interactiva (Vista/Controlador MVC) en Tkinter + Matplotlib
para la Optimizacion de Telemetria Vehicular OBD-II (Ford Focus 2002 - SAE J1850 PWM).
Incluye:
- Inspector de trazas en tiempo real (g, h, f, F1, podas)
- Frecuencia efectiva del bus J1850 (Hz) y margen libre
- Orden de seleccion y ratio eficiencia/costo (r_i / latencia_i) en tabla de PIDs
- Grafo con valores (g, h, f), conteo dinamico en leyenda y exportacion editorial 300 DPI
"""

import time
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from etl_evaluator import FORScanETLEvaluator, ScenarioConfig
from search_engine import OBDTelemetrySearchEngine, SearchResult, TraceEvent


class OBDTelemetryDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("OBD-II Telemetry Heuristic Optimizer — Ford Focus 2002 (SAE J1850 PWM)")
        self.geometry("1460x900")
        self.minsize(1140, 720)
        self.configure(bg="#12161f")

        # Estado del modelo
        self.etl = FORScanETLEvaluator(csv_path="PID CSV.csv", resample_ms=100)
        self.current_config: Optional[ScenarioConfig] = None
        self.current_result: Optional[SearchResult] = None

        # Estado de animacion
        self.trace_idx: int = 0
        self.is_playing: bool = False
        self.after_id: Optional[str] = None
        self.anim_elapsed_ms: float = 0.0

        # Conjuntos visuales del grafo en el paso actual
        self.vis_frontier: Set[int] = set()
        self.vis_expanded: Set[int] = set()
        self.vis_pruned: Set[int] = set()
        self.vis_goal: Optional[int] = None
        self.vis_edges: List[Tuple[int, int, str]] = []
        self.node_g: Dict[int, float] = {}
        self.node_h: Dict[int, float] = {}
        self.node_f1: Dict[int, float] = {}

        # Variables de control UI
        self.var_algo = tk.StringVar(value="A* + h_PHY")
        self.var_level = tk.StringVar(value="Nivel 2 — Medio (n=10 PIDs)")
        self.var_seed = tk.IntVar(value=42)
        self.var_speed = tk.IntVar(value=60)

        self._setup_styles()
        self._build_layout()
        self.after(100, self._initialize_pipeline)

    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        bg_dark = "#12161f"
        bg_card = "#1b2230"
        fg_text = "#e6edf3"
        accent = "#2ea043"

        style.configure("TFrame", background=bg_dark)
        style.configure("Card.TFrame", background=bg_card, relief="flat")
        style.configure("TLabel", background=bg_dark, foreground=fg_text, font=("TkDefaultFont", 9))
        style.configure("Card.TLabel", background=bg_card, foreground=fg_text, font=("TkDefaultFont", 9))
        style.configure("Title.TLabel", background=bg_dark, foreground="#58a6ff", font=("TkDefaultFont", 13, "bold"))
        style.configure("Subtitle.TLabel", background=bg_dark, foreground="#8b949e", font=("TkDefaultFont", 8))
        style.configure("CardHeader.TLabel", background=bg_card, foreground="#79c0ff", font=("TkDefaultFont", 9, "bold"))
        style.configure("MetricVal.TLabel", background=bg_card, foreground="#ffffff", font=("TkFixedFont", 11, "bold"))
        style.configure("MetricSub.TLabel", background=bg_card, foreground="#8b949e", font=("TkDefaultFont", 8))
        style.configure("TraceMsg.TLabel", background="#151b26", foreground="#a5d6ff", font=("TkFixedFont", 9))

        style.configure("Accent.TButton", background=accent, foreground="white", font=("TkDefaultFont", 9, "bold"), padding=(8, 5))
        style.map("Accent.TButton", background=[("active", "#3fb950")])

        style.configure("Ctrl.TButton", background="#263042", foreground="white", font=("TkDefaultFont", 9, "bold"), padding=(6, 4))
        style.map("Ctrl.TButton", background=[("active", "#36445c")])

        style.configure(
            "Custom.Treeview",
            background="#1b2230",
            foreground="#e6edf3",
            fieldbackground="#1b2230",
            rowheight=27,
            font=("TkDefaultFont", 9),
        )
        style.configure(
            "Custom.Treeview.Heading",
            background="#263042",
            foreground="#79c0ff",
            font=("TkDefaultFont", 9, "bold"),
        )

    def _build_layout(self):
        # Barra superior responsiva
        top_bar = ttk.Frame(self, padding=(12, 8))
        top_bar.pack(fill=tk.X)

        title_box = ttk.Frame(top_bar)
        title_box.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(
            title_box,
            text="Optimizador Heurístico de Telemetría OBD-II (SAE J1850 PWM)",
            style="Title.TLabel",
        ).pack(anchor=tk.W)
        ttk.Label(
            title_box,
            text="Ford Focus 2002 (ECU EEC-V) • Pipeline KDD/ETL + Isolation Forest + Búsqueda en Espacio de Estados",
            style="Subtitle.TLabel",
        ).pack(anchor=tk.W)

        ctrl_box = ttk.Frame(top_bar)
        ctrl_box.pack(side=tk.RIGHT)

        ttk.Label(ctrl_box, text="Algoritmo:").grid(row=0, column=0, padx=(0, 4), sticky=tk.W)
        cb_algo = ttk.Combobox(
            ctrl_box,
            textvariable=self.var_algo,
            values=["UCS", "GBFS", "A* + h_PHY"],
            state="readonly",
            width=13,
        )
        cb_algo.grid(row=1, column=0, padx=(0, 8))

        ttk.Label(ctrl_box, text="Escenario:").grid(row=0, column=1, padx=(0, 4), sticky=tk.W)
        cb_lvl = ttk.Combobox(
            ctrl_box,
            textvariable=self.var_level,
            values=[
                "Nivel 1 — Fácil (n=6 PIDs)",
                "Nivel 2 — Medio (n=10 PIDs)",
                "Nivel 3 — Difícil (n=14 PIDs)",
            ],
            state="readonly",
            width=24,
        )
        cb_lvl.grid(row=1, column=1, padx=(0, 8))

        ttk.Label(ctrl_box, text="Seed:").grid(row=0, column=2, padx=(0, 4), sticky=tk.W)
        sp_seed = ttk.Spinbox(ctrl_box, from_=42, to=999, textvariable=self.var_seed, width=5)
        sp_seed.grid(row=1, column=2, padx=(0, 8))

        ttk.Button(
            ctrl_box,
            text="▶ Ejecutar",
            style="Accent.TButton",
            command=self.run_search,
        ).grid(row=1, column=3, padx=(0, 6))

        ttk.Button(
            ctrl_box,
            text="📷 Exportar Fig. 1",
            style="Ctrl.TButton",
            command=self.export_figure,
        ).grid(row=1, column=4)

        # Contenedor principal proporcional (62% izquierda, 38% derecha)
        main_pane = ttk.Frame(self, padding=(12, 4, 12, 10))
        main_pane.pack(fill=tk.BOTH, expand=True)
        main_pane.columnconfigure(0, weight=16)
        main_pane.columnconfigure(1, weight=10)
        main_pane.rowconfigure(0, weight=1)

        left_col = ttk.Frame(main_pane)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        right_col = ttk.Frame(main_pane)
        right_col.grid(row=0, column=1, sticky="nsew")

        # --- COLUMNA IZQUIERDA: Grafo Matplotlib + Inspector de Traza ---
        graph_card = ttk.Frame(left_col, style="Card.TFrame", padding=6)
        graph_card.pack(fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(7.6, 5.2), dpi=100, facecolor="#1b2230")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#151b26")
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_card)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Panel Inspector del Paso Actual (Trace Inspector)
        trace_card = ttk.Frame(left_col, style="Card.TFrame", padding=(8, 6))
        trace_card.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(trace_card, text="INSPECTOR DE TRAZA (EVENTO ACTUAL):", style="CardHeader.TLabel").pack(anchor=tk.W)
        self.lbl_trace_detail = ttk.Label(
            trace_card,
            text="Esperando ejecución...",
            style="TraceMsg.TLabel",
            padding=(6, 4),
        )
        self.lbl_trace_detail.pack(fill=tk.X, pady=(3, 0))

        # Barra de animacion
        anim_bar = ttk.Frame(left_col, style="Card.TFrame", padding=(8, 6))
        anim_bar.pack(fill=tk.X, pady=(8, 0))

        ttk.Button(anim_bar, text="⏮ Reiniciar", style="Ctrl.TButton", command=self.reset_animation).pack(side=tk.LEFT, padx=2)
        self.btn_play = ttk.Button(anim_bar, text="▶ Animar", style="Ctrl.TButton", command=self.toggle_play)
        self.btn_play.pack(side=tk.LEFT, padx=2)
        ttk.Button(anim_bar, text="⏭ Paso +1", style="Ctrl.TButton", command=self.step_forward).pack(side=tk.LEFT, padx=2)
        ttk.Button(anim_bar, text="⏩ Final", style="Ctrl.TButton", command=self.jump_to_end).pack(side=tk.LEFT, padx=2)

        ttk.Label(anim_bar, text="Vel (ms):", style="Card.TLabel").pack(side=tk.LEFT, padx=(10, 4))
        scale_speed = ttk.Scale(anim_bar, from_=10, to=300, variable=self.var_speed, orient=tk.HORIZONTAL, length=100)
        scale_speed.pack(side=tk.LEFT)

        self.lbl_step_info = ttk.Label(anim_bar, text="Paso: 0 / 0", style="Card.TLabel")
        self.lbl_step_info.pack(side=tk.RIGHT, padx=4)

        # --- COLUMNA DERECHA: Metricas Desacopladas + Restriccion Fisica ---
        metrics_card = ttk.Frame(right_col, style="Card.TFrame", padding=10)
        metrics_card.pack(fill=tk.X)

        ttk.Label(metrics_card, text="MÉTRICAS DE RENDIMIENTO Y BUS J1850", style="CardHeader.TLabel").pack(anchor=tk.W, pady=(0, 6))

        grid_m = ttk.Frame(metrics_card, style="Card.TFrame")
        grid_m.pack(fill=tk.X)

        self.lbl_cpu_time = self._add_metric_box(grid_m, 0, 0, "Tiempo CPU (Puro)", "0.00 ms", "Medición perf_counter()")
        self.lbl_anim_time = self._add_metric_box(grid_m, 0, 1, "Tiempo Animación UI", "0.00 ms", "Renderizado desacoplado")
        self.lbl_latency = self._add_metric_box(grid_m, 1, 0, "Latencia Bus g(S*)", "0.0 ms", "Límite L_max: -- ms")
        self.lbl_freq = self._add_metric_box(grid_m, 1, 1, "Frecuencia Efectiva", "0.0 Hz", "Margen libre: -- ms")
        self.lbl_f1 = self._add_metric_box(grid_m, 2, 0, "F1-Score (IsoForest)", "0.000", "Meta tau: --")
        self.lbl_expanded = self._add_metric_box(grid_m, 2, 1, "Nodos Expandidos", "0", "Podados: 0 | b*: 0.00")

        lat_frame = ttk.Frame(metrics_card, style="Card.TFrame")
        lat_frame.pack(fill=tk.X, pady=(8, 2))
        self.lbl_bus_bar = ttk.Label(lat_frame, text="Ocupación Bus J1850: 0 / 0 ms (0%)", style="MetricSub.TLabel")
        self.lbl_bus_bar.pack(anchor=tk.W)
        self.prog_bus = ttk.Progressbar(lat_frame, orient=tk.HORIZONTAL, mode="determinate", maximum=100)
        self.prog_bus.pack(fill=tk.X, pady=(3, 0))

        # Tablero de PIDs candidatos con orden de seleccion y eficiencia r_i / latencia_i
        pids_card = ttk.Frame(right_col, style="Card.TFrame", padding=10)
        pids_card.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        ttk.Label(pids_card, text="SENSORES OBD-II (ORDEN Y EFICIENCIA HEURÍSTICA)", style="CardHeader.TLabel").pack(anchor=tk.W, pady=(0, 6))

        tree_wrap = ttk.Frame(pids_card, style="Card.TFrame")
        tree_wrap.pack(fill=tk.BOTH, expand=True)

        cols = ("estado", "orden", "pid", "lat", "mi", "ratio")
        self.tree_pids = ttk.Treeview(tree_wrap, columns=cols, show="headings", style="Custom.Treeview", height=13)
        self.tree_pids.heading("estado", text="Estado")
        self.tree_pids.heading("orden", text="Paso")
        self.tree_pids.heading("pid", text="Sensor (PID)")
        self.tree_pids.heading("lat", text="Lat.")
        self.tree_pids.heading("mi", text="Info r_i")
        self.tree_pids.heading("ratio", text="r_i/Lat")

        self.tree_pids.column("estado", width=56, minwidth=50, anchor=tk.CENTER, stretch=True)
        self.tree_pids.column("orden", width=44, minwidth=40, anchor=tk.CENTER, stretch=True)
        self.tree_pids.column("pid", width=110, minwidth=90, anchor=tk.W, stretch=True)
        self.tree_pids.column("lat", width=54, minwidth=48, anchor=tk.CENTER, stretch=True)
        self.tree_pids.column("mi", width=56, minwidth=50, anchor=tk.CENTER, stretch=True)
        self.tree_pids.column("ratio", width=62, minwidth=54, anchor=tk.CENTER, stretch=True)

        sb = ttk.Scrollbar(tree_wrap, orient=tk.VERTICAL, command=self.tree_pids.yview)
        self.tree_pids.configure(yscrollcommand=sb.set)

        self.tree_pids.tag_configure("active", background="#1c4428", foreground="#7ee787")
        self.tree_pids.tag_configure("inactive", background="#1b2230", foreground="#8b949e")

        self.tree_pids.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        # Barra de estado inferior
        self.lbl_status = ttk.Label(self, text="Inicializando pipeline KDD/ETL sobre 'PID CSV.csv'...", style="Subtitle.TLabel", padding=(12, 3))
        self.lbl_status.pack(fill=tk.X)

    def _add_metric_box(self, parent, row: int, col: int, title: str, val: str, sub: str):
        box = ttk.Frame(parent, style="Card.TFrame", padding=(5, 4))
        box.grid(row=row, column=col, sticky="nsew", padx=3, pady=3)
        parent.columnconfigure(col, weight=1)
        ttk.Label(box, text=title, style="MetricSub.TLabel").pack(anchor=tk.W)
        lbl_v = ttk.Label(box, text=val, style="MetricVal.TLabel")
        lbl_v.pack(anchor=tk.W)
        lbl_s = ttk.Label(box, text=sub, style="MetricSub.TLabel")
        lbl_s.pack(anchor=tk.W)
        return (lbl_v, lbl_s)

    def _initialize_pipeline(self):
        try:
            self.etl.extract()
            self.etl.transform()
            self.lbl_status.config(text="Pipeline ETL listo (10 Hz). Ejecutando búsqueda inicial...")
            self.run_search()
        except Exception as exc:
            messagebox.showerror("Error ETL", f"No se pudo cargar 'PID CSV.csv':\n{exc}")

    def _parse_level(self) -> int:
        txt = self.var_level.get()
        if "Nivel 1" in txt:
            return 1
        if "Nivel 2" in txt:
            return 2
        return 3

    def run_search(self):
        self._stop_play()
        lvl = self._parse_level()
        seed = int(self.var_seed.get())
        algo_label = self.var_algo.get()
        algo = "A*" if "A*" in algo_label else algo_label

        self.lbl_status.config(text=f"Construyendo escenario Nivel {lvl} (seed={seed}) y ejecutando {algo_label}...")
        self.update_idletasks()

        self.current_config = self.etl.build_scenario(level=lvl, seed=seed)
        engine = OBDTelemetrySearchEngine(
            config=self.current_config,
            f1_evaluator=self.etl.evaluate_state_f1,
            seed=seed,
        )

        res_pure = engine.search(algorithm=algo, record_trace=False)
        res_traced = engine.search(algorithm=algo, record_trace=True)
        res_traced.search_time_ms = res_pure.search_time_ms
        self.current_result = res_traced

        self.lbl_cpu_time[0].config(text=f"{res_traced.search_time_ms:.2f} ms")
        self.lbl_anim_time[0].config(text="0.00 ms")

        if res_traced.success and res_traced.latency_cost_ms > 0:
            freq_hz = 1000.0 / res_traced.latency_cost_ms
            margin_ms = self.current_config.l_max - res_traced.latency_cost_ms
            self.lbl_latency[0].config(text=f"{res_traced.latency_cost_ms:.1f} ms")
            self.lbl_freq[0].config(text=f"{freq_hz:.2f} Hz")
            self.lbl_freq[1].config(text=f"Margen libre: {margin_ms:.1f} ms")
            self.lbl_f1[0].config(text=f"{res_traced.f1_score:.3f}")
        else:
            self.lbl_latency[0].config(text="SIN SOLUCIÓN")
            self.lbl_freq[0].config(text="0.00 Hz")
            self.lbl_freq[1].config(text="Margen libre: -- ms")
            self.lbl_f1[0].config(text="0.000")

        self.lbl_latency[1].config(text=f"Límite L_max: {self.current_config.l_max:.0f} ms")
        self.lbl_f1[1].config(text=f"Meta tau: {self.current_config.tau_meta:.2f}")
        self.lbl_expanded[0].config(text=f"{res_traced.expanded_nodes}")
        depth = max(0, len(res_traced.solution_path) - 1)
        self.lbl_expanded[1].config(
            text=f"Podados: {res_traced.pruned_nodes} | b*: {res_traced.effective_branching_b_star:.2f} (d={depth})"
        )

        self.jump_to_end()
        self.lbl_status.config(
            text=f"Búsqueda {algo_label} completada en Nivel {lvl} | PIDs seleccionados: {', '.join(res_traced.active_pids)}"
        )

    def reset_animation(self):
        self._stop_play()
        self.trace_idx = 0
        self.anim_elapsed_ms = 0.0
        self.vis_frontier.clear()
        self.vis_expanded.clear()
        self.vis_pruned.clear()
        self.vis_goal = None
        self.vis_edges.clear()
        self.node_g.clear()
        self.node_h.clear()
        self.node_f1.clear()
        self.lbl_anim_time[0].config(text="0.00 ms")
        self.lbl_trace_detail.config(text="Estado inicial S0: 0 sensores activos | g=0 ms", foreground="#a5d6ff")
        self._update_pid_table(0)
        self._draw_state_graph()
        total = len(self.current_result.trace) if self.current_result else 0
        self.lbl_step_info.config(text=f"Paso: 0 / {total}")

    def _get_or_eval_f1(self, mask: int) -> float:
        if mask not in self.node_f1:
            goal_mask = (
                self.current_result.solution_path[-1]
                if (self.current_result and self.current_result.solution_path)
                else self.vis_goal
            )
            if mask == 0:
                self.node_f1[mask] = 0.0
            elif goal_mask is not None and mask == goal_mask:
                self.node_f1[mask] = self.current_result.f1_score
            elif self.current_config is not None:
                self.node_f1[mask] = self.etl.evaluate_state_f1(self.current_config, mask)
            else:
                self.node_f1[mask] = 0.0
        return self.node_f1[mask]
    
    def _format_trace_message(self, ev: TraceEvent) -> Tuple[str, str]:
        label = self._mask_short_label(ev.state_mask)
        f_val = ev.g_cost + ev.h_cost
        tau = self.current_config.tau_meta if self.current_config else 0.0
        l_max = self.current_config.l_max if self.current_config else 0.0

        if ev.event_type == "push_frontier":
            return (
                f"[FRONTERA] +{label} | g={ev.g_cost:.0f} ms, h={ev.h_cost:.1f} ms, f={f_val:.1f} ms",
                "#f1c40f",
            )
        elif ev.event_type == "expand":
            f1_val = self._get_or_eval_f1(ev.state_mask)
            return (
                f"[EXPANDIDO] {label} | g={ev.g_cost:.0f} ms, h={ev.h_cost:.1f} ms, f={f_val:.1f} ms | F1={f1_val:.3f} (meta >= {tau:.2f})",
                "#79c0ff",
            )
        elif ev.event_type == "prune":
            return (
                f"[PODADO] {label} descartado | Latencia g={ev.g_cost:.0f} ms > L_max ({l_max:.0f} ms)",
                "#ff7b72",
            )
        elif ev.event_type == "goal":
            f1_val = self._get_or_eval_f1(ev.state_mask)
            return (
                f"[META ÓPTIMA S*] {label} | Latencia g={ev.g_cost:.0f}/{l_max:.0f} ms | F1={f1_val:.3f} >= {tau:.2f}",
                "#7ee787",
            )
        return (f"[{ev.event_type}] {label}", "#a5d6ff")

    def _apply_trace_event(self, ev: TraceEvent, update_ui_widgets: bool = True):
        self.node_g[ev.state_mask] = ev.g_cost
        self.node_h[ev.state_mask] = ev.h_cost

        if ev.event_type == "push_frontier":
            if ev.state_mask not in self.vis_expanded:
                self.vis_frontier.add(ev.state_mask)
            if ev.parent_mask is not None:
                self.vis_edges.append((ev.parent_mask, ev.state_mask, "frontier"))
        elif ev.event_type == "expand":
            self.vis_frontier.discard(ev.state_mask)
            self.vis_expanded.add(ev.state_mask)
            if update_ui_widgets:
                self._update_pid_table(ev.state_mask)
        elif ev.event_type == "prune":
            self.vis_pruned.add(ev.state_mask)
            if ev.parent_mask is not None:
                self.vis_edges.append((ev.parent_mask, ev.state_mask, "prune"))
        elif ev.event_type == "goal":
            self.vis_goal = ev.state_mask
            if update_ui_widgets:
                self._update_pid_table(ev.state_mask)

        if update_ui_widgets:
            msg, color = self._format_trace_message(ev)
            self.lbl_trace_detail.config(text=msg, foreground=color)

    def step_forward(self):
        if not self.current_result or self.trace_idx >= len(self.current_result.trace):
            self._stop_play()
            return

        t0 = time.perf_counter()
        ev = self.current_result.trace[self.trace_idx]
        self._apply_trace_event(ev, update_ui_widgets=True)
        self.trace_idx += 1
        self._draw_state_graph()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.anim_elapsed_ms += dt_ms

        self.lbl_anim_time[0].config(text=f"{self.anim_elapsed_ms:.1f} ms")
        self.lbl_step_info.config(text=f"Paso: {self.trace_idx} / {len(self.current_result.trace)}")

    def jump_to_end(self):
        self._stop_play()
        if not self.current_result:
            return
        self.reset_animation()
        t0 = time.perf_counter()
        total = len(self.current_result.trace)
        for idx, ev in enumerate(self.current_result.trace):
            is_last = (idx == total - 1)
            self._apply_trace_event(ev, update_ui_widgets=is_last)
        self.trace_idx = total
        self._draw_state_graph()
        self.anim_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.lbl_anim_time[0].config(text=f"{self.anim_elapsed_ms:.1f} ms")
        self.lbl_step_info.config(text=f"Paso: {self.trace_idx} / {self.trace_idx}")

    def toggle_play(self):
        if self.is_playing:
            self._stop_play()
        else:
            if not self.current_result:
                return
            if self.trace_idx >= len(self.current_result.trace):
                self.reset_animation()
            self.is_playing = True
            self.btn_play.config(text="⏸ Pausar")
            self._play_loop()

    def _stop_play(self):
        self.is_playing = False
        self.btn_play.config(text="▶ Animar")
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None

    def _play_loop(self):
        if not self.is_playing:
            return
        if self.current_result and self.trace_idx < len(self.current_result.trace):
            self.step_forward()
            delay = max(10, int(self.var_speed.get()))
            self.after_id = self.after(delay, self._play_loop)
        else:
            self._stop_play()

    def _compute_selection_order(self) -> Dict[int, int]:
        """Determina en que paso de la ruta solucion optima se activo cada indice de PID."""
        order_map: Dict[int, int] = {}
        if not self.current_result or len(self.current_result.solution_path) < 2:
            return order_map
        path = self.current_result.solution_path
        for step_num in range(1, len(path)):
            diff = path[step_num] ^ path[step_num - 1]
            if diff > 0:
                bit_idx = diff.bit_length() - 1
                order_map[bit_idx] = step_num
        return order_map

    def _update_pid_table(self, active_mask: int):
        for item in self.tree_pids.get_children():
            self.tree_pids.delete(item)
        if not self.current_config:
            return

        order_map = self._compute_selection_order()
        total_lat = 0.0
        for i, pid in enumerate(self.current_config.pids):
            is_on = (active_mask & (1 << i)) != 0
            lat = self.current_config.latencies_ms[i]
            mi = self.current_config.mutual_info_r[i]
            ratio = (mi / lat) * 1000.0 if lat > 0 else 0.0  # Info por segundo de bus
            if is_on:
                total_lat += lat
            estado = "● ON" if is_on else "○ OFF"
            paso_str = f"#{order_map[i]}" if (is_on and i in order_map) else ("—" if not is_on else "✓")
            tag = "active" if is_on else "inactive"
            self.tree_pids.insert(
                "",
                tk.END,
                values=(estado, paso_str, pid, f"{lat:.0f} ms", f"{mi:.3f}", f"{ratio:.2f}"),
                tags=(tag,),
            )

        l_max = self.current_config.l_max
        pct = min(100.0, (total_lat / l_max) * 100.0) if l_max > 0 else 0.0
        self.prog_bus["value"] = pct
        self.lbl_bus_bar.config(text=f"Ocupación Bus J1850: {total_lat:.0f} / {l_max:.0f} ms ({pct:.1f}%)")

    def _mask_short_label(self, mask: int) -> str:
        if not self.current_config or mask == 0:
            return "S0"
        names = [self.current_config.pids[i].split("(")[0] for i in range(len(self.current_config.pids)) if (mask & (1 << i)) != 0]
        return "+".join(names)

    def _draw_state_graph(self, light_mode: bool = False):
        self.ax.clear()

        if light_mode:
            fig_bg = "#ffffff"
            ax_bg = "#f8fafc"
            edge_default = "#cbd5e1"
            edge_prune = "#dc2626"
            edge_sol = "#15803d"
            c_frontier = "#eab308"
            c_expanded = "#2563eb"
            c_pruned = "#dc2626"
            c_sol = "#16a34a"
            node_edge_sol = "#0f172a"
            node_edge_std = "#334155"
            txt_s0 = "#0f172a"
            txt_mid = "#1e3a8a"
            txt_goal = "#14532d"
            txt_title = "#0f172a"
            txt_axis = "#334155"
            spine_c = "#94a3b8"
            leg_bg = "#ffffff"
            leg_edge = "#94a3b8"
            leg_txt = "#0f172a"
            fs_title = 13.0
            fs_axis = 11.5
            fs_ticks = 10.5
            fs_s0 = 11.0
            fs_mid = 10.5
            fs_goal = 11.5
            fs_leg = 10.5
            scale_sz = 1.35
        else:
            fig_bg = "#1b2230"
            ax_bg = "#151b26"
            edge_default = "#484f58"
            edge_prune = "#f85149"
            edge_sol = "#3fb950"
            c_frontier = "#f1c40f"
            c_expanded = "#388bfd"
            c_pruned = "#f85149"
            c_sol = "#2ea043"
            node_edge_sol = "#ffffff"
            node_edge_std = "#0d1117"
            txt_s0 = "#c9d1d9"
            txt_mid = "#a5d6ff"
            txt_goal = "#7ee787"
            txt_title = "#e6edf3"
            txt_axis = "#8b949e"
            spine_c = "#30363d"
            leg_bg = "#1b2230"
            leg_edge = "#30363d"
            leg_txt = "#e6edf3"
            fs_title = 10
            fs_axis = 9
            fs_ticks = 8
            fs_s0 = 8
            fs_mid = 7.5
            fs_goal = 8.5
            fs_leg = 8.0
            scale_sz = 1.0

        self.fig.set_facecolor(fig_bg)
        self.ax.set_facecolor(ax_bg)

        if not self.current_config or not self.current_result:
            self.canvas.draw_idle()
            return

        all_nodes = set(self.vis_frontier) | set(self.vis_expanded) | set(self.vis_pruned)
        if not all_nodes:
            all_nodes.add(0)

        layers: Dict[int, List[int]] = {}
        for mask in sorted(all_nodes):
            depth = bin(mask).count("1")
            layers.setdefault(depth, []).append(mask)

        pos: Dict[int, Tuple[float, float]] = {}
        max_depth = max(layers.keys()) if layers else 1
        for d, masks in layers.items():
            count = len(masks)
            xs = np.linspace(-max(1.0, count * 0.45), max(1.0, count * 0.45), count) if count > 1 else [0.0]
            y = -float(d)
            for m, x in zip(masks, xs):
                pos[m] = (float(x), y)

        sol_set = set(self.current_result.solution_path) if self.vis_goal is not None else set()
        sol_edges = set()
        if self.vis_goal is not None and len(self.current_result.solution_path) > 1:
            p_list = self.current_result.solution_path
            for idx in range(len(p_list) - 1):
                sol_edges.add((p_list[idx], p_list[idx + 1]))

        for u, v, kind in self.vis_edges:
            if u in pos and v in pos:
                x1, y1 = pos[u]
                x2, y2 = pos[v]
                if (u, v) in sol_edges:
                    self.ax.plot([x1, x2], [y1, y2], color=edge_sol, linewidth=3.0 if light_mode else 2.6, zorder=4)
                elif kind == "prune":
                    self.ax.plot([x1, x2], [y1, y2], color=edge_prune, linestyle=":", linewidth=1.0, alpha=0.55, zorder=1)
                else:
                    self.ax.plot([x1, x2], [y1, y2], color=edge_default, linewidth=1.0, alpha=0.7 if light_mode else 0.55, zorder=2)

        # Conteo dinamico de cada categoria para la leyenda
        n_front = sum(1 for m in pos if m not in sol_set and m not in self.vis_pruned and m not in self.vis_expanded)
        n_exp = sum(1 for m in pos if m not in sol_set and m not in self.vis_pruned and m in self.vis_expanded)
        n_prune = sum(1 for m in pos if m not in sol_set and m in self.vis_pruned)
        n_sol = len(sol_set)

        groups = {
            "frontier": ([], [], c_frontier, f"Frontera Abierta ({n_front})"),
            "expanded": ([], [], c_expanded, f"Expandidos Closed ({n_exp})"),
            "pruned": ([], [], c_pruned, f"Podados g > L_max ({n_prune})"),
            "solution": ([], [], c_sol, f"Ruta Óptima ({n_sol})"),
        }

        for m, (x, y) in pos.items():
            if m in sol_set:
                g_key = "solution"
            elif m in self.vis_pruned:
                g_key = "pruned"
            elif m in self.vis_expanded:
                g_key = "expanded"
            else:
                g_key = "frontier"
            groups[g_key][0].append(x)
            groups[g_key][1].append(y)

        for g_key, (xs, ys, color, label) in groups.items():
            if xs:
                base_size = 155 if g_key == "solution" else (85 if g_key == "expanded" else 55)
                size = base_size * scale_sz
                edge_c = node_edge_sol if g_key == "solution" else node_edge_std
                self.ax.scatter(
                    xs, ys, s=size, c=color, edgecolors=edge_c, linewidths=1.3 if light_mode else 1.1,
                    label=label, zorder=5 if g_key == "solution" else 3
                )

        bbox_props = dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.90) if light_mode else None

        if 0 in pos:
            h0 = self.node_h.get(0, 0.0)
            lbl_s0 = f"S0 (g=0, h={h0:.0f} ms)" if h0 > 0 else "S0 (0 ms)"
            self.ax.annotate(
                lbl_s0, pos[0], textcoords="offset points", xytext=(0, 12),
                ha="center", color=txt_s0, fontsize=fs_s0, fontweight="bold", bbox=bbox_props
            )
        if self.vis_goal is not None:
            for m in self.current_result.solution_path:
                if m in pos and m != 0 and m != self.vis_goal:
                    g_val = self.node_g.get(m, 0.0)
                    h_val = self.node_h.get(m, 0.0)
                    f_val = g_val + h_val
                    f1_val = self._get_or_eval_f1(m)
                    node_txt = (
                        f"{self._mask_short_label(m)} | g={g_val:.0f}, h={h_val:.0f}, f={f_val:.0f} ms | F1={f1_val:.2f}"
                        if h_val > 0
                        else f"{self._mask_short_label(m)} ({g_val:.0f} ms | F1={f1_val:.2f})"
                    )
                    self.ax.annotate(
                        node_txt,
                        pos[m],
                        textcoords="offset points",
                        xytext=(14, 11),
                        ha="left",
                        color=txt_mid,
                        fontsize=fs_mid,
                        fontweight="bold",
                        bbox=bbox_props,
                    )
            if self.vis_goal in pos:
                g_opt = self.node_g.get(self.vis_goal, 0.0)
                f1_opt = self.current_result.f1_score
                x_goal, _ = pos[self.vis_goal]
                is_left_edge = x_goal < -1.0
                self.ax.annotate(
                    f"S* META: {self._mask_short_label(self.vis_goal)} (g={g_opt:.0f} ms, F1={f1_opt:.3f})",
                    pos[self.vis_goal],
                    textcoords="offset points",
                    xytext=(-6 if is_left_edge else 0, -22),
                    ha="left" if is_left_edge else "center",
                    color=txt_goal,
                    fontsize=fs_goal,
                    fontweight="bold",
                    bbox=bbox_props,
                )

        algo_name = self.var_algo.get()
        self.ax.set_title(
            f"Exploración del Espacio de Estados — {algo_name} | {self.current_config.name} (L_max = {self.current_config.l_max:.0f} ms, τ = {self.current_config.tau_meta:.2f})",
            color=txt_title,
            fontsize=fs_title,
            fontweight="bold" if light_mode else "normal",
            pad=12,
        )
        self.ax.set_ylabel("Sensores Activos (Profundidad)", color=txt_axis, fontsize=fs_axis, fontweight="bold" if light_mode else "normal")
        self.ax.set_yticks(range(0, -max_depth - 1, -1))
        self.ax.set_yticklabels([f"{abs(k)} PIDs" for k in range(0, -max_depth - 1, -1)], color=txt_axis, fontsize=fs_ticks)
        self.ax.set_xticks([])
        self.ax.margins(x=0.14, y=0.18)
        for spine in self.ax.spines.values():
            spine.set_color(spine_c)

        leg = self.ax.legend(loc="upper right", facecolor=leg_bg, edgecolor=leg_edge, labelcolor=leg_txt, fontsize=fs_leg, framealpha=0.95)
        leg.set_zorder(10)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def export_figure(self):
        """Exporta captura limpia en colores claros y fuentes grandes para la Figura 1 del articulo IEEE."""
        try:
            orig_size = self.fig.get_size_inches().copy()
            self.fig.set_size_inches(8.8, 5.4)
            self._draw_state_graph(light_mode=True)
            self.fig.savefig("figura1_grafo_estados.png", dpi=300, facecolor="#ffffff", bbox_inches="tight")

            self.fig.set_size_inches(orig_size[0], orig_size[1])
            self._draw_state_graph(light_mode=False)

            messagebox.showinfo(
                "Exportación Exitosa",
                "Se guardó 'figura1_grafo_estados.png' (300 DPI, tema claro enriquecido) en la carpeta del proyecto.",
            )
        except Exception as exc:
            self._draw_state_graph(light_mode=False)
            messagebox.showerror("Error al exportar", str(exc))


if __name__ == "__main__":
    app = OBDTelemetryDashboard()
    app.mainloop()
