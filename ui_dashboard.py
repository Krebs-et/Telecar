"""
ui_dashboard.py
Interfaz Grafica Interactiva (Vista/Controlador MVC) en Tkinter + Matplotlib
para la Optimizacion de Telemetria Vehicular OBD-II (Ford Focus 2002 - SAE J1850 PWM).
Ajustada para pantallas Linux/HiDPI sin recorte de paneles ni columnas.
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
        self.geometry("1420x860")
        self.minsize(1100, 700)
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
        style.configure("MetricVal.TLabel", background=bg_card, foreground="#ffffff", font=("TkFixedFont", 12, "bold"))
        style.configure("MetricSub.TLabel", background=bg_card, foreground="#8b949e", font=("TkDefaultFont", 8))

        style.configure("Accent.TButton", background=accent, foreground="white", font=("TkDefaultFont", 9, "bold"), padding=(8, 5))
        style.map("Accent.TButton", background=[("active", "#3fb950")])

        style.configure("Ctrl.TButton", background="#263042", foreground="white", font=("TkDefaultFont", 9, "bold"), padding=(6, 4))
        style.map("Ctrl.TButton", background=[("active", "#36445c")])

        # Estilo limpio para Treeview en modo oscuro
        style.configure(
            "Custom.Treeview",
            background="#1b2230",
            foreground="#e6edf3",
            fieldbackground="#1b2230",
            rowheigt=29,
            font=("TkDefaultFont", 10),
        )
        style.configure(
            "Custom.Treeview.Heading",
            background="#263042",
            foreground="#79c0ff",
            font=("TkDefaultFont", 10, "bold"),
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

        # Contenedor principal con Grid proporcional (64% izquierda, 36% derecha) para evitar recortes
        main_pane = ttk.Frame(self, padding=(12, 4, 12, 10))
        main_pane.pack(fill=tk.BOTH, expand=True)
        main_pane.columnconfigure(0, weight=16)
        main_pane.columnconfigure(1, weight=9)
        main_pane.rowconfigure(0, weight=1)

        left_col = ttk.Frame(main_pane)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        right_col = ttk.Frame(main_pane)
        right_col.grid(row=0, column=1, sticky="nsew")

        # --- COLUMNA IZQUIERDA: Grafo Matplotlib ---
        graph_card = ttk.Frame(left_col, style="Card.TFrame", padding=6)
        graph_card.pack(fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(7.6, 5.4), dpi=100, facecolor="#1b2230")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#151b26")
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_card)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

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

        # --- COLUMNA DERECHA: Metricas Desacopladas ---
        metrics_card = ttk.Frame(right_col, style="Card.TFrame", padding=10)
        metrics_card.pack(fill=tk.X)

        ttk.Label(metrics_card, text="MÉTRICAS DE RENDIMIENTO", style="CardHeader.TLabel").pack(anchor=tk.W, pady=(0, 6))

        grid_m = ttk.Frame(metrics_card, style="Card.TFrame")
        grid_m.pack(fill=tk.X)

        self.lbl_cpu_time = self._add_metric_box(grid_m, 0, 0, "Tiempo CPU (Puro)", "0.00 ms", "Medición perf_counter()")
        self.lbl_anim_time = self._add_metric_box(grid_m, 0, 1, "Tiempo Animación UI", "0.00 ms", "Renderizado desacoplado")
        self.lbl_latency = self._add_metric_box(grid_m, 1, 0, "Latencia Bus g(S*)", "0.0 ms", "Límite L_max: -- ms")
        self.lbl_f1 = self._add_metric_box(grid_m, 1, 1, "F1-Score (IsoForest)", "0.000", "Meta tau: --")
        self.lbl_expanded = self._add_metric_box(grid_m, 2, 0, "Nodos Expandidos", "0", "Podados: 0")
        self.lbl_bstar = self._add_metric_box(grid_m, 2, 1, "Factor Ramif. (b*)", "0.00", "Profundidad: 0")

        lat_frame = ttk.Frame(metrics_card, style="Card.TFrame")
        lat_frame.pack(fill=tk.X, pady=(8, 2))
        self.lbl_bus_bar = ttk.Label(lat_frame, text="Ocupación Bus J1850: 0 / 0 ms (0%)", style="MetricSub.TLabel")
        self.lbl_bus_bar.pack(anchor=tk.W)
        self.prog_bus = ttk.Progressbar(lat_frame, orient=tk.HORIZONTAL, mode="determinate", maximum=100)
        self.prog_bus.pack(fill=tk.X, pady=(3, 0))

        # Tablero de PIDs candidatos con columnas autoajustables
        pids_card = ttk.Frame(right_col, style="Card.TFrame", padding=10)
        pids_card.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        ttk.Label(pids_card, text="SENSORES OBD-II (PIDs CANDIDATOS)", style="CardHeader.TLabel").pack(anchor=tk.W, pady=(0, 6))

        tree_wrap = ttk.Frame(pids_card, style="Card.TFrame")
        tree_wrap.pack(fill=tk.BOTH, expand=True)

        cols = ("estado", "pid", "lat", "mi")
        self.tree_pids = ttk.Treeview(tree_wrap, columns=cols, show="headings", style="Custom.Treeview", height=14)
        self.tree_pids.heading("estado", text="Estado")
        self.tree_pids.heading("pid", text="Sensor (PID)")
        self.tree_pids.heading("lat", text="Latencia")
        self.tree_pids.heading("mi", text="Info. r_i")

        self.tree_pids.column("estado", width=65, minwidth=60, anchor=tk.CENTER, stretch=True)
        self.tree_pids.column("pid", width=115, minwidth=95, anchor=tk.W, stretch=True)
        self.tree_pids.column("lat", width=72, minwidth=60, anchor=tk.CENTER, stretch=True)
        self.tree_pids.column("mi", width=72, minwidth=60, anchor=tk.CENTER, stretch=True)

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

        if res_traced.success:
            self.lbl_latency[0].config(text=f"{res_traced.latency_cost_ms:.1f} ms")
            self.lbl_f1[0].config(text=f"{res_traced.f1_score:.3f}")
        else:
            self.lbl_latency[0].config(text="SIN SOLUCIÓN")
            self.lbl_f1[0].config(text="0.000")

        self.lbl_latency[1].config(text=f"Límite L_max: {self.current_config.l_max:.0f} ms")
        self.lbl_f1[1].config(text=f"Meta tau: {self.current_config.tau_meta:.2f}")
        self.lbl_expanded[0].config(text=f"{res_traced.expanded_nodes}")
        self.lbl_expanded[1].config(text=f"Podados: {res_traced.pruned_nodes}")
        self.lbl_bstar[0].config(text=f"{res_traced.effective_branching_b_star:.2f}")
        depth = max(0, len(res_traced.solution_path) - 1)
        self.lbl_bstar[1].config(text=f"Profundidad: {depth}")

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
        self.lbl_anim_time[0].config(text="0.00 ms")
        self._update_pid_table(0)
        self._draw_state_graph()
        total = len(self.current_result.trace) if self.current_result else 0
        self.lbl_step_info.config(text=f"Paso: 0 / {total}")

    def _apply_trace_event(self, ev: TraceEvent):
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
            self._update_pid_table(ev.state_mask)
        elif ev.event_type == "prune":
            self.vis_pruned.add(ev.state_mask)
            if ev.parent_mask is not None:
                self.vis_edges.append((ev.parent_mask, ev.state_mask, "prune"))
        elif ev.event_type == "goal":
            self.vis_goal = ev.state_mask
            self._update_pid_table(ev.state_mask)

    def step_forward(self):
        if not self.current_result or self.trace_idx >= len(self.current_result.trace):
            self._stop_play()
            return

        t0 = time.perf_counter()
        ev = self.current_result.trace[self.trace_idx]
        self._apply_trace_event(ev)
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
        for ev in self.current_result.trace:
            self._apply_trace_event(ev)
        self.trace_idx = len(self.current_result.trace)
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

    def _update_pid_table(self, active_mask: int):
        for item in self.tree_pids.get_children():
            self.tree_pids.delete(item)
        if not self.current_config:
            return

        total_lat = 0.0
        for i, pid in enumerate(self.current_config.pids):
            is_on = (active_mask & (1 << i)) != 0
            lat = self.current_config.latencies_ms[i]
            mi = self.current_config.mutual_info_r[i]
            if is_on:
                total_lat += lat
            estado = "● ON" if is_on else "○ OFF"
            tag = "active" if is_on else "inactive"
            self.tree_pids.insert("", tk.END, values=(estado, pid, f"{lat:.0f} ms", f"{mi:.3f}"), tags=(tag,))

        l_max = self.current_config.l_max
        pct = min(100.0, (total_lat / l_max) * 100.0) if l_max > 0 else 0.0
        self.prog_bus["value"] = pct
        self.lbl_bus_bar.config(text=f"Ocupación Bus J1850: {total_lat:.0f} / {l_max:.0f} ms ({pct:.1f}%)")

    def _mask_short_label(self, mask: int) -> str:
        if not self.current_config or mask == 0:
            return "S0"
        names = [self.current_config.pids[i].split("(")[0] for i in range(len(self.current_config.pids)) if (mask & (1 << i)) != 0]
        return "+".join(names)

    def _draw_state_graph(self):
        self.ax.clear()
        self.ax.set_facecolor("#151b26")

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
                    self.ax.plot([x1, x2], [y1, y2], color="#3fb950", linewidth=2.6, zorder=4)
                elif kind == "prune":
                    self.ax.plot([x1, x2], [y1, y2], color="#f85149", linestyle=":", linewidth=0.9, alpha=0.45, zorder=1)
                else:
                    self.ax.plot([x1, x2], [y1, y2], color="#484f58", linewidth=1.0, alpha=0.55, zorder=2)

        groups = {
            "frontier": ([], [], "#f1c40f", "Frontera Abierta"),
            "expanded": ([], [], "#388bfd", "Expandidos (Closed)"),
            "pruned": ([], [], "#f85149", "Podados (g > L_max)"),
            "solution": ([], [], "#2ea043", "Ruta Solución Óptima"),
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
                size = 155 if g_key == "solution" else (85 if g_key == "expanded" else 55)
                edge_c = "#ffffff" if g_key == "solution" else "#0d1117"
                self.ax.scatter(
                    xs, ys, s=size, c=color, edgecolors=edge_c, linewidths=1.1,
                    label=label, zorder=5 if g_key == "solution" else 3
                )

        # Etiquetar S0, nodos intermedios de la ruta optima y S* META
        if 0 in pos:
            self.ax.annotate(
                "S0 (0 ms)", pos[0], textcoords="offset points", xytext=(0, 10),
                ha="center", color="#c9d1d9", fontsize=8, fontweight="bold"
            )
        if self.vis_goal is not None:
            for m in self.current_result.solution_path:
                if m in pos and m != 0 and m != self.vis_goal:
                    g_val = self.node_g.get(m, 0.0)
                    self.ax.annotate(
                        f"{self._mask_short_label(m)} ({g_val:.0f} ms)",
                        pos[m],
                        textcoords="offset points",
                        xytext=(10, 6),
                        ha="left",
                        color="#a5d6ff",
                        fontsize=7.5,
                        fontweight="bold",
                    )
            if self.vis_goal in pos:
                g_opt = self.node_g.get(self.vis_goal, 0.0)
                self.ax.annotate(
                    f"S* META: {self._mask_short_label(self.vis_goal)} ({g_opt:.0f} ms)",
                    pos[self.vis_goal],
                    textcoords="offset points",
                    xytext=(0, -16),
                    ha="center",
                    color="#7ee787",
                    fontsize=8.5,
                    fontweight="bold",
                )

        algo_name = self.var_algo.get()
        self.ax.set_title(
            f"Exploración del Espacio de Estados — {algo_name} | {self.current_config.name} (L_max = {self.current_config.l_max:.0f} ms)",
            color="#e6edf3",
            fontsize=10,
            pad=10,
        )
        self.ax.set_ylabel("Sensores Activos (Profundidad)", color="#8b949e", fontsize=9)
        self.ax.set_yticks(range(0, -max_depth - 1, -1))
        self.ax.set_yticklabels([f"{abs(k)} PIDs" for k in range(0, -max_depth - 1, -1)], color="#8b949e", fontsize=8)
        self.ax.set_xticks([])
        self.ax.margins(x=0.08, y=0.14)
        for spine in self.ax.spines.values():
            spine.set_color("#30363d")

        leg = self.ax.legend(loc="upper right", facecolor="#1b2230", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5)
        leg.set_zorder(10)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def export_figure(self):
        """Exporta captura limpia del grafo para la Figura 1 del articulo IEEE."""
        try:
            self.update_idletasks()
            self.fig.savefig("figura1_grafo_estados.png", dpi=300, facecolor=self.fig.get_facecolor())
            messagebox.showinfo(
                "Exportación Exitosa",
                "Se guardó 'figura1_grafo_estados.png' (300 DPI) en la carpeta del proyecto.",
            )
        except Exception as exc:
            messagebox.showerror("Error al exportar", str(exc))


if __name__ == "__main__":
    app = OBDTelemetryDashboard()
    app.mainloop()