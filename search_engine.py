"""
search_engine.py
Motor desacoplado de Busqueda en Espacios de Estados (UCS, GBFS y A* con Heuristica Admisible h_PHY)
para seleccion optima de telemetria OBD-II bajo restricciones de latencia.
"""

from dataclasses import dataclass, field
import heapq
import math
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from etl_evaluator import ScenarioConfig


@dataclass
class TraceEvent:
    step: int
    event_type: str  # "push_frontier" | "expand" | "prune" | "goal"
    state_mask: int
    parent_mask: Optional[int]
    g_cost: float
    h_cost: float
    f_cost: float
    active_pids: List[str]


@dataclass
class SearchResult:
    algorithm: str
    level: int
    success: bool
    goal_mask: int
    active_pids: List[str]
    search_time_ms: float
    expanded_nodes: int
    pruned_nodes: int
    generated_nodes: int
    latency_cost_ms: float
    effective_branching_b_star: float
    f1_score: float
    solution_path: List[int]
    trace: List[TraceEvent] = field(default_factory=list)


def compute_effective_branching_factor(n_expanded: int, depth: int) -> float:
    """Resuelve N + 1 = 1 + b* + (b*)^2 + ... + (b*)^d para obtener b*."""
    if depth <= 0 or n_expanded <= 0:
        return 0.0
    if depth == 1:
        return float(n_expanded)

    low, high = 1.0, max(2.0, float(n_expanded))
    for _ in range(60):
        mid = 0.5 * (low + high)
        geom = (depth + 1.0) if abs(mid - 1.0) < 1e-9 else (mid ** (depth + 1) - 1.0) / (mid - 1.0)
        if geom < (n_expanded + 1):
            low = mid
        else:
            high = mid
    return round(0.5 * (low + high), 2)


class OBDTelemetrySearchEngine:
    """
    Implementa UCS, GBFS y A* + h_PHY(S) sobre mascaras de bits enteras (int de n bits).
    Separa estrictamente la medicion de tiempo puro de CPU (time.perf_counter)
    de la recoleccion opcional de trazas para la interfaz grafica.
    """

    def __init__(
        self,
        config: ScenarioConfig,
        f1_evaluator: Callable[[ScenarioConfig, int, int], float],
        seed: int = 42,
    ):
        self.config = config
        self.n = len(config.pids)
        self.latencies = config.latencies_ms
        self.mi_r = config.mutual_info_r
        self.l_max = config.l_max
        self.tau_meta = config.tau_meta
        self.i_meta = config.i_meta
        self.f1_evaluator = f1_evaluator
        self.seed = seed

    def mask_to_pids(self, state_mask: int) -> List[str]:
        return [self.config.pids[i] for i in range(self.n) if (state_mask & (1 << i)) != 0]

    def h_phy(self, state_mask: int) -> float:
        """
        Heuristica fisica admisible:
        h_PHY(S) = ceil(Delta_I(S) / r_max(S)) * l_min(S)
        """
        i_acc = 0.0
        r_max = 0.0
        l_min = float("inf")

        for i in range(self.n):
            if (state_mask & (1 << i)) != 0:
                i_acc += float(self.mi_r[i])
            else:
                if self.mi_r[i] > r_max:
                    r_max = float(self.mi_r[i])
                if self.latencies[i] < l_min:
                    l_min = float(self.latencies[i])

        delta_i = max(0.0, self.i_meta - i_acc)
        if delta_i <= 1e-9 or r_max <= 0.0 or math.isinf(l_min):
            return 0.0

        return float(math.ceil(delta_i / r_max) * l_min)

    def _priority(self, algorithm: str, g_cost: float, h_cost: float) -> float:
        if algorithm == "UCS":
            return g_cost
        if algorithm == "GBFS":
            return h_cost
        if algorithm == "A*":
            return g_cost + h_cost
        raise ValueError(f"Algoritmo no soportado: {algorithm}")

    def search(self, algorithm: str = "A*", record_trace: bool = False) -> SearchResult:
        """Ejecuta 'UCS', 'GBFS' o 'A*' desde S0 = 0."""
        algo = algorithm.upper().strip()
        if algo in ("A_STAR", "ASTAR", "A*+HPHY", "A* + H_PHY"):
            algo = "A*"

        s0 = 0
        h0 = 0.0 if algo == "UCS" else self.h_phy(s0)
        f0 = self._priority(algo, 0.0, h0)

        frontier: List[Tuple[float, float, int]] = []
        heapq.heappush(frontier, (f0, h0, s0))

        g_score: Dict[int, float] = {s0: 0.0}
        parent: Dict[int, Optional[int]] = {s0: None}
        closed: Set[int] = set()
        pruned: Set[int] = set()
        generated_count = 1
        trace: List[TraceEvent] = []
        step_idx = 0

        if record_trace:
            trace.append(TraceEvent(step_idx, "push_frontier", s0, None, 0.0, h0, f0, []))
            step_idx += 1

        t_start = time.perf_counter()
        goal_mask = -1
        goal_f1 = 0.0

        while frontier:
            f_curr, h_curr, s_curr = heapq.heappop(frontier)

            if s_curr in closed:
                continue

            closed.add(s_curr)
            g_curr = g_score[s_curr]

            if record_trace:
                trace.append(
                    TraceEvent(step_idx, "expand", s_curr, parent.get(s_curr), g_curr, h_curr, f_curr, self.mask_to_pids(s_curr))
                )
                step_idx += 1

            if s_curr != 0:
                f1_val = self.f1_evaluator(self.config, s_curr, self.seed)
                if f1_val >= self.tau_meta:
                    goal_mask = s_curr
                    goal_f1 = f1_val
                    if record_trace:
                        trace.append(
                            TraceEvent(step_idx, "goal", s_curr, parent.get(s_curr), g_curr, h_curr, f_curr, self.mask_to_pids(s_curr))
                        )
                    break

            for i in range(self.n):
                if (s_curr & (1 << i)) == 0:
                    s_next = s_curr | (1 << i)
                    g_next = g_curr + float(self.latencies[i])

                    if g_next > self.l_max:
                        if s_next not in pruned:
                            pruned.add(s_next)
                            if record_trace:
                                trace.append(
                                    TraceEvent(step_idx, "prune", s_next, s_curr, g_next, 0.0, g_next, self.mask_to_pids(s_next))
                                )
                                step_idx += 1
                        continue

                    if s_next not in g_score or g_next < g_score[s_next]:
                        g_score[s_next] = g_next
                        parent[s_next] = s_curr
                        h_next = 0.0 if algo == "UCS" else self.h_phy(s_next)
                        f_next = self._priority(algo, g_next, h_next)
                        heapq.heappush(frontier, (f_next, h_next, s_next))
                        generated_count += 1

                        if record_trace:
                            trace.append(
                                TraceEvent(step_idx, "push_frontier", s_next, s_curr, g_next, h_next, f_next, self.mask_to_pids(s_next))
                            )
                            step_idx += 1

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        path: List[int] = []
        if goal_mask != -1:
            curr: Optional[int] = goal_mask
            while curr is not None:
                path.append(curr)
                curr = parent.get(curr)
            path.reverse()

        depth = max(0, len(path) - 1)
        b_star = compute_effective_branching_factor(len(closed), depth)

        return SearchResult(
            algorithm=algo,
            level=self.config.level,
            success=(goal_mask != -1),
            goal_mask=goal_mask if goal_mask != -1 else 0,
            active_pids=self.mask_to_pids(goal_mask) if goal_mask != -1 else [],
            search_time_ms=elapsed_ms,
            expanded_nodes=len(closed),
            pruned_nodes=len(pruned),
            generated_nodes=generated_count,
            latency_cost_ms=g_score[goal_mask] if goal_mask != -1 else float("inf"),
            effective_branching_b_star=b_star,
            f1_score=goal_f1,
            solution_path=path,
            trace=trace,
        )