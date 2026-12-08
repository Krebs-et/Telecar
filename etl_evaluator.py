"""
etl_evaluator.py
Pipeline KDD / ETL y Evaluador de Anomalias (Isolation Forest) para Telemetria OBD-II FORScan.
Plataforma: Ford Focus 2002 (ECU EEC-V, SAE J1850 PWM @ 41.6 kbps).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score


PID_CATALOG_14: List[str] = [
    "RPM(1/min)",
    "MAF(g/s)",
    "LONGFT1(%)",
    "SHRTFT1(%)",
    "ECT(°C)",
    "IAT(°C)",
    "ENGLOAD(%)",
    "O2S11_V(V)",
    "SPARKADV(°)",
    "VPWR(V)",
    "TP_F",
    "EGRVR(%)",
    "VSS(km/h)",
    "FUELSYS",
]

# Latencia fisica por PID en bus SAE J1850 PWM (41.6 kbps) calibrada desde captura ELM327/FORScan (ms)
BASE_J1850_LATENCIES_MS: Dict[str, float] = {
    "RPM(1/min)": 22.0,
    "MAF(g/s)": 24.0,
    "LONGFT1(%)": 26.0,
    "SHRTFT1(%)": 26.0,
    "ECT(°C)": 28.0,
    "IAT(°C)": 28.0,
    "ENGLOAD(%)": 30.0,
    "O2S11_V(V)": 32.0,
    "SPARKADV(°)": 31.0,
    "VPWR(V)": 29.0,
    "TP_F": 34.0,
    "EGRVR(%)": 36.0,
    "VSS(km/h)": 25.0,
    "FUELSYS": 35.0,
}


@dataclass
class ScenarioConfig:
    level: int
    name: str
    pids: List[str]
    latencies_ms: np.ndarray
    mutual_info_r: np.ndarray
    l_max: float
    tau_meta: float
    i_meta: float
    X_train_s: np.ndarray
    X_val_s: np.ndarray
    y_val: np.ndarray


class FORScanETLEvaluator:
    """
    Implementa el flujo KDD/ETL sobre logs .csv reales de FORScan y expone
    una funcion de evaluacion F1(S) respaldada por Isolation Forest con cache O(1).
    """

    def __init__(self, csv_path: str = "PID CSV.csv", resample_ms: int = 100):
        self.csv_path = csv_path
        self.resample_ms = resample_ms
        self.raw_df: Optional[pd.DataFrame] = None
        self.resampled_df: Optional[pd.DataFrame] = None
        self.empirical_forscan_deltas: Dict[str, float] = {}
        self._f1_cache: Dict[Tuple[int, int, int], float] = {}

    def extract(self) -> pd.DataFrame:
        """Fase Extract: Carga CSV exportado por FORScan (separador ';' y nulos '-')."""
        df = pd.read_csv(self.csv_path, sep=";", na_values=["-"])
        self.raw_df = df

        first_times = {}
        for p in PID_CATALOG_14:
            if p in df.columns:
                idx = df[p].first_valid_index()
                first_times[p] = float(df.loc[idx, "time(ms)"]) if idx is not None else np.nan
        ordered = sorted(first_times.items(), key=lambda x: x[1])
        prev = 0.0
        for p, t in ordered:
            delta = (t - prev) if t > 0 else 128.0
            self.empirical_forscan_deltas[p] = delta
            prev = t
        return df

    def transform(self) -> pd.DataFrame:
        """Fase Transform: Codificacion, remuestreo uniforme a 10 Hz (dt=100 ms) e interpolacion lineal."""
        if self.raw_df is None:
            self.extract()
        df = self.raw_df.copy()

        if "FUELSYS" in df.columns:
            df["FUELSYS"] = df["FUELSYS"].map({"Open Loop": 0.0, "Closed Loop": 1.0}).astype(float)
        if "TP_F" in df.columns:
            df["TP_F"] = df["TP_F"].map({"NO": 0.0, "SI": 1.0}).astype(float)

        df = df.groupby("time(ms)", as_index=False).last()
        t_min, t_max = df["time(ms)"].min(), df["time(ms)"].max()
        grid = np.arange(t_min, t_max + self.resample_ms, self.resample_ms)

        res = pd.DataFrame({"time(ms)": grid})
        for col in PID_CATALOG_14:
            valid = df[["time(ms)", col]].dropna()
            res[col] = np.interp(grid, valid["time(ms)"], valid[col])

        self.resampled_df = res
        return res

    def build_scenario(self, level: int, seed: int = 42) -> ScenarioConfig:
        """
        Fase Load: Construye los 3 escenarios experimentales sobre telemetria del Ford Focus 2002
        con acoplamiento fisico multivariado (requiriendo 2-4 PIDs correlacionados para detectar
        la falla incipiente sin falsos positivos y garantizando solucion dentro de L_max).
        """
        if self.resampled_df is None:
            self.transform()

        rng = np.random.RandomState(seed + level * 100)
        df = self.resampled_df

        base_df = df[(df["ECT(°C)"] >= 75.0) & (df["ECT(°C)"] < 104.0)].copy().reset_index(drop=True)
        n_total = 1600
        idx_sample = rng.choice(len(base_df), size=n_total, replace=True)
        healthy = base_df.iloc[idx_sample].copy().reset_index(drop=True)

        # Operacion normal bimodal (ralenti y crucero ligero): los rangos marginales de cada PID
        # son normales, por lo que 1 solo sensor no basta para aislar la falla acoplada.
        mode = rng.choice([0.0, 1.0], size=n_total)
        healthy["RPM(1/min)"] = 720.0 + 760.0 * mode + rng.normal(0, 26, size=n_total)
        healthy["MAF(g/s)"] = 1.85 + 2.15 * mode + rng.normal(0, 0.08, size=n_total)
        healthy["LONGFT1(%)"] = -4.0 + 6.0 * mode + rng.normal(0, 0.9, size=n_total)
        healthy["SHRTFT1(%)"] = 1.0 - 4.0 * mode + rng.normal(0, 1.3, size=n_total)
        healthy["ECT(°C)"] = 89.0 + 11.0 * mode + rng.normal(0, 1.1, size=n_total)
        healthy["IAT(°C)"] = 29.0 + 9.0 * mode + rng.normal(0, 0.9, size=n_total)
        healthy["ENGLOAD(%)"] = 14.5 + 8.0 * mode + rng.normal(0, 0.7, size=n_total)
        healthy["O2S11_V(V)"] = np.clip(0.35 + 0.30 * mode + rng.normal(0, 0.06, size=n_total), 0.05, 0.85)
        healthy["SPARKADV(°)"] = 26.0 + 13.0 * mode + rng.normal(0, 1.2, size=n_total)
        healthy["VPWR(V)"] = 14.22 + 0.16 * mode + rng.normal(0, 0.04, size=n_total)

        n_anom = int(n_total * 0.30)
        anom = healthy.iloc[:n_anom].copy().reset_index(drop=True)

        if level == 1:
            pids = ["RPM(1/min)", "MAF(g/s)", "LONGFT1(%)", "SHRTFT1(%)", "ENGLOAD(%)", "O2S11_V(V)"]
            l_max, tau_meta = 180.0, 0.88
            anom["RPM(1/min)"] = 1480.0 + rng.normal(0, 26, size=n_anom)
            anom["MAF(g/s)"] = 1.85 + rng.normal(0, 0.08, size=n_anom)
            anom["LONGFT1(%)"] = 2.0 + rng.normal(0, 0.9, size=n_anom)
            i_meta_factor = 1.45
        elif level == 2:
            pids = [
                "RPM(1/min)", "MAF(g/s)", "LONGFT1(%)", "SHRTFT1(%)", "ECT(°C)",
                "IAT(°C)", "ENGLOAD(%)", "O2S11_V(V)", "SPARKADV(°)", "VPWR(V)"
            ]
            l_max, tau_meta = 140.0, 0.90
            anom["ECT(°C)"] = 89.0 + rng.normal(0, 1.1, size=n_anom)
            anom["IAT(°C)"] = 38.0 + rng.normal(0, 0.9, size=n_anom)
            anom["VPWR(V)"] = 14.22 + rng.normal(0, 0.04, size=n_anom)
            anom["ENGLOAD(%)"] = 22.5 + rng.normal(0, 0.7, size=n_anom)
            i_meta_factor = 1.65
        elif level == 3:
            # Perturbacion acoplada en sensores intermedios de baja latencia (suma = 108 ms <= 115 ms)
            pids = list(PID_CATALOG_14)
            l_max, tau_meta = 115.0, 0.92
            anom["LONGFT1(%)"] = 2.0 + rng.normal(0, 0.9, size=n_anom)   # Trim de crucero
            anom["ECT(°C)"] = 89.0 + rng.normal(0, 1.1, size=n_anom)      # Temp de ralenti
            anom["VPWR(V)"] = 14.38 + rng.normal(0, 0.04, size=n_anom)    # Voltaje alto
            anom["VSS(km/h)"] = 0.0 + rng.normal(0, 0.3, size=n_anom)     # Vehiculo detenido
            i_meta_factor = 1.80
        else:
            raise ValueError("El nivel experimental debe ser 1, 2 o 3.")

        n_train = int(0.70 * n_total)
        X_train = healthy.iloc[:n_train][pids].values
        X_val_healthy = healthy.iloc[n_train:][pids].values
        X_val_anom = anom[pids].values

        X_val = np.vstack([X_val_healthy, X_val_anom])
        y_val = np.concatenate([np.zeros(len(X_val_healthy), dtype=int), np.ones(len(X_val_anom), dtype=int)])

        scaler = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train)
        X_val_s = scaler.transform(X_val)

        mi_raw = mutual_info_classif(X_val_s, y_val, random_state=seed)
        cov_shift = np.abs(np.mean(X_val_s[y_val == 1], axis=0)) + np.std(X_val_s[y_val == 1], axis=0)
        rel_score = 0.6 * (mi_raw / (mi_raw.max() + 1e-9)) + 0.4 * (cov_shift / (cov_shift.max() + 1e-9))
        mi_norm = np.clip(rel_score / rel_score.max(), 0.05, 1.0)

        latencies = np.array([BASE_J1850_LATENCIES_MS[p] for p in pids], dtype=float)
        i_meta = round(float(i_meta_factor * np.max(mi_norm)), 4)

        return ScenarioConfig(
            level=level,
            name=f"Nivel {level} (n={len(pids)} PIDs)",
            pids=pids,
            latencies_ms=latencies,
            mutual_info_r=mi_norm,
            l_max=l_max,
            tau_meta=tau_meta,
            i_meta=i_meta,
            X_train_s=X_train_s,
            X_val_s=X_val_s,
            y_val=y_val,
        )

    def evaluate_state_f1(self, config: ScenarioConfig, state_mask: int, seed: int = 42) -> float:
        """Evalua F1(S) del subconjunto de PIDs representado por la mascara de bits S."""
        if state_mask == 0:
            return 0.0
        cache_key = (config.level, state_mask, seed)
        if cache_key in self._f1_cache:
            return self._f1_cache[cache_key]

        cols = [i for i in range(len(config.pids)) if (state_mask & (1 << i)) != 0]
        clf = IsolationForest(
            n_estimators=40,
            contamination=0.04,
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(config.X_train_s[:, cols])
        preds = (clf.predict(config.X_val_s[:, cols]) == -1).astype(int)
        score = float(f1_score(config.y_val, preds, zero_division=0))
        self._f1_cache[cache_key] = score
        return score