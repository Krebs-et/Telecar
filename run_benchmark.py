"""
run_benchmark.py
Ejecuta el benchmark experimental (10 repeticiones por nivel, seed=42) en 1 solo hilo
comparando UCS, GBFS y A* + h_PHY(S) sobre los datos del Ford Focus 2002.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from etl_evaluator import FORScanETLEvaluator
from search_engine import OBDTelemetrySearchEngine


def main():
    print("1. Cargando y procesando telemetria real desde 'PID CSV.csv'...")
    etl = FORScanETLEvaluator(csv_path="PID CSV.csv", resample_ms=100)
    etl.extract()
    etl.transform()

    algorithms = ["UCS", "GBFS", "A*"]
    levels = [1, 2, 3]
    n_runs = 10
    base_seed = 42
    records = []

    for lvl in levels:
        print(f"\n2. Ejecutando Nivel {lvl} ({n_runs} repeticiones por algoritmo)...", flush=True)
        for run_idx in range(n_runs):
            current_seed = base_seed + run_idx
            config = etl.build_scenario(level=lvl, seed=current_seed)
            engine = OBDTelemetrySearchEngine(
                config=config,
                f1_evaluator=etl.evaluate_state_f1,
                seed=current_seed,
            )

            for algo in algorithms:
                res = engine.search(algorithm=algo, record_trace=False)
                records.append({
                    "Nivel": f"Nivel {lvl} (n={len(config.pids)})",
                    "Algoritmo": algo,
                    "Run": run_idx + 1,
                    "Tiempo_ms": res.search_time_ms,
                    "Nodos_Expandidos": res.expanded_nodes,
                    "Costo_Latencia_ms": res.latency_cost_ms,
                    "Factor_Ramif_b": res.effective_branching_b_star,
                    "F1_Score": res.f1_score,
                    "PIDs_Seleccionados": ", ".join(res.active_pids),
                })
            print(f"   -> Corrida {run_idx + 1}/{n_runs} completada.", flush=True)

    df_res = pd.DataFrame(records)
    df_res.to_csv("resultados_benchmark_crudos.csv", index=False)

    print("\n=== TABLA DE RESULTADOS COMPARATIVOS (mu +- sigma) ===")
    summary_rows = []
    for (nivel, algo), grp in df_res.groupby(["Nivel", "Algoritmo"], sort=False):
        summary_rows.append({
            "Nivel": nivel,
            "Algoritmo": algo,
            "Tiempo Búsqueda (ms)": f"{grp['Tiempo_ms'].mean():.2f} ± {grp['Tiempo_ms'].std(ddof=1):.2f}",
            "Nodos Expandidos": f"{grp['Nodos_Expandidos'].mean():.1f} ± {grp['Nodos_Expandidos'].std(ddof=1):.1f}",
            "Costo Latencia (ms)": f"{grp['Costo_Latencia_ms'].mean():.1f} ± {grp['Costo_Latencia_ms'].std(ddof=1):.1f}",
            "Factor Ramif. (b*)": f"{grp['Factor_Ramif_b'].mean():.2f}",
            "F1-Score": f"{grp['F1_Score'].mean():.3f}",
        })

    df_summary = pd.DataFrame(summary_rows)
    print(df_summary.to_string(index=False))
    df_summary.to_csv("tabla_ieee_resultados.csv", index=False)

    # Generar Figura 2: Escalabilidad
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x_labels = ["Nivel 1\n(n=6)", "Nivel 2\n(n=10)", "Nivel 3\n(n=14)"]
    x = np.arange(len(x_labels))
    styles = {
        "UCS": ("o--", "#d9534f", "UCS (Base 1)"),
        "GBFS": ("s-.", "#f0ad4e", "GBFS (Base 2)"),
        "A*": ("^-", "#2e7d32", "A* + h_PHY (Propuesta)"),
    }

    for algo, (fmt, color, label) in styles.items():
        sub = df_res[df_res["Algoritmo"] == algo]
        means_nodes = [sub[sub["Nivel"].str.contains(f"Nivel {i}")]["Nodos_Expandidos"].mean() for i in levels]
        stds_nodes = [sub[sub["Nivel"].str.contains(f"Nivel {i}")]["Nodos_Expandidos"].std(ddof=1) for i in levels]
        axes[0].errorbar(x, means_nodes, yerr=stds_nodes, fmt=fmt, color=color, label=label, capsize=4, linewidth=2)

        means_time = [sub[sub["Nivel"].str.contains(f"Nivel {i}")]["Tiempo_ms"].mean() for i in levels]
        stds_time = [sub[sub["Nivel"].str.contains(f"Nivel {i}")]["Tiempo_ms"].std(ddof=1) for i in levels]
        axes[1].errorbar(x, means_time, yerr=stds_time, fmt=fmt, color=color, label=label, capsize=4, linewidth=2)

    axes[0].set_title("Escalabilidad en Espacio de Estados")
    axes[0].set_ylabel("Nodos Expandidos (μ ± σ)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(x_labels)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    axes[1].set_title("Costo Computacional de Búsqueda")
    axes[1].set_ylabel("Tiempo de Búsqueda [ms] (μ ± σ)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(x_labels)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("figura2_escalabilidad.png", dpi=300)
    print("\nArchivos generados: 'tabla_ieee_resultados.csv', 'resultados_benchmark_crudos.csv' y 'figura2_escalabilidad.png'")


if __name__ == "__main__":
    main()