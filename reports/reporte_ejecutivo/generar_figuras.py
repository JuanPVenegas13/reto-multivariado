"""Figuras del reporte ejecutivo (solo métricas agregadas, sin códigos de producto).

Uso:  uv run python reports/reporte_ejecutivo/generar_figuras.py
Requiere data/processed/productos_limpios.parquet para la comparación de modelos de regresión.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reto_multivariado.regresion import (
    ESPECIFICACIONES,
    Especificacion,
    ModeloRegresion,
)

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
FIG = AQUI / "figuras"
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXTO, TEXTO2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": TEXTO2,
                     "axes.labelcolor": TEXTO, "xtick.color": TEXTO2, "ytick.color": TEXTO2,
                     "axes.spines.top": False, "axes.spines.right": False})


def barras(ax, etiquetas, series: dict, decimales=2, sep=0.01):
    x = np.arange(len(etiquetas))
    ancho = 0.8 / len(series)
    for i, ((nombre, vals), color) in enumerate(zip(series.items(), SERIES)):
        pos = x - 0.4 + ancho * (i + 0.5)
        ax.bar(pos, vals, ancho - 0.02, color=color, label=nombre, edgecolor="white", linewidth=1)
        for p, v in zip(pos, vals):
            ax.text(p, v + sep, f"{v:.{decimales}f}", ha="center", va="bottom", fontsize=7, color=TEXTO)
    ax.set_xticks(x, etiquetas)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=len(series), loc="upper left", bbox_to_anchor=(0, 1.12))


def fig_recomendador():
    m = pd.read_csv(RAIZ / "reports" / "evaluacion_metricas.csv").set_index("metodo")
    nombres = {"gower": "Gower", "pca_coseno": "PCA + coseno",
               "pca_euclidiana": "PCA + euclidiana", "azar (referencia)": "Azar"}
    m = m.rename(index=nombres)
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    barras(ax, m.index, {"hit@5": m["hit@5"], "hit@10": m["hit@10"], "MRR": m["MRR"]})
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Proporción")
    fig.tight_layout()
    fig.savefig(FIG / "evaluacion_recomendador.pdf")


def fig_regresion():
    cat = pd.read_parquet(RAIZ / "data" / "processed" / "productos_limpios.parquet")
    log = ["factor_velocidad", "visc_aceite_base_40c_cst"]
    variantes = {
        "Viscosidad\n(p = 1)": (["visc_aceite_base_40c_cst"], []),
        "+ espesante\n(p = 4)": (["visc_aceite_base_40c_cst"], ["espesante"]),
        "+ aceite base\n(p = 8)": (["visc_aceite_base_40c_cst"], ["espesante", "aceite_base"]),
        "+ penetración\n(p = 9)": (ESPECIFICACIONES["factor_velocidad"].numericas,
                                  ["espesante", "aceite_base"]),
    }
    filas = {}
    for k, (num, cats) in variantes.items():
        mm = ModeloRegresion(Especificacion(k, "grasa", "factor_velocidad", num, cats, log)).fit(cat)
        filas[k] = mm.metricas_
    t = pd.DataFrame(filas).T
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    barras(ax, t.index, {"R²": t["R2"].astype(float), "R² ajustado": t["R2_ajustado"].astype(float),
                         "R² validación cruzada": t["R2_cv"].astype(float)}, decimales=3, sep=0.002)
    ax.set_ylim(0.6, 0.77)
    ax.set_ylabel("Coeficiente de determinación")
    fig.tight_layout()
    fig.savefig(FIG / "regresion_variantes.pdf")
    print(t[["n", "p", "R2", "R2_ajustado", "R2_cv", "error_relativo_mediano_cv"]])


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_recomendador()
    fig_regresion()
