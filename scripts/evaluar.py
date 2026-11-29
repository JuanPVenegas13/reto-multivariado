"""Evalúa los recomendadores por autorrecuperación y guarda los resultados.

Corre la evaluación principal (ruido ±5 %) y una prueba de robustez (ruido ±10 %),
con las mismas semillas y parámetros.

Salidas:
- data/processed/evaluacion_detalle.parquet  → una fila por consulta y método (ruido ±5 %).
  Tiene códigos de producto: es CONFIDENCIAL, se cifra con ./scripts/dvc_encrypt.sh.
- reports/evaluacion_metricas.csv            → métricas agregadas (sin códigos).
- reports/evaluacion_metricas_familia.csv    → lo mismo, separado por familia.
- reports/evaluacion_robustez.csv            → métricas con ruido ±5 % vs. ±10 %.

Uso:  uv run python scripts/evaluar.py      (tarda ~1 minuto)
"""
from pathlib import Path

import pandas as pd

from reto_multivariado.evaluacion import evaluar, generar_consultas, resumir, tabla_robustez
from reto_multivariado.recomendador import RecomendadorBaseline, RecomendadorGower

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA = RAIZ / "data" / "processed" / "productos_limpios.parquet"
DETALLE = RAIZ / "data" / "processed" / "evaluacion_detalle.parquet"
REPORTES = RAIZ / "reports"
METRICAS = REPORTES / "evaluacion_metricas.csv"
METRICAS_FAMILIA = REPORTES / "evaluacion_metricas_familia.csv"
ROBUSTEZ = REPORTES / "evaluacion_robustez.csv"

PARAMETROS = dict(repeticiones=5, visibles=(0.4, 0.7), ruido=0.05, min_visibles=2, semilla=42)
RUIDO_ROBUSTEZ = 0.10


def main() -> None:
    catalogo = pd.read_parquet(ENTRADA)

    metodos = {
        "gower": RecomendadorGower().fit(catalogo),
        "pca_coseno": RecomendadorBaseline("coseno", varianza=0.90).fit(catalogo),
        "pca_euclidiana": RecomendadorBaseline("euclidiana", varianza=0.90).fit(catalogo),
    }

    # Evaluación principal
    consultas = generar_consultas(catalogo, **PARAMETROS)
    print(f"{len(consultas)} consultas perturbadas ({PARAMETROS})")
    detalle = evaluar(metodos, consultas)
    general = resumir(detalle)
    por_familia = resumir(detalle, por=["familia"])

    # Prueba de robustez: mismas consultas pero con el doble de ruido
    consultas_10 = generar_consultas(catalogo, **{**PARAMETROS, "ruido": RUIDO_ROBUSTEZ})
    robustez = tabla_robustez({"±5 %": general,
                               "±10 %": resumir(evaluar(metodos, consultas_10))})

    DETALLE.parent.mkdir(parents=True, exist_ok=True)
    REPORTES.mkdir(parents=True, exist_ok=True)
    detalle.to_parquet(DETALLE, index=False)
    general.round(4).to_csv(METRICAS)
    por_familia.round(4).to_csv(METRICAS_FAMILIA)
    robustez.round(4).to_csv(ROBUSTEZ)

    pd.set_option("display.width", 140)
    print("\n== General (ruido ±5 %)\n", general.round(3))
    print("\n== Por familia\n", por_familia.round(3))
    print("\n== Robustez: ruido ±5 % vs. ±10 %\n", robustez.round(3))
    print(f"\nDetalle → {DETALLE.relative_to(RAIZ)}  (CONFIDENCIAL: cifrar antes de versionar)")
    print(f"Métricas → {REPORTES.relative_to(RAIZ)}/evaluacion_*.csv")


if __name__ == "__main__":
    main()
