"""Ajusta los modelos de regresión y genera la base extendida con valores estimados.

Salidas:
- data/processed/productos_extendidos.parquet → base limpia + columnas <objetivo>_estimado
  y <objetivo>_fuente ("medido"/"estimado"). CONFIDENCIAL: se cifra con
  ./scripts/dvc_encrypt.sh.
- reports/regresion_metricas.csv      → R² y R² ajustado del ajuste; R², RMSE y MAE con validación cruzada (sin códigos).
- reports/regresion_coeficientes.csv  → coeficientes, p-values e interpretación (sin códigos).

Uso:  uv run python scripts/extender_datos.py
"""
from pathlib import Path

import pandas as pd

from reto_multivariado.regresion import ajustar_todos, extender_catalogo

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA = RAIZ / "data" / "processed" / "productos_limpios.parquet"
SALIDA = RAIZ / "data" / "processed" / "productos_extendidos.parquet"
METRICAS = RAIZ / "reports" / "regresion_metricas.csv"
COEFICIENTES = RAIZ / "reports" / "regresion_coeficientes.csv"


def main() -> None:
    catalogo = pd.read_parquet(ENTRADA)
    modelos = ajustar_todos(catalogo)
    extendido = extender_catalogo(catalogo, modelos)

    metricas = pd.DataFrame([m.metricas_ for m in modelos.values()])
    coeficientes = pd.concat({n: m.coeficientes_ for n, m in modelos.items()},
                             names=["modelo", "i"]).reset_index(level="i", drop=True)

    METRICAS.parent.mkdir(parents=True, exist_ok=True)
    extendido.to_parquet(SALIDA, index=False)
    metricas.round(4).to_csv(METRICAS, index=False)
    coeficientes.round(4).to_csv(COEFICIENTES)

    pd.set_option("display.width", 160)
    print("== Métricas (R² y R² ajustado del ajuste; *_cv con validación cruzada, 5 folds)\n", metricas.round(3).to_string(index=False))
    for nombre, m in modelos.items():
        obj = m.esp.objetivo
        conteo = extendido[f"{obj}_fuente"].value_counts().to_dict()
        print(f"\n{nombre}: {conteo}")
    print(f"\nBase extendida → {SALIDA.relative_to(RAIZ)}  (CONFIDENCIAL: cifrar antes de versionar)")
    print(f"Reportes → {METRICAS.relative_to(RAIZ)}, {COEFICIENTES.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
