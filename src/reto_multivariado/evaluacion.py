"""Evaluación por autorrecuperación.

No hay casos históricos con "la respuesta correcta", así que se simulan:
para cada producto se esconden variables al azar, se mueve un poco el valor de
las que quedan visibles (ruido) y se usa eso como consulta. Un buen método debe
regresar al producto original en las primeras posiciones.

Todos los métodos se evalúan con las mismas consultas (semilla fija).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from reto_multivariado.recomendador import VARIABLES, variables_de

TOLERANCIA_EMPATE = 1e-12


def generar_consultas(catalogo: pd.DataFrame, repeticiones: int = 5,
                      visibles: tuple[float, float] = (0.4, 0.7), ruido: float = 0.05,
                      min_visibles: int = 2, semilla: int = 42) -> list[dict]:
    """Crea `repeticiones` consultas perturbadas por producto.

    - Se deja visible una fracción U(0.4, 0.7) de las variables que el producto tiene llenas,
      con al menos `min_visibles` (o todas, si el producto tiene menos).
    - Las numéricas visibles se multiplican por U(1 - ruido, 1 + ruido).
      Categóricas y binarias no llevan ruido (no tiene sentido "PAO + 5 %").
    - La consulta pide NSF solo si el producto original lo tiene.
    """
    rng = np.random.default_rng(semilla)
    consultas = []
    for _, prod in catalogo.iterrows():
        familia = prod["familia"]
        numericas = set(VARIABLES[familia]["numericas"])
        disponibles = [v for v in variables_de(familia) if pd.notna(prod[v])]
        n_disp = len(disponibles)
        for rep in range(repeticiones):
            n_vis = min(n_disp, max(min_visibles, int(np.round(rng.uniform(*visibles) * n_disp))))
            elegidas = set(rng.choice(disponibles, size=n_vis, replace=False))
            valores = {}
            for v in disponibles:  # se recorre en orden fijo para que el azar sea reproducible
                if v not in elegidas:
                    continue
                val = prod[v]
                if v in numericas:
                    val = float(val) * (1 + rng.uniform(-ruido, ruido))
                valores[v] = val
            consultas.append({
                "id_consulta": len(consultas),
                "objetivo": prod["codigo"],
                "familia": familia,
                "repeticion": rep,
                "n_disponibles": n_disp,
                "n_visibles": n_vis,
                "consulta": {"familia": familia, "requiere_nsf": bool(prod["nsf"]), **valores},
            })
    return consultas


def posicion_objetivo(ranking: pd.DataFrame, objetivo: str) -> int:
    """Posición del producto buscado en el ranking completo.

    Empates: criterio pesimista, el objetivo queda al final de su grupo empatado.
    Si no se pudo comparar (distancia NaN), queda en el último lugar.
    """
    d = ranking["distancia"].to_numpy()
    d_obj = d[(ranking["codigo"] == objetivo).to_numpy()]
    if len(d_obj) == 0:
        raise ValueError(f"{objetivo} no pasó el filtro duro; revisa la consulta")
    if np.isnan(d_obj[0]):
        return len(ranking)
    return int((d <= d_obj[0] + TOLERANCIA_EMPATE).sum())


def evaluar(metodos: dict, consultas: list[dict]) -> pd.DataFrame:
    """Corre cada método (ya ajustado con fit) sobre todas las consultas.

    Regresa una fila por (consulta, método). Contiene códigos de producto: es confidencial.
    """
    filas = []
    for nombre, metodo in metodos.items():
        for c in consultas:
            ranking = metodo.recomendar(c["consulta"], k=None)
            filas.append({
                "id_consulta": c["id_consulta"], "metodo": nombre, "objetivo": c["objetivo"],
                "familia": c["familia"], "repeticion": c["repeticion"],
                "n_disponibles": c["n_disponibles"], "n_visibles": c["n_visibles"],
                "requiere_nsf": c["consulta"]["requiere_nsf"],
                "n_candidatos": len(ranking),
                "posicion": posicion_objetivo(ranking, c["objetivo"]),
            })
    return pd.DataFrame(filas)


def tabla_robustez(resumenes: dict) -> pd.DataFrame:
    """Une resúmenes de `resumir` hechos con distinto ruido en una tabla comparativa.

    `resumenes` = {"±5 %": resumir(detalle_5), "±10 %": resumir(detalle_10)}.
    Regresa hit@5, hit@10 y MRR por método (filas) y nivel de ruido (columnas).
    """
    metricas = ["hit@5", "hit@10", "MRR"]
    tabla = pd.concat({nombre: r[metricas] for nombre, r in resumenes.items()}, axis=1)
    tabla = tabla.swaplevel(axis=1)
    orden = pd.MultiIndex.from_product([metricas, list(resumenes)])
    return tabla[orden]


def _metricas(g: pd.DataFrame) -> pd.Series:
    pos = g["posicion"]
    return pd.Series({
        "hit@5": (pos <= 5).mean(),
        "hit@10": (pos <= 10).mean(),
        "MRR": (1 / pos).mean(),
        "posicion_mediana": pos.median(),
        "n_consultas": len(g),
    })


def _azar(g: pd.DataFrame) -> pd.Series:
    """Lo que obtendría un método que ordena al azar (valor esperado, referencia)."""
    n = g["n_candidatos"].to_numpy()
    armonico = np.array([np.sum(1 / np.arange(1, m + 1)) for m in n])
    return pd.Series({
        "hit@5": np.mean(np.minimum(5, n) / n),
        "hit@10": np.mean(np.minimum(10, n) / n),
        "MRR": np.mean(armonico / n),
        "posicion_mediana": np.median((n + 1) / 2),
        "n_consultas": len(g),
    })


def resumir(detalle: pd.DataFrame, por: list[str] | None = None) -> pd.DataFrame:
    """Métricas agregadas (hit@5, hit@10, MRR) por método, y opcionalmente por otra columna.

    Incluye la fila "azar" como referencia mínima. No contiene códigos de producto.
    """
    por = por or []
    grupos = ["metodo", *por]
    res = detalle.groupby(grupos).apply(_metricas, include_groups=False)
    una_vez = detalle[detalle["metodo"] == detalle["metodo"].iloc[0]]
    azar = (una_vez.groupby(por).apply(_azar, include_groups=False) if por
            else _azar(una_vez).to_frame().T)
    azar = azar.assign(metodo="azar (referencia)").reset_index()
    if not por:
        azar = azar.drop(columns="index")
    azar = azar.set_index(grupos)
    res = pd.concat([res, azar])
    res["n_consultas"] = res["n_consultas"].astype(int)
    return res
