"""Modelo de estimación: regresión lineal multivariada.

Dos usos que pide el reto:

1. **Extensión de la base de datos**: estimar los valores que faltan de una variable
   a partir de otras que sí se midieron (`extender`).
2. **Características a modificar**: dado el producto más parecido y el valor que
   necesita el cliente, calcular cuánto habría que mover cada predictor (`que_modificar`).

Modelos definidos (ESPECIFICACIONES):
- factor_velocidad (grasas) ~ log visc. aceite base + penetración + espesante + aceite base
- visc_100c_cst  (aceites) ~ log visc. a 40 °C

Uso:
    modelo = ModeloRegresion(ESPECIFICACIONES["factor_velocidad"]).fit(catalogo)
    modelo.metricas_          → R², R² ajustado; R², RMSE y MAE con validación cruzada
    modelo.coeficientes_      → coeficientes, p-values e interpretación
    modelo.extender(catalogo) → catálogo con la columna <objetivo>_estimado
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

CENSURADOS = {"mayor", "menor"}  # no se entrena con cotas: no son el valor real
PASO_LINEAL = 10                 # para interpretar predictores sin log: efecto de +10 unidades


@dataclass
class Especificacion:
    """Qué se predice, con qué y en qué escala."""
    nombre: str
    familia: str
    objetivo: str
    numericas: list[str]
    categoricas: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)  # variables en log10 (objetivo y/o predictores)


ESPECIFICACIONES = {
    "factor_velocidad": Especificacion(
        nombre="factor_velocidad", familia="grasa", objetivo="factor_velocidad",
        numericas=["visc_aceite_base_40c_cst", "penetracion_cono_25c"],
        categoricas=["espesante", "aceite_base"],
        log=["factor_velocidad", "visc_aceite_base_40c_cst"],
    ),
    "visc_100c_cst": Especificacion(
        nombre="visc_100c_cst", familia="aceite", objetivo="visc_100c_cst",
        numericas=["visc_40c_cst"],
        log=["visc_100c_cst", "visc_40c_cst"],
    ),
}


class ModeloRegresion:
    """Regresión lineal (sklearn) con one-hot de categóricas y log10 donde aplica."""

    def __init__(self, esp: Especificacion, folds: int = 5, semilla: int = 42):
        self.esp = esp
        self.folds = folds
        self.semilla = semilla

    # --- Preparación ---------------------------------------------------------

    def _columnas(self) -> list[str]:
        return [*self.esp.numericas, *self.esp.categoricas]

    def datos_entrenamiento(self, catalogo: pd.DataFrame) -> pd.DataFrame:
        """Filas de la familia con objetivo y predictores medidos (sin censurados)."""
        d = catalogo[catalogo["familia"] == self.esp.familia]
        usadas = [self.esp.objetivo, *self._columnas()]
        d = d.dropna(subset=usadas)
        for c in [self.esp.objetivo, *self.esp.numericas]:
            tipo = f"{c}__tipo"
            if tipo in d:
                d = d[~d[tipo].isin(CENSURADOS)]
        return d

    def _X(self, d: pd.DataFrame) -> pd.DataFrame:
        x = d[self._columnas()].copy()
        for c in self.esp.numericas:
            x[c] = x[c].astype(float)
            if c in self.esp.log:
                x[c] = np.log10(x[c].where(x[c] > 0))
        return x

    def _a_escala(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        return np.log10(y) if self.esp.objetivo in self.esp.log else y

    def _de_escala(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        return 10 ** y if self.esp.objetivo in self.esp.log else y

    def _nuevo_pipeline(self):
        if self.esp.categoricas:
            pre = ColumnTransformer(
                [("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                  self.esp.categoricas)],
                remainder="passthrough", verbose_feature_names_out=False)
        else:
            pre = ColumnTransformer([], remainder="passthrough", verbose_feature_names_out=False)
        return make_pipeline(pre, LinearRegression())

    # --- Ajuste y métricas ---------------------------------------------------

    def fit(self, catalogo: pd.DataFrame) -> ModeloRegresion:
        d = self.datos_entrenamiento(catalogo)
        x, y_real = self._X(d), d[self.esp.objetivo].astype(float)
        y = self._a_escala(y_real)

        # Validación cruzada: cada producto se predice con un modelo que no lo vio
        cv = KFold(self.folds, shuffle=True, random_state=self.semilla)
        pred_cv = cross_val_predict(self._nuevo_pipeline(), x, y, cv=cv)
        self.real_ = y_real
        self.pred_cv_ = pd.Series(self._de_escala(pred_cv), index=d.index)

        self.modelo_ = self._nuevo_pipeline().fit(x, y)
        pred_ajuste = self.modelo_.predict(x)
        self.n_regresores_ = len(self.modelo_.steps[-1][1].coef_)  # columnas tras el one-hot
        self.metricas_ = self._metricas(y, pred_cv, y_real.to_numpy(), self.pred_cv_.to_numpy(),
                                        pred_ajuste)
        self.rangos_ = {c: (d[c].min(), d[c].max()) for c in self.esp.numericas}
        self.coeficientes_ = self._tabla_coeficientes(x, y)
        return self

    def _metricas(self, y, pred, y_orig, pred_orig, pred_ajuste) -> dict:
        """Métricas del ajuste (R², R² ajustado) y de validación cruzada (R²_cv, RMSE, MAE).

        R² ajustado = 1 − (1 − R²)·(n − 1)/(n − p − 1), con p = regresores después del
        one-hot (sin intercepto). Penaliza agregar variables que no aportan: a diferencia
        del R², puede bajar al meter un predictor inútil. El R²_cv también penaliza el
        sobreajuste, pero midiendo el error sobre datos que el modelo no vio.
        """
        n, p = len(y), self.n_regresores_
        sct = np.sum((y - y.mean()) ** 2)
        r2_ajuste = 1 - np.sum((y - pred_ajuste) ** 2) / sct
        r2_ajustado = 1 - (1 - r2_ajuste) * (n - 1) / (n - p - 1) if n - p - 1 > 0 else np.nan
        resid = y - pred
        r2 = 1 - np.sum(resid ** 2) / sct
        error_rel = np.abs(pred_orig - y_orig) / np.abs(y_orig)
        return {
            "modelo": self.esp.nombre,
            "familia": self.esp.familia,
            "n": n,
            "p": p,
            "R2": float(r2_ajuste),
            "R2_ajustado": float(r2_ajustado),
            "R2_cv": r2,
            "RMSE_cv_escala_modelo": float(np.sqrt(np.mean(resid ** 2))),
            "MAE_cv": float(np.mean(np.abs(pred_orig - y_orig))),
            "error_relativo_mediano_cv": float(np.median(error_rel)),
        }

    def _tabla_coeficientes(self, x: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        """Coeficientes con error estándar, t y p-value (MCO clásico) e interpretación."""
        pre, reg = self.modelo_.steps[0][1], self.modelo_.steps[-1][1]
        nombres = list(pre.get_feature_names_out())
        xd = np.column_stack([np.ones(len(x)), pre.transform(x)])
        beta = np.concatenate([[reg.intercept_], reg.coef_])
        resid = y - xd @ beta
        gl = len(y) - xd.shape[1]
        sigma2 = resid @ resid / gl
        cov = sigma2 * np.linalg.pinv(xd.T @ xd)
        se = np.sqrt(np.diag(cov))
        t = beta / se
        p = 2 * stats.t.sf(np.abs(t), gl)

        bases = {}
        if self.esp.categoricas:
            ohe = pre.named_transformers_["cat"]
            bases = {c: cats[0] for c, cats in zip(self.esp.categoricas, ohe.categories_)}
        filas = []
        for nombre, b, s, ti, pi in zip(["(intercepto)", *nombres], beta, se, t, p):
            filas.append({"termino": nombre, "coeficiente": b, "error_estandar": s,
                          "t": ti, "p_value": pi,
                          "interpretacion": self._interpretar(nombre, b, bases)})
        return pd.DataFrame(filas)

    def _interpretar(self, nombre: str, b: float, bases: dict) -> str:
        y_log = self.esp.objetivo in self.esp.log
        if nombre == "(intercepto)":
            return "Valor base del modelo (sin interpretación directa)."
        for c, base in bases.items():
            if nombre.startswith(f"{c}_"):
                categoria = nombre[len(c) + 1:]
                efecto = (10 ** b - 1) * 100 if y_log else b
                unidad = "%" if y_log else ""
                return (f"{c} = {categoria} en lugar de {base}: "
                        f"{efecto:+.0f}{unidad} en {self.esp.objetivo}, con lo demás igual.")
        if nombre in self.esp.log and y_log:
            return (f"Al duplicar {nombre}, {self.esp.objetivo} cambia "
                    f"{(2 ** b - 1) * 100:+.0f} % (elasticidad = {b:.2f}).")
        if y_log:
            return (f"Por cada +{PASO_LINEAL} en {nombre}, {self.esp.objetivo} cambia "
                    f"{(10 ** (b * PASO_LINEAL) - 1) * 100:+.1f} %.")
        return f"Por cada +1 en {nombre}, {self.esp.objetivo} cambia {b:+.3g}."

    # --- Uso -----------------------------------------------------------------

    def predecir(self, datos: pd.DataFrame) -> pd.Series:
        """Predicción en unidades originales; NaN si falta algún predictor."""
        completos = datos[self._columnas()].notna().all(axis=1)
        pred = pd.Series(np.nan, index=datos.index)
        if completos.any():
            pred[completos] = self._de_escala(self.modelo_.predict(self._X(datos[completos])))
        return pred

    def extender(self, catalogo: pd.DataFrame) -> pd.DataFrame:
        """Agrega `<objetivo>_estimado` donde falta el dato y hay predictores.

        No toca la columna original: el valor medido y el estimado quedan separados,
        y `<objetivo>_fuente` dice si el dato es "medido" o "estimado".
        """
        obj = self.esp.objetivo
        res = catalogo.copy()
        de_familia = res["familia"] == self.esp.familia
        faltan = de_familia & res[obj].isna()
        pred = self.predecir(res[faltan])
        res[f"{obj}_estimado"] = np.nan
        res.loc[pred.index, f"{obj}_estimado"] = pred
        fuente = pd.Series(None, index=res.index, dtype="object")
        fuente[de_familia & res[obj].notna()] = "medido"
        fuente[res[f"{obj}_estimado"].notna()] = "estimado"
        res[f"{obj}_fuente"] = fuente
        return res

    def que_modificar(self, catalogo: pd.DataFrame, codigo: str, valor_deseado: float) -> pd.DataFrame:
        """Cuánto mover cada predictor para que el producto llegue a `valor_deseado`.

        Se calcula un predictor a la vez, con los demás fijos. Parte del valor medido
        del producto (o del estimado, si no tiene). También muestra el efecto estimado
        de cambiar de categoría (p. ej. de espesante).
        """
        prod = catalogo.loc[catalogo["codigo"] == codigo]
        if prod.empty:
            raise KeyError(f"No existe el producto {codigo!r}")
        if prod["familia"].iloc[0] != self.esp.familia:
            raise ValueError(f"{codigo} no es de la familia {self.esp.familia}")
        obj = self.esp.objetivo
        actual = prod[obj].iloc[0]
        origen = "medido"
        if pd.isna(actual):
            actual, origen = self.predecir(prod).iloc[0], "estimado"
        if pd.isna(actual):
            raise ValueError(f"{codigo} no tiene {obj} ni los predictores para estimarlo")

        delta = self._a_escala(valor_deseado) - self._a_escala(actual)  # cambio necesario (escala del modelo)
        coef = dict(zip(self.coeficientes_["termino"], self.coeficientes_["coeficiente"]))
        filas = []
        for c in self.esp.numericas:
            x = prod[c].iloc[0]
            b = coef[c]
            if pd.isna(x) or abs(b) < 1e-12:
                continue
            paso = delta / b
            nuevo = x * 10 ** paso if c in self.esp.log else x + paso
            bajo, alto = self.rangos_[c]
            filas.append({"tipo": "ajustar variable", "variable": c, "valor_actual": x,
                          "valor_necesario": nuevo, "cambio_pct": (nuevo / x - 1) * 100,
                          f"{obj}_resultante": valor_deseado,
                          "dentro_del_catalogo": bool(bajo <= nuevo <= alto)})
        for c in self.esp.categoricas:
            cat_actual = prod[c].iloc[0]
            b_actual = coef.get(f"{c}_{cat_actual}", 0.0)  # la categoría base vale 0
            ohe = self.modelo_.steps[0][1].named_transformers_["cat"]
            for cat in ohe.categories_[self.esp.categoricas.index(c)]:
                if cat == cat_actual:
                    continue
                cambio = coef.get(f"{c}_{cat}", 0.0) - b_actual
                resultante = self._de_escala(self._a_escala(actual) + cambio)
                filas.append({"tipo": "cambiar categoría", "variable": c, "valor_actual": cat_actual,
                              "valor_necesario": cat, "cambio_pct": None,
                              f"{obj}_resultante": float(resultante), "dentro_del_catalogo": True})
        tabla = pd.DataFrame(filas)
        tabla.attrs.update(codigo=codigo, actual=float(actual), origen=origen,
                           valor_deseado=valor_deseado)
        return tabla


def ajustar_todos(catalogo: pd.DataFrame) -> dict[str, ModeloRegresion]:
    """Ajusta todos los modelos de ESPECIFICACIONES."""
    return {n: ModeloRegresion(e).fit(catalogo) for n, e in ESPECIFICACIONES.items()}


def extender_catalogo(catalogo: pd.DataFrame, modelos: dict[str, ModeloRegresion]) -> pd.DataFrame:
    """Aplica `extender` de cada modelo sobre el mismo catálogo."""
    res = catalogo
    for m in modelos.values():
        res = m.extender(res)
    return res


def rellenar_estimados(catalogo: pd.DataFrame, modelos: dict[str, ModeloRegresion]) -> pd.DataFrame:
    """Catálogo con los huecos del objetivo de cada modelo rellenados con la estimación.

    A diferencia de `extender_catalogo`, escribe en la columna original (para que el
    recomendador la use) y marca `<objetivo>__tipo = "estimado"` en las filas rellenadas.
    """
    res = catalogo.copy()
    for m in modelos.values():
        obj = m.esp.objetivo
        est = m.extender(catalogo)[f"{obj}_estimado"]
        hueco = est.notna()
        res.loc[hueco, obj] = est[hueco]
        tipo = f"{obj}__tipo"
        if tipo not in res:
            res[tipo] = None
        res[tipo] = res[tipo].astype("object")
        res.loc[hueco, tipo] = "estimado"
    return res
