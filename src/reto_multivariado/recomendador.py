"""Recomendador de lubricantes por similitud de fichas técnicas.

Dos métodos con la misma interfaz:

- `RecomendadorGower`: método principal. Distancia de Gower calculada solo sobre
  las variables que el empleado llenó.
- `RecomendadorBaseline`: método de referencia, con lo visto en clase. Imputa con
  la mediana, aplica one-hot, z-score y PCA, y mide la similitud con
  `cosine_similarity` o `euclidean_distances` de sklearn.

Uso:
    rec = RecomendadorGower().fit(catalogo_limpio)
    rec.recomendar({"familia": "grasa", "requiere_nsf": False,
                    "penetracion_cono_25c": 280, "temp_servicio_max_c": 180}, k=10)

Para la app (Gower):
    rec.opciones("grasa")     → valores para los menús desplegables de aceite base y espesante
    rec.avisos(consulta)      → advertencias (p. ej. temperatura arriba del tope)
    rec.comparar(consulta, c) → tabla de diferencias por variable con un producto

Las decisiones de diseño están en DECISIONES.md (secciones "Distancia" y
"Recomendador: baseline vs. Gower").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.preprocessing import StandardScaler

# --- Variables que entran en la distancia ------------------------------------

NUMERICAS_COMUNES = ["desgaste_4bolas_mm", "soldadura_4bolas_kgf", "carga_timken_lb",
                     "temp_servicio_min_c", "temp_servicio_max_c"]

VARIABLES = {
    "aceite": {
        "categoricas": ["aceite_base"],
        "numericas": ["visc_40c_cst", "visc_100c_cst", "indice_viscosidad",
                      "punto_flama_c", "punto_congelamiento_c", *NUMERICAS_COMUNES],
        "binarias": ["corrosion_1b"],
    },
    "grasa": {
        "categoricas": ["aceite_base", "espesante"],
        "numericas": ["penetracion_cono_25c", "estabilidad_mecanica_pct",
                      "visc_aceite_base_40c_cst", "punto_gota_c", "lavado_agua_80c_pct",
                      "factor_velocidad", *NUMERICAS_COMUNES],
        "binarias": ["corrosion_1b"],
    },
}

# Variables muy sesgadas: se comparan en escala logarítmica (base 10)
COLS_LOG = ["visc_40c_cst", "visc_100c_cst", "visc_aceite_base_40c_cst", "factor_velocidad"]

# Las bentonitas (~1200 °C) inflarían el p99: el tope es el máximo de los productos ≤ 400 °C
COL_TEMP_MAX = "temp_servicio_max_c"
LIMITE_TEMP_MAX = 400

# Se muestran en la app, pero no entran en la distancia
INFORMATIVAS = ["grado_iso_vg", "grado_nlgi", "peso_especifico", "color"]

FAMILIAS = tuple(VARIABLES)
PERCENTILES = (0.01, 0.99)


def variables_de(familia: str) -> list[str]:
    """Todas las variables de distancia de una familia, en orden."""
    v = VARIABLES[familia]
    return [*v["categoricas"], *v["numericas"], *v["binarias"]]


# --- Consulta y filtro duro --------------------------------------------------

def leer_consulta(consulta: dict) -> tuple[str, bool, dict]:
    """Valida la ficha capturada y regresa (familia, requiere_nsf, valores llenados).

    Los valores vacíos (None/NaN) se descartan: para Gower "no llenado" no es un dato.
    Falla si hay llaves desconocidas, para atrapar errores de dedo en los nombres.
    """
    consulta = dict(consulta)
    familia = str(consulta.pop("familia", "")).strip().lower()
    if familia not in FAMILIAS:
        raise ValueError(f"'familia' debe ser una de {FAMILIAS}, no {familia!r}")
    requiere_nsf = bool(consulta.pop("requiere_nsf", False))

    permitidas = set(variables_de(familia))
    desconocidas = sorted(set(consulta) - permitidas)
    if desconocidas:
        raise ValueError(f"Variables no válidas para {familia}: {desconocidas}. "
                         f"Permitidas: {variables_de(familia)}")

    valores = {}
    for var, val in consulta.items():
        if val is None or (not isinstance(val, str) and pd.isna(val)):
            continue
        if var in VARIABLES[familia]["categoricas"]:
            valores[var] = str(val).strip().lower()
        else:
            valores[var] = float(val)
    if not valores:
        raise ValueError("La consulta no tiene ninguna variable llenada.")
    return familia, requiere_nsf, valores


def _utilizables(valores: dict) -> dict:
    """Quita valores que no se pueden comparar (≤ 0 en variables con log). `avisos` los reporta."""
    utiles = {c: v for c, v in valores.items() if not (c in COLS_LOG and v <= 0)}
    if not utiles:
        raise ValueError("La consulta no tiene ninguna variable utilizable.")
    return utiles


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 10_000 else f"{x:.4g}"


def filtrar_catalogo(catalogo: pd.DataFrame, familia: str, requiere_nsf: bool) -> pd.Series:
    """Máscara del filtro duro: misma familia y, si se pide NSF, solo productos con NSF."""
    mascara = catalogo["familia"] == familia
    if requiere_nsf:
        mascara &= catalogo["nsf"]
    return mascara


# --- Escalado de numéricas ----------------------------------------------------

class Escalador:
    """log (si aplica) → rango [p1, p99] → escala 0–1 con recorte.

    El recorte solo afecta el cálculo de la distancia: los datos originales no se tocan.
    """

    def fit(self, datos: pd.DataFrame, columnas: list[str]) -> Escalador:
        self.columnas = list(columnas)
        t = self._log(datos[self.columnas])
        self.bajo_ = t.quantile(PERCENTILES[0])
        self.alto_ = t.quantile(PERCENTILES[1])
        if COL_TEMP_MAX in self.columnas:
            temp = datos[COL_TEMP_MAX]
            self.alto_[COL_TEMP_MAX] = temp[temp <= LIMITE_TEMP_MAX].max()
        rango = self.alto_ - self.bajo_
        self.rango_ = rango.where(rango > 0, 1.0)  # variable constante: evita dividir entre 0
        return self

    def _log(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x.astype(float).copy()
        for c in self.columnas:
            if c in COLS_LOG:
                x[c] = np.log10(x[c].where(x[c] > 0))
        return x

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        t = self._log(x[self.columnas])
        return ((t - self.bajo_) / self.rango_).clip(0, 1)


# --- Método principal: Gower --------------------------------------------------

class RecomendadorGower:
    """Distancia de Gower sobre las variables que llenó el empleado, pesos iguales.

    Por variable j:  numérica/binaria → |s_q - s_p| con s en [0, 1]
                     categórica       → 0 si coinciden, 1 si no
    Distancia = promedio de las variables que están llenas en la consulta Y en el producto.
    """

    def fit(self, catalogo: pd.DataFrame) -> RecomendadorGower:
        self.catalogo_ = catalogo.reset_index(drop=True)
        self.escaladores_ = {}
        self.escalados_ = {}
        for fam in FAMILIAS:
            datos_fam = self.catalogo_[self.catalogo_["familia"] == fam]
            esc = Escalador().fit(datos_fam, VARIABLES[fam]["numericas"])
            self.escaladores_[fam] = esc
            self.escalados_[fam] = esc.transform(datos_fam)  # índice = filas del catálogo
        return self

    def _diferencias(self, familia: str, valores: dict, idx: pd.Index) -> pd.DataFrame:
        """Matriz productos × variables con la diferencia de cada variable (NaN = no comparable)."""
        v = VARIABLES[familia]
        cols = {}
        num = [c for c in v["numericas"] if c in valores]
        if num:
            s_q = self.escaladores_[familia].transform(pd.DataFrame([valores]).reindex(columns=v["numericas"]))
            s_p = self.escalados_[familia].loc[idx]
            for c in num:
                cols[c] = (s_p[c] - s_q[c].iloc[0]).abs()
        for c in v["categoricas"]:
            if c in valores:
                prod = self.catalogo_.loc[idx, c]
                cols[c] = (prod != valores[c]).astype(float).where(prod.notna())
        for c in v["binarias"]:
            if c in valores:
                cols[c] = (self.catalogo_.loc[idx, c] - valores[c]).abs()
        orden = [c for c in variables_de(familia) if c in cols]
        return pd.DataFrame(cols, index=idx)[orden]

    def recomendar(self, consulta: dict, k: int | None = 10) -> pd.DataFrame:
        """Top-k más cercanos. `k=None` regresa el ranking completo (se usa en la evaluación)."""
        familia, requiere_nsf, valores = leer_consulta(consulta)
        valores = _utilizables(valores)
        idx = self.catalogo_.index[filtrar_catalogo(self.catalogo_, familia, requiere_nsf)]
        dif = self._diferencias(familia, valores, idx)

        comparadas = dif.notna().sum(axis=1)
        distancia = dif.sum(axis=1, min_count=1) / comparadas.replace(0, np.nan)
        res = pd.DataFrame({
            "codigo": self.catalogo_.loc[idx, "codigo"],
            "distancia": distancia,
            "comparadas": comparadas,
            "llenadas": len(valores),
        })
        res["cobertura"] = res["comparadas"].astype(str) + " de " + res["llenadas"].astype(str)
        res["cobertura_pct"] = res["comparadas"] / res["llenadas"]  # para resaltar coberturas bajas en la app
        # Sin variables en común → distancia NaN → al final. Empates: gana más cobertura.
        res = res.sort_values(["distancia", "comparadas"], ascending=[True, False],
                              na_position="last", kind="mergesort").reset_index(drop=True)
        res.index += 1
        res.index.name = "posicion"
        return res if k is None else res.head(k)

    def opciones(self, familia: str) -> dict[str, list[str]]:
        """Valores válidos de cada categórica de la familia, para los menús desplegables de la app.

        Así el empleado elige en lugar de escribir, y no hay errores como "poli-urea".
        """
        familia = familia.strip().lower()
        datos = self.catalogo_[self.catalogo_["familia"] == familia]
        return {c: sorted(datos[c].dropna().unique()) for c in VARIABLES[familia]["categoricas"]}

    def avisos(self, consulta: dict) -> list[str]:
        """Advertencias sobre la ficha para mostrar en la app antes de recomendar.

        - Temperatura máxima arriba del tope (≈ 220 °C en grasas): todo lo que esté arriba
          se compara como si valiera el tope, así que la temperatura deja de distinguir.
        - Cualquier numérica fuera del rango p1–p99 del catálogo (se recorta).
        - Valores no positivos en variables con log.
        - Categorías que no existen en el catálogo (contarían como "no coincide" con todos).
        """
        familia, _, valores = leer_consulta(consulta)
        esc = self.escaladores_[familia]
        avisos = []
        for c in VARIABLES[familia]["numericas"]:
            if c not in valores:
                continue
            v = valores[c]
            usa_log = c in COLS_LOG
            if usa_log and v <= 0:
                avisos.append(f"{c} = {v:g}: debe ser mayor que 0 (se compara en escala log). "
                              "Esta variable no se usará.")
                continue
            t = np.log10(v) if usa_log else v
            bajo = 10 ** esc.bajo_[c] if usa_log else esc.bajo_[c]
            alto = 10 ** esc.alto_[c] if usa_log else esc.alto_[c]
            if c == COL_TEMP_MAX and t > esc.alto_[c]:
                avisos.append(f"Temperatura máxima de {v:g} °C: supera el tope de comparación "
                              f"({alto:g} °C). Todos los productos por encima del tope se ven "
                              "iguales en esta variable; revisa la temperatura en la ficha de cada uno.")
            elif t > esc.alto_[c]:
                avisos.append(f"{c} = {_fmt(v)}: está arriba del rango usual del catálogo "
                              f"(hasta {_fmt(alto)}); se compara como si fuera {_fmt(alto)}.")
            elif t < esc.bajo_[c]:
                avisos.append(f"{c} = {_fmt(v)}: está abajo del rango usual del catálogo "
                              f"(desde {_fmt(bajo)}); se compara como si fuera {_fmt(bajo)}.")
        for c, validas in self.opciones(familia).items():
            if c in valores and valores[c] not in validas:
                avisos.append(f"{c} = {valores[c]!r} no existe en el catálogo de {familia}; "
                              f"contará como diferente en todos los productos. Opciones: {validas}")
        return avisos

    def comparar(self, consulta: dict, codigo: str) -> pd.DataFrame:
        """Tabla de diferencias por variable entre la ficha y un producto (para la app).

        Los censurados se muestran como '> x' / '< x' y los rangos con '≈'.
        """
        familia, _, valores = leer_consulta(consulta)
        valores = _utilizables(valores)
        fila = self.catalogo_.index[self.catalogo_["codigo"] == codigo]
        if len(fila) == 0:
            raise KeyError(f"No existe el producto {codigo!r}")
        i = fila[0]
        aporte = self._diferencias(familia, valores, fila).iloc[0]
        prod = self.catalogo_.loc[i]
        filas = []
        for var in variables_de(familia):
            pedido = valores.get(var)
            valor = prod[var]
            if var in VARIABLES[familia]["categoricas"]:
                dif = None if pedido is None or pd.isna(valor) else ("coincide" if valor == pedido else "no coincide")
            else:
                dif = None if pedido is None or pd.isna(valor) else valor - pedido
            filas.append({"variable": var, "pedido": pedido,
                          "producto": _mostrar(valor, prod.get(f"{var}__tipo")),
                          "diferencia": dif, "aporte_distancia": aporte.get(var, np.nan)})
        return pd.DataFrame(filas)


def _mostrar(valor, tipo) -> str | None:
    if valor is None or (not isinstance(valor, str) and pd.isna(valor)):
        return None
    if isinstance(valor, str):
        return valor
    texto = f"{valor:g}"
    return {"mayor": f"> {texto}", "menor": f"< {texto}", "rango": f"≈ {texto}",
            "estimado": f"~ {texto}"}.get(tipo, texto)


# --- Método de referencia: baseline PCA ---------------------------------------

class RecomendadorBaseline:
    """Método de referencia, con las herramientas de sklearn vistas en clase.

    1. Mismas transformaciones que Gower (log, recorte p1–p99, tope de temperatura),
       para que la comparación sea justa.
    2. `SimpleImputer(strategy="median")`: rellena faltantes con la mediana de la familia.
    3. `StandardScaler`: z-score de las numéricas.
    4. One-hot de las categóricas con pesos por propiedad: cada numérica estandarizada
       tiene varianza 1; el bloque one-hot se multiplica por 1/sqrt(Σ p(1-p)) para que su
       varianza total también sea 1, en lugar de crecer con el número de categorías.
    5. `PCA` con el 90 % de la varianza.
    6. Similitud entre la ficha q y cada producto p_i en el espacio PCA:
       - "coseno": `cosine_similarity` → similitud = q·p_i / (‖q‖‖p_i‖); se recomienda
         el arg máx (mayor similitud primero).
       - "euclidiana": `euclidean_distances` → ‖q − p_i‖; menor distancia primero.
    """

    def __init__(self, metrica: str = "coseno", varianza: float = 0.90):
        if metrica not in ("coseno", "euclidiana"):
            raise ValueError("metrica debe ser 'coseno' o 'euclidiana'")
        self.metrica = metrica
        self.varianza = varianza

    def fit(self, catalogo: pd.DataFrame) -> RecomendadorBaseline:
        self.catalogo_ = catalogo.reset_index(drop=True)
        self.modelos_ = {}
        for fam in FAMILIAS:
            datos_fam = self.catalogo_[self.catalogo_["familia"] == fam]
            v = VARIABLES[fam]
            esc = Escalador().fit(datos_fam, v["numericas"])
            num = self._numericas(esc, v, datos_fam)
            imputador = SimpleImputer(strategy="median", keep_empty_features=True).fit(num)
            escalador_z = StandardScaler().fit(imputador.transform(num))

            categorias, pesos, frecuencias = {}, {}, {}
            for c in v["categoricas"]:
                frec = datos_fam[c].value_counts(normalize=True).sort_index()
                categorias[c] = list(frec.index)
                frecuencias[c] = frec.to_numpy()
                pesos[c] = 1.0 / np.sqrt((frec * (1 - frec)).sum())

            modelo = dict(esc=esc, imputador=imputador, escalador_z=escalador_z,
                          categorias=categorias, pesos=pesos, frecuencias=frecuencias)
            x = self._vectorizar(modelo, fam, datos_fam)
            modelo["pca"] = PCA(n_components=self.varianza, svd_solver="full").fit(x)
            modelo["z"] = pd.DataFrame(modelo["pca"].transform(x), index=datos_fam.index)
            self.modelos_[fam] = modelo
        return self

    @staticmethod
    def _numericas(esc: Escalador, v: dict, datos: pd.DataFrame) -> pd.DataFrame:
        """Numéricas transformadas (log, recorte) + binarias, aún con faltantes."""
        return pd.concat([esc.transform(datos), datos[v["binarias"]].astype(float)], axis=1)

    def _vectorizar(self, m: dict, familia: str, datos: pd.DataFrame) -> np.ndarray:
        v = VARIABLES[familia]
        datos = datos.reindex(columns=variables_de(familia))
        num = self._numericas(m["esc"], v, datos)
        bloques = [m["escalador_z"].transform(m["imputador"].transform(num))]
        for c in v["categoricas"]:
            oh = np.array([[float(val == cat) for cat in m["categorias"][c]] for val in datos[c]])
            faltan = datos[c].isna().to_numpy()
            oh[faltan] = m["frecuencias"][c]  # sin dato: el "centro" del bloque (equivale a imputar)
            bloques.append(oh * m["pesos"][c])
        return np.hstack(bloques)

    def recomendar(self, consulta: dict, k: int | None = 10) -> pd.DataFrame:
        """Top-k. Columnas: codigo, similitud (solo coseno) y distancia.

        `distancia` siempre es "menor = más parecido" (1 − similitud en coseno), para que
        la evaluación trate igual a todos los métodos.
        """
        familia, requiere_nsf, valores = leer_consulta(consulta)
        valores = _utilizables(valores)
        m = self.modelos_[familia]
        q = m["pca"].transform(self._vectorizar(m, familia, pd.DataFrame([valores])))
        idx = self.catalogo_.index[filtrar_catalogo(self.catalogo_, familia, requiere_nsf)]
        P = m["z"].loc[idx].to_numpy()

        res = pd.DataFrame({"codigo": self.catalogo_.loc[idx, "codigo"].to_numpy()})
        if self.metrica == "coseno":
            res["similitud"] = cosine_similarity(q, P)[0]
            res["distancia"] = 1 - res["similitud"]
            res = res.sort_values("similitud", ascending=False, kind="mergesort")
        else:
            res["distancia"] = euclidean_distances(q, P)[0]
            res = res.sort_values("distancia", kind="mergesort")
        res = res.reset_index(drop=True)
        res.index += 1
        res.index.name = "posicion"
        return res if k is None else res.head(k)

    def n_componentes(self) -> dict:
        """Componentes que retuvo el PCA por familia (para reportar)."""
        return {fam: m["pca"].n_components_ for fam, m in self.modelos_.items()}
