"""Carga del catálogo limpio para la app.

Orden de búsqueda:
1. `data/processed/productos_limpios.parquet` (ya descifrado).
2. `data/processed/productos_limpios.parquet.age` + llave age (`AGE_KEY_FILE` o `.age/key.txt`):
   se descifra en memoria con `age -d` (requiere `dvc pull` previo).
3. `data/raw/datos_grasas_Tec.csv`: se adapta a los nombres de la base cruda y se
   pasa por el mismo pipeline `limpiar()`.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from reto_multivariado.limpieza import RENOMBRES, limpiar

RAIZ = Path(__file__).resolve().parents[2]
PARQUET = RAIZ / "data" / "processed" / "productos_limpios.parquet"
CSV_GRASAS = RAIZ / "data" / "raw" / "datos_grasas_Tec.csv"

# Columna del CSV de grasas -> columna de la base cruda (DATOS_TEC.xlsx)
CSV_A_CRUDO = {
    "codigoGrasa": "CodigoProducto",
    "categoria": "Familia",
    "Aceite Base": "Aceite_Base",
    "Espesante": "Espesante",
    "Grado NLGI Consistencia": "Grado_NLGI_Consistencia",
    "Penetración de Cono a 25°C, 0.1mm": "Penetración_de_Cono_a_25°C_0.1mm",
    "Estabilidad Mecánica, %": "Estabilidad_Mecánica_%",
    "Viscosidad del Aceite Base a 40°C. cSt": "Viscosidad_del_Aceite_Base_a_40°C._cSt",
    "Punto de Gota, °C": "Punto_de_Gota_°C",
    "Resistencia al Lavado por Agua a 80°C, %": "Resistencia_al_Lavado_por_Agua_a_80°C_%",
    "Factor de Velocidad": "Factor_de_Velocidad",
    "Desgaste Cuatro Bolas, mm": "Desgaste_Cuatro_Bolas_mm",
    "Punto de Soldadura Cuatro Bolas, kgf": "Punto_de_Soldadura_Cuatro_Bolas_kgf",
    "Carga Timken Ok, lb": "Carga_Timken_Ok_lb",
    "Corrosión al Cobre": "Corrosión_al_Cobre",
    "Registro NSF": "Registro_NSF",
    "Temperatura de Servicio °C, min": "Temperatura_de_Servicio_°C_min",
    "Temperatura de Servicio °C, max": "Temperatura_de_Servicio_°C_max",
    "color": "Color",
}

# Texto descriptivo que no entra al modelo pero se muestra en la app
DESCRIPTIVAS = {"subtitulo": "subtitulo", "descripcion": "descripcion",
                "beneficios": "beneficios", "aplicaciones": "aplicaciones",
                "textura": "textura"}


def _arreglar_texto(x):
    """Corrige mojibake (UTF-8 leído como latin-1, p. ej. 'CafÃ©' -> 'Café')."""
    if not isinstance(x, str):
        return x
    try:
        return x.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return x


def _leer_csv(ruta: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(ruta, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(ruta, encoding="latin-1")
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(_arreglar_texto)
    return df


def desde_csv_grasas(ruta: Path = CSV_GRASAS) -> pd.DataFrame:
    """Adapta el CSV de grasas al formato crudo y lo limpia con el pipeline del proyecto."""
    df = _leer_csv(ruta)
    # Códigos repetidos (p. ej. Grasa_22 aparece 3 veces con distinto id): se vuelven únicos
    dup = df["codigoGrasa"].duplicated(keep=False)
    df.loc[dup, "codigoGrasa"] = df.loc[dup, "codigoGrasa"] + "-" + df.loc[dup, "idDatosGrasas"].astype(str)
    # Bentonitas/sílice no gotean: se registra como censurado por arriba del máximo del catálogo
    gota = "Punto de Gota, °C"
    df[gota] = df[gota].astype(str).str.strip().replace({"No Gotea": "> 304", "nan": None})
    crudo = df.rename(columns=CSV_A_CRUDO)
    for col in RENOMBRES:  # columnas de aceite que no existen en el CSV
        if col not in crudo.columns:
            crudo[col] = np.nan
    crudo["Registro_NSF"] = crudo["Registro_NSF"].where(crudo["Registro_NSF"].notna(), None)
    limpio = limpiar(crudo)
    extra = df[["codigoGrasa", *DESCRIPTIVAS]].rename(columns={"codigoGrasa": "codigo"})
    return limpio.merge(extra, on="codigo", how="left")


def _descifrar_age(ruta_age: Path) -> pd.DataFrame | None:
    llave = Path(os.environ.get("AGE_KEY_FILE", RAIZ / ".age" / "key.txt"))
    if not (ruta_age.exists() and llave.exists() and shutil.which("age")):
        return None
    salida = subprocess.run(["age", "-d", "-i", str(llave), str(ruta_age)],
                            capture_output=True, check=True)
    return pd.read_parquet(io.BytesIO(salida.stdout))


def cargar_catalogo() -> tuple[pd.DataFrame, str]:
    """Regresa (catálogo limpio, descripción de la fuente usada)."""
    if PARQUET.exists():
        return pd.read_parquet(PARQUET), f"{PARQUET.relative_to(RAIZ)}"
    try:
        df = _descifrar_age(PARQUET.with_name(PARQUET.name + ".age"))
    except subprocess.CalledProcessError:
        df = None
    if df is not None:
        return df, "productos_limpios.parquet.age (descifrado con age)"
    if CSV_GRASAS.exists():
        return desde_csv_grasas(), f"{CSV_GRASAS.relative_to(RAIZ)} (limpiado con limpiar())"
    raise FileNotFoundError("No se encontró ningún catálogo: corre `dvc pull` y "
                            "`scripts/dvc_decrypt.sh`, o coloca data/raw/datos_grasas_Tec.csv")
