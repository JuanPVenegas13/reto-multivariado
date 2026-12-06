"""Pruebas del modelo de regresión con datos inventados (sin datos reales)."""
import numpy as np
import pandas as pd
import pytest

from reto_multivariado.regresion import (
    Especificacion,
    ModeloRegresion,
    rellenar_estimados,
)


@pytest.fixture
def catalogo():
    """Grasas sintéticas donde log10(y) = 7 - 0.5·log10(visc) + 0.2·[espesante = b] + ruido."""
    rng = np.random.default_rng(0)
    n = 120
    visc = 10 ** rng.uniform(1.5, 3.2, n)
    esp = rng.choice(["a", "b"], n)
    y = 10 ** (7 - 0.5 * np.log10(visc) + 0.2 * (esp == "b") + rng.normal(0, 0.02, n))
    df = pd.DataFrame({"codigo": [f"P{i}" for i in range(n)], "familia": "grasa",
                       "visc": visc, "espesante": esp, "y": y,
                       "y__tipo": "exacto", "visc__tipo": "exacto"})
    df.loc[:9, "y"] = np.nan          # 10 sin objetivo → se pueden estimar
    df.loc[10, "y__tipo"] = "mayor"   # censurado → no entra al entrenamiento
    return df


@pytest.fixture
def esp():
    return Especificacion(nombre="y", familia="grasa", objetivo="y", numericas=["visc"],
                          categoricas=["espesante"], log=["y", "visc"])


def test_recupera_coeficientes_y_buen_ajuste(catalogo, esp):
    m = ModeloRegresion(esp).fit(catalogo)
    coef = m.coeficientes_.set_index("termino")["coeficiente"]
    assert coef["visc"] == pytest.approx(-0.5, abs=0.02)
    assert coef["espesante_b"] == pytest.approx(0.2, abs=0.02)
    assert m.metricas_["R2_cv"] > 0.95
    assert m.coeficientes_.set_index("termino").loc["visc", "p_value"] < 0.001


def test_excluye_faltantes_y_censurados(catalogo, esp):
    m = ModeloRegresion(esp).fit(catalogo)
    assert m.metricas_["n"] == len(catalogo) - 10 - 1


def test_r2_ajustado_penaliza_regresores(catalogo, esp):
    m = ModeloRegresion(esp).fit(catalogo)
    met = m.metricas_
    n, p = met["n"], met["p"]
    assert p == 2                                           # visc + espesante_b
    assert met["R2_ajustado"] == pytest.approx(1 - (1 - met["R2"]) * (n - 1) / (n - p - 1))
    assert met["R2_ajustado"] < met["R2"]
    # Un predictor de puro ruido sube (o deja igual) el R², pero el ajustado no debe premiarlo
    rng = np.random.default_rng(1)
    con_ruido = catalogo.assign(ruido=rng.normal(size=len(catalogo)))
    esp_ruido = Especificacion(nombre="y", familia="grasa", objetivo="y",
                               numericas=["visc", "ruido"], categoricas=["espesante"],
                               log=["y", "visc"])
    m2 = ModeloRegresion(esp_ruido).fit(con_ruido)
    assert m2.metricas_["p"] == 3
    assert m2.metricas_["R2"] >= met["R2"]
    assert (m2.metricas_["R2"] - m2.metricas_["R2_ajustado"]) > (met["R2"] - met["R2_ajustado"])


def test_extender_no_toca_el_original(catalogo, esp):
    m = ModeloRegresion(esp).fit(catalogo)
    ext = m.extender(catalogo)
    assert ext["y"].isna().sum() == 10                      # el original sigue vacío
    assert ext["y_estimado"].notna().sum() == 10
    assert set(ext["y_fuente"].dropna()) == {"medido", "estimado"}


def test_que_modificar_llega_al_valor_deseado(catalogo, esp):
    m = ModeloRegresion(esp).fit(catalogo)
    prod = catalogo.dropna(subset=["y"]).iloc[5]
    deseado = prod["y"] * 1.3
    tabla = m.que_modificar(catalogo, prod["codigo"], deseado)
    ajuste = tabla[tabla["tipo"] == "ajustar variable"].iloc[0]
    # Con el nuevo valor de visc (y lo demás igual), el modelo debe dar exactamente el cambio pedido
    nuevo = catalogo[catalogo["codigo"] == prod["codigo"]].assign(visc=ajuste["valor_necesario"])
    antes = m.predecir(catalogo[catalogo["codigo"] == prod["codigo"]]).iloc[0]
    despues = m.predecir(nuevo).iloc[0]
    assert despues / antes == pytest.approx(1.3, rel=1e-6)
    assert ajuste["valor_necesario"] < prod["visc"]         # coeficiente negativo → hay que bajar visc
    assert (tabla["tipo"] == "cambiar categoría").sum() == 1


def test_rellenar_estimados_marca_el_tipo(catalogo, esp):
    m = ModeloRegresion(esp).fit(catalogo)
    lleno = rellenar_estimados(catalogo, {"y": m})
    assert lleno["y"].notna().all()
    assert (lleno["y__tipo"] == "estimado").sum() == 10
    assert catalogo["y"].isna().sum() == 10                 # no modifica la entrada
    pd.testing.assert_series_equal(lleno.loc[10:, "y"], catalogo.loc[10:, "y"])
