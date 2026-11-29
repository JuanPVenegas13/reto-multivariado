"""Pruebas del recomendador y la evaluación con un catálogo inventado (sin datos reales)."""
import numpy as np
import pandas as pd
import pytest

from reto_multivariado.evaluacion import generar_consultas, posicion_objetivo, resumir, evaluar
from reto_multivariado.recomendador import (RecomendadorBaseline, RecomendadorGower,
                                            leer_consulta, variables_de)


@pytest.fixture
def catalogo():
    rng = np.random.default_rng(0)
    n = 40
    filas = []
    for i in range(n):
        grasa = i % 2 == 0
        fila = {"codigo": f"P{i}", "familia": "grasa" if grasa else "aceite",
                "aceite_base": ["mineral", "pao", "ester"][i % 3],
                "espesante": ["poliurea", "complejo de litio"][i % 4 // 2] if grasa else np.nan,
                "nsf": i % 5 == 0, "corrosion_1b": float(i % 3 == 0) if i % 4 else np.nan}
        for v in variables_de(fila["familia"]):
            if v not in fila:
                fila[v] = float(rng.uniform(1, 1000))
        fila["temp_servicio_max_c"] = 1200.0 if i == 0 else float(rng.uniform(100, 250))
        filas.append(fila)
    df = pd.DataFrame(filas)
    df.loc[3, "visc_40c_cst"] = np.nan  # un faltante
    return df


def test_consulta_valida_rechaza_llaves_desconocidas():
    with pytest.raises(ValueError, match="no válidas"):
        leer_consulta({"familia": "grasa", "visc_40c_cst": 100})  # es de aceite


def test_consulta_ignora_vacios_y_normaliza_texto():
    fam, nsf, val = leer_consulta({"familia": " Grasa ", "aceite_base": " PAO ",
                                   "punto_gota_c": None})
    assert (fam, nsf, val) == ("grasa", False, {"aceite_base": "pao"})


@pytest.mark.parametrize("metodo", [RecomendadorGower(), RecomendadorBaseline("coseno"),
                                    RecomendadorBaseline("euclidiana")])
def test_filtro_duro(catalogo, metodo):
    metodo.fit(catalogo)
    res = metodo.recomendar({"familia": "grasa", "requiere_nsf": True, "aceite_base": "pao"}, k=None)
    filtrados = catalogo[(catalogo.familia == "grasa") & catalogo.nsf]
    assert set(res.codigo) == set(filtrados.codigo)


def test_gower_producto_exacto_queda_primero(catalogo):
    rec = RecomendadorGower().fit(catalogo)
    prod = catalogo.iloc[4]
    consulta = {"familia": prod.familia, **{v: prod[v] for v in variables_de(prod.familia)}}
    res = rec.recomendar(consulta, k=3)
    assert res.iloc[0].codigo == prod.codigo
    assert res.iloc[0].distancia == pytest.approx(0)


def test_gower_solo_usa_variables_llenadas(catalogo):
    rec = RecomendadorGower().fit(catalogo)
    res = rec.recomendar({"familia": "aceite", "aceite_base": "mineral"}, k=None)
    assert set(res.distancia.unique()) <= {0.0, 1.0}
    assert (res.comparadas == 1).all()


def test_gower_distancia_entre_0_y_1(catalogo):
    rec = RecomendadorGower().fit(catalogo)
    res = rec.recomendar({"familia": "grasa", "punto_gota_c": 5000, "temp_servicio_max_c": -50}, k=None)
    assert res.distancia.between(0, 1).all()


def test_tope_de_temperatura_ignora_bentonitas(catalogo):
    rec = RecomendadorGower().fit(catalogo)
    tope = rec.escaladores_["grasa"].alto_["temp_servicio_max_c"]
    assert tope <= 400


def test_comparar_muestra_censurados(catalogo):
    catalogo = catalogo.assign(punto_gota_c__tipo="exacto")
    catalogo.loc[0, "punto_gota_c__tipo"] = "mayor"
    rec = RecomendadorGower().fit(catalogo)
    tabla = rec.comparar({"familia": "grasa", "punto_gota_c": 200}, "P0")
    fila = tabla.set_index("variable").loc["punto_gota_c"]
    assert fila.producto.startswith("> ")


def test_posicion_empates_pesimista():
    ranking = pd.DataFrame({"codigo": ["A", "B", "C"], "distancia": [0.1, 0.1, 0.5]})
    assert posicion_objetivo(ranking, "A") == 2
    assert posicion_objetivo(ranking, "C") == 3


def test_consultas_reproducibles_y_con_minimo(catalogo):
    a = generar_consultas(catalogo, repeticiones=2, semilla=7)
    b = generar_consultas(catalogo, repeticiones=2, semilla=7)
    assert [c["consulta"] for c in a] == [c["consulta"] for c in b]
    assert all(c["n_visibles"] >= min(2, c["n_disponibles"]) for c in a)


def test_evaluacion_completa(catalogo):
    metodos = {"gower": RecomendadorGower().fit(catalogo),
               "pca_coseno": RecomendadorBaseline("coseno").fit(catalogo)}
    detalle = evaluar(metodos, generar_consultas(catalogo, repeticiones=1))
    res = resumir(detalle)
    assert {"gower", "pca_coseno", "azar (referencia)"} <= set(res.index)
    assert res["hit@10"].between(0, 1).all()


def test_opciones_para_menus(catalogo):
    rec = RecomendadorGower().fit(catalogo)
    op = rec.opciones("grasa")
    assert set(op) == {"aceite_base", "espesante"}
    assert op["espesante"] == ["complejo de litio", "poliurea"]
    assert set(rec.opciones("aceite")) == {"aceite_base"}


def test_avisos_temperatura_y_categoria(catalogo):
    rec = RecomendadorGower().fit(catalogo)
    tope = rec.escaladores_["grasa"].alto_["temp_servicio_max_c"]
    avisos = rec.avisos({"familia": "grasa", "temp_servicio_max_c": tope + 50,
                         "espesante": "poli-urea"})
    assert any("Temperatura máxima" in a for a in avisos)
    assert any("no existe en el catálogo" in a for a in avisos)
    assert rec.avisos({"familia": "grasa", "temp_servicio_max_c": tope - 1}) == []


def test_valor_no_positivo_en_log_no_cuenta_en_cobertura(catalogo):
    rec = RecomendadorGower().fit(catalogo)
    consulta = {"familia": "aceite", "visc_40c_cst": 0, "aceite_base": "pao"}
    assert any("mayor que 0" in a for a in rec.avisos(consulta))
    res = rec.recomendar(consulta, k=None)
    assert (res.llenadas == 1).all()
    assert res.cobertura_pct.between(0, 1).all()
