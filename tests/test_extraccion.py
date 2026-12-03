"""Pruebas de la extracción de fichas (sin API) y del cargador de catálogo."""
import pytest

from reto_multivariado.extraccion import (
    _esquema,
    a_consulta,
    extraer_local,
    normalizar,
    normalizar_categoria,
)

OPCIONES = {"aceite_base": ["mineral", "mineral usp", "semi-sintetico"],
            "espesante": ["complejo de litio", "complejo sulfonato de calcio", "bentonita"]}

FICHA = """GRASA DE SULFONATO DE CALCIO
Por su elevado punto de gota puede trabajar a temperaturas de -20 a +180ºC.
Penetración a 25°C ASTM D-217 320 285 mm x 10-1
Punto de gota ASTM D-566 > 300 > 300 °C
Viscosidad del aceite base a 40ºC ASTM D-445 460 460 mm2/s
Huella antidesgaste, 4 bolas ASTM D-2266 0,31 0,31 mm
Carga de soldadura – Ensayo 4 bolas ASTM D-2596 620 620 Kg
Corrosión cobre 24h a 100ºC ASTM D-4048 1a 1a -
"""


def test_extraccion_local_ignora_condiciones_y_normas():
    p = extraer_local(FICHA, OPCIONES)[0]
    assert p["penetracion_cono_25c"] == 320
    assert p["punto_gota_c"] == 300  # fila de tabla, no el "180 ºC" del texto
    assert p["visc_aceite_base_40c_cst"] == 460
    assert p["desgaste_4bolas_mm"] == 0.31
    assert p["soldadura_4bolas_kgf"] == 620
    assert (p["temp_servicio_min_c"], p["temp_servicio_max_c"]) == (-20, 180)
    assert p["espesante"] == "complejo sulfonato de calcio"
    assert p["corrosion_1b"] == 0.0


@pytest.mark.parametrize("texto,var,esperado", [
    ("Lithium complex", "espesante", "complejo de litio"),
    ("Calcium Sulfonate Complex", "espesante", "complejo sulfonato de calcio"),
    ("Organo-clay", "espesante", "bentonita"),
    ("White mineral oil (USP)", "aceite_base", "mineral usp"),
    ("Mineral", "aceite_base", "mineral"),
])
def test_normalizar_categoria(texto, var, esperado):
    assert normalizar_categoria(texto, var, OPCIONES[var]) == esperado


def test_sinonimo_cae_a_opcion_existente():
    catalogo = {"aceite_base": ["mineral", "pao"], "espesante": ["poliurea", "complejo de litio"]}
    assert normalizar_categoria("Highly refined mineral oil", "aceite_base", catalogo["aceite_base"]) == "mineral"
    assert normalizar_categoria("Polyurea", "espesante", catalogo["espesante"]) == "poliurea"
    assert normalizar_categoria("PAO synthetic", "aceite_base", catalogo["aceite_base"]) == "pao"


def test_salida_tipo_claude_se_vuelve_consulta_valida():
    crudo = {"nombre": "X", "familia": "grasa", "aceite_base": "Mineral", "espesante": "lithium complex",
             "grado_nlgi": 2, "corrosion_cobre": "1b", "requiere_nsf": False,
             "punto_gota_c": 260, "visc_40c_cst": None, "notas": None}
    consulta = a_consulta(normalizar(crudo, OPCIONES, fuente="Claude"))
    assert consulta == {"familia": "grasa", "requiere_nsf": False, "aceite_base": "mineral",
                        "espesante": "complejo de litio", "punto_gota_c": 260.0, "corrosion_1b": 1.0}


def test_esquema_estricto():
    item = _esquema()["properties"]["productos"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])
