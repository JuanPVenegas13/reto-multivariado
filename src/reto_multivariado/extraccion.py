"""Extracción de fichas técnicas (PDF) a consultas del recomendador.

Mismo flujo que el agente legal (PDF → texto → Claude → JSON validado), adaptado
para devolver las variables de `recomendador.VARIABLES`:

- `extraer_con_claude(pdf_bytes, opciones)`: envía el PDF completo a Claude (lee
  también tablas e imágenes) y pide un JSON con esquema estricto.
- `extraer_local(texto, opciones)`: respaldo sin API, con expresiones regulares.

Ambos regresan una lista de `dict` (una por grado/variante de la ficha) con las
llaves del recomendador más `nombre` y `notas`. `a_consulta(prod)` la convierte
en la consulta que recibe `RecomendadorGower.recomendar`.
"""
from __future__ import annotations

import base64
import difflib
import io
import json
import re
import unicodedata

from reto_multivariado.recomendador import VARIABLES, variables_de

MODELO_CLAUDE = "claude-opus-5-5"

# --- Esquema de salida -----------------------------------------------------------

NUMERICAS = sorted({c for v in VARIABLES.values() for c in v["numericas"]})
CATEGORICAS = ["aceite_base", "espesante"]
INFORMATIVAS = ["grado_nlgi", "grado_iso_vg"]

DESCRIPCION_CAMPOS = {
    "penetracion_cono_25c": "Penetración de cono trabajada (60 golpes) a 25 °C, en 0.1 mm",
    "estabilidad_mecanica_pct": "Estabilidad mecánica / al rodillo, cambio en %",
    "visc_aceite_base_40c_cst": "Viscosidad del aceite base a 40 °C, cSt (ISO VG 100 → 100)",
    "punto_gota_c": "Punto de gota, °C",
    "lavado_agua_80c_pct": "Lavado por agua a 79-80 °C, % de pérdida",
    "factor_velocidad": "Factor de velocidad n·dm (mm/min)",
    "desgaste_4bolas_mm": "Diámetro de huella 4 bolas, mm",
    "soldadura_4bolas_kgf": "Carga de soldadura 4 bolas, kgf (1 kgf = 9.80665 N)",
    "carga_timken_lb": "Carga OK Timken, lb (1 kg = 2.2046 lb)",
    "temp_servicio_min_c": "Temperatura mínima de servicio, °C",
    "temp_servicio_max_c": "Temperatura máxima de servicio, °C",
    "visc_40c_cst": "(aceites) Viscosidad cinemática a 40 °C, cSt",
    "visc_100c_cst": "(aceites) Viscosidad cinemática a 100 °C, cSt",
    "indice_viscosidad": "(aceites) Índice de viscosidad",
    "punto_flama_c": "(aceites) Punto de inflamación, °C",
    "punto_congelamiento_c": "(aceites) Punto de fluidez/congelamiento, °C",
}


def _esquema() -> dict:
    num = {"type": ["number", "null"]}
    txt = {"type": ["string", "null"]}
    props = {
        "nombre": {"type": "string"},
        "familia": {"type": "string", "enum": ["grasa", "aceite"]},
        "aceite_base": txt,
        "espesante": txt,
        "grado_nlgi": num,
        "grado_iso_vg": num,
        "corrosion_cobre": txt,
        "requiere_nsf": {"type": "boolean"},
        **{c: num for c in NUMERICAS},
        "notas": txt,
    }
    producto = {"type": "object", "properties": props,
                "required": list(props), "additionalProperties": False}
    return {"type": "object",
            "properties": {"productos": {"type": "array", "items": producto}},
            "required": ["productos"], "additionalProperties": False}


def _prompt_sistema(opciones: dict[str, list[str]]) -> str:
    campos = "\n".join(f"- {c}: {d}" for c, d in DESCRIPCION_CAMPOS.items())
    return f"""Eres un ingeniero de lubricación. Lees fichas técnicas (PDF) de grasas y aceites
industriales y extraes sus propiedades para un recomendador de productos equivalentes.

Devuelve un objeto por cada grado o variante que tenga su propia columna de valores en
la ficha (p. ej. NLGI 00, 0, 1, 2 → cuatro productos). Si solo hay uno, devuelve uno.

Reglas:
- Usa null si el dato no aparece. No inventes ni estimes valores que la ficha no da.
- Convierte unidades: °F → °C, N → kgf, kg → lb. Para rangos usa el punto medio;
  para "> x" o "< x" usa x. Punto de gota "no gotea" → 300.
- Temperatura de servicio: si solo hay un rango de operación, úsalo como min/max.
- aceite_base y espesante: elige el valor más parecido de estas listas del catálogo,
  escrito exactamente igual. Si ninguno corresponde, escribe el término en español
  en minúsculas (p. ej. "pao", "sintetico").
  aceite_base: {opciones.get("aceite_base", [])}
  espesante: {opciones.get("espesante", [])}
  (Aceite blanco/USP/grado alimenticio → "mineral usp"; parcialmente sintético → "semi-sintetico";
  polialfaolefina → "pao"; polialquilenglicol → "pag"; mineral refinado/hidrocraqueado → la
  opción mineral más cercana de la lista.)
- corrosion_cobre: la clasificación ASTM D4048/D130 tal cual ("1a", "1b", "2a"...); "grado 1" → "1a".
- requiere_nsf: true si la ficha menciona registro NSF H1 / grado alimenticio.
- notas: una línea con supuestos o conversiones que hiciste.

Campos numéricos:
{campos}"""


def extraer_con_claude(pdf_bytes: bytes, opciones: dict[str, list[str]],
                       api_key: str | None = None, modelo: str = MODELO_CLAUDE) -> list[dict]:
    """Envía el PDF a Claude y regresa la lista de productos extraídos."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    datos = base64.standard_b64encode(pdf_bytes).decode("utf-8")
    respuesta = client.beta.messages.create(
        model=modelo,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=_prompt_sistema(opciones),
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": _esquema()}},
        messages=[{"role": "user", "content": [
            {"type": "document",
             "source": {"type": "base64", "media_type": "application/pdf", "data": datos}},
            {"type": "text", "text": "Extrae las propiedades de esta ficha técnica."},
        ]}],
    )
    if respuesta.stop_reason == "refusal":
        raise RuntimeError("Claude no procesó el documento (refusal).")
    if respuesta.stop_reason == "max_tokens":
        raise RuntimeError("La respuesta de Claude se cortó (max_tokens).")
    texto = next(b.text for b in respuesta.content if b.type == "text")
    productos = json.loads(texto)["productos"]
    return [normalizar(p, opciones, fuente="Claude") for p in productos]


# --- Texto del PDF -----------------------------------------------------------------

def texto_pdf(pdf_bytes: bytes) -> str:
    from pypdf import PdfReader

    lector = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(p.extract_text() or "" for p in lector.pages)


# --- Normalización -----------------------------------------------------------------

def _sin_acentos(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


# Patrón → destinos candidatos, del más específico al más general. Solo se usa un
# destino que exista en el catálogo; si ninguno existe se sigue con el siguiente patrón.
SINONIMOS = {
    "espesante": [
        (r"sulfonat|sulphonat", ["complejo sulfonato de calcio"]),
        (r"alumin.*poli?ure|poli?ure.*alumin", ["complejo de aluminio - poliurea", "poliurea"]),
        (r"poli?ure", ["poliurea", "complejo de poliurea"]),
        (r"alumin", ["complejo de aluminio"]),
        (r"lit(io|hium)", ["complejo de litio"]),
        (r"bentonit|clay|arcilla", ["bentonita"]),
        (r"silic|silica|silice", ["silica"]),
    ],
    "aceite_base": [
        (r"semi|parcial|partially", ["semi-sintetico"]),
        (r"usp|white|blanco|food|alimenti|medicinal", ["mineral usp"]),
        (r"hidrocraq|hydrocrack|\bhc\b|grupo i[i]+|group i[i]+", ["mineral hc", "mineral"]),
        (r"refin", ["mineral refinado", "mineral"]),
        (r"mineral|petroleum|parafin|nafte", ["mineral"]),
        (r"\bpao\b|polialfa|polyalpha|poly-alpha", ["pao"]),
        (r"\bpag\b|polialquilen|polyalkylene|poliglicol|polyglycol", ["pag"]),
        (r"ester", ["ester"]),
        (r"sintet|synthet", ["pao", "sintetico"]),
    ],
}


def _por_sinonimo(texto: str, var: str, opciones: list[str]) -> str | None:
    for patron, destinos in SINONIMOS.get(var, []):
        if re.search(patron, texto):
            if not opciones:
                return destinos[0]
            for d in destinos:
                if d in opciones:
                    return d
    return None


def normalizar_categoria(valor: str | None, var: str, opciones: list[str]) -> str | None:
    """Lleva el texto libre a una opción del catálogo (exacta, sinónimo o difflib)."""
    if not valor:
        return None
    v = _sin_acentos(str(valor)).strip()
    mapa = {_sin_acentos(o): o for o in opciones}
    if v in mapa:
        return mapa[v]
    if destino := _por_sinonimo(v, var, opciones):
        return destino
    cerca = difflib.get_close_matches(v, list(mapa), n=1, cutoff=0.75)
    return mapa[cerca[0]] if cerca else v


def _corrosion_1b(valor) -> float | None:
    if valor is None:
        return None
    v = str(valor).strip().lower()
    if v.startswith("1a") or v in ("1", "grado 1", "pasa", "pass"):
        return 0.0
    if v.startswith("1b"):
        return 1.0
    return None


def normalizar(prod: dict, opciones: dict[str, list[str]], fuente: str) -> dict:
    """Limpia un producto extraído: categorías del catálogo, corrosión binaria, tipos."""
    p = dict(prod)
    for c in CATEGORICAS:
        p[c] = normalizar_categoria(p.get(c), c, opciones.get(c, []))
    p["corrosion_1b"] = _corrosion_1b(p.pop("corrosion_cobre", None))
    for c in [*NUMERICAS, *INFORMATIVAS]:
        val = p.get(c)
        p[c] = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None
    p["familia"] = p.get("familia") or "grasa"
    p["requiere_nsf"] = bool(p.get("requiere_nsf"))
    p["fuente"] = fuente
    return p


def a_consulta(prod: dict) -> dict:
    """Producto extraído → consulta para el recomendador (solo variables válidas y llenas)."""
    familia = prod.get("familia", "grasa")
    consulta = {"familia": familia, "requiere_nsf": bool(prod.get("requiere_nsf"))}
    for var in variables_de(familia):
        val = prod.get(var)
        if val is not None and val != "":
            consulta[var] = val
    return consulta


# --- Respaldo local sin API -----------------------------------------------------------

_N = r"(-?\d+(?:[.,]\d+)?)"
_NUM_CTX = re.compile(r"(?<![\w.])(-?\d+(?:[.,]\d+)?)(?![\d])")
# Prefijos de normas y condiciones de prueba que no son el valor medido
_NORMA = re.compile(r"(astm|din|iso|ip|en|d|b|nlgi|grado|grade|no\.?)[\s-]*$")
_TEMPERATURA = {"punto_gota_c"}

# Rango plausible de cada variable: descarta condiciones de prueba (25 °C, 60 golpes...)
RANGOS = {
    "penetracion_cono_25c": (85, 475), "punto_gota_c": (90, 400),
    "visc_aceite_base_40c_cst": (2, 20000), "soldadura_4bolas_kgf": (60, 1000),
    "desgaste_4bolas_mm": (0.2, 2.5), "carga_timken_lb": (5, 100),
    "lavado_agua_80c_pct": (0, 40), "estabilidad_mecanica_pct": (0, 60),
    "factor_velocidad": (5_000, 3_000_000),
}


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def _candidatos(trozo: str, var: str):
    for m in _NUM_CTX.finditer(trozo):
        antes = trozo[max(0, m.start() - 8):m.start()]
        despues = trozo[m.end():m.end() + 10]
        if _NORMA.search(antes) or re.match(r"\s*(golpes|strokes|rpm|h\b|horas|hours|min\b|x\b)", despues):
            continue
        if var not in _TEMPERATURA and re.match(r"\s*[°ºo]\s*[cf]\b", despues):
            continue  # condición de prueba (a 25 °C, a 40 °C...)
        yield _num(m.group(1)), despues


def _buscar(texto: str, etiquetas: list[str], var: str, alcance: int = 160,
            conv=None) -> float | None:
    """Primer número plausible después de alguna etiqueta (ignora normas y condiciones)."""
    lo, hi = RANGOS[var]
    hallados = []  # (viene de una fila de tabla con norma, valor)
    for etiqueta in etiquetas:
        for m in re.finditer(etiqueta, texto, flags=re.IGNORECASE):
            trozo = texto[m.end():m.end() + alcance]
            linea = trozo.split("\n", 1)[0]
            for valor, despues in _candidatos(trozo, var):
                if conv:
                    valor = conv(valor, despues)
                if valor is not None and lo <= valor <= hi:
                    hallados.append((bool(re.search(r"astm|din|iso|ip-", linea)), round(valor, 3)))
                    break
        if hallados:
            break
    if not hallados:
        return None
    # Las filas de la tabla técnica (con norma de prueba) ganan sobre el texto corrido
    return next((v for tabla, v in hallados if tabla), hallados[0][1])


def _kgf(valor: float, despues: str) -> float:
    return valor / 9.80665 if re.match(r"\s*n\b", despues) else valor


def extraer_local(texto: str, opciones: dict[str, list[str]], nombre: str = "Producto") -> list[dict]:
    """Extracción heurística con regex (español/inglés). Menos precisa que Claude."""
    t = _sin_acentos(texto)
    t = re.sub(r"[ \t]+", " ", t)

    p: dict = {"nombre": nombre, "familia": "grasa"}
    p["penetracion_cono_25c"] = _buscar(t, [r"penetraci?on trabajada", r"worked penetration",
                                            r"penetraci?on", r"penetration"], "penetracion_cono_25c")
    p["punto_gota_c"] = _buscar(t, [r"punto de gota", r"dropping point", r"gota"], "punto_gota_c")
    p["visc_aceite_base_40c_cst"] = _buscar(t, [r"viscosidad (?:del )?aceite base",
                                                r"base oil viscosity", r"aceite base", r"iso vg"],
                                            "visc_aceite_base_40c_cst", alcance=120)
    p["soldadura_4bolas_kgf"] = _buscar(t, [r"soldadura", r"weld"], "soldadura_4bolas_kgf", conv=_kgf)
    p["desgaste_4bolas_mm"] = _buscar(t, [r"desgaste", r"wear scar", r"huella"], "desgaste_4bolas_mm")
    p["carga_timken_lb"] = _buscar(t, [r"timken"], "carga_timken_lb")
    p["lavado_agua_80c_pct"] = _buscar(t, [r"lavado", r"washout", r"water wash"], "lavado_agua_80c_pct")
    p["estabilidad_mecanica_pct"] = _buscar(t, [r"estabilidad mecanica", r"roll stability",
                                                r"estabilidad al rodillo"], "estabilidad_mecanica_pct")
    p["factor_velocidad"] = _buscar(t, [r"factor de velocidad", r"speed factor", r"n ?\.? ?dm"],
                                    "factor_velocidad")

    rango = re.search(rf"{_N}\s*(?:[°ºo]\s*c)?\s*(?:a|to|-|–|hasta)\s*\+?{_N}\s*[°ºo]\s*c", t)
    if rango:
        a, b = sorted([_num(rango.group(1)), _num(rango.group(2))])
        p["temp_servicio_min_c"], p["temp_servicio_max_c"] = a, b
    else:
        p["temp_servicio_min_c"] = p["temp_servicio_max_c"] = None

    nlgi = re.search(r"nlgi[^\d\n]{0,20}(\d(?:[.,]\d)?)", t)
    p["grado_nlgi"] = _num(nlgi.group(1)) if nlgi else None

    p["espesante"] = _por_sinonimo(t, "espesante", opciones.get("espesante", []))
    p["aceite_base"] = _por_sinonimo(t, "aceite_base", opciones.get("aceite_base", []))
    cobre = re.search(r"(?:cobre|copper)[^\n]{0,60}?\b(1a|1b|2a|2b|grado 1)\b", t)
    p["corrosion_cobre"] = cobre.group(1) if cobre else None
    p["requiere_nsf"] = bool(re.search(r"\bnsf\b|\bh1\b|food.?grade|grado alimenticio", t))
    p["notas"] = "Extracción heurística local (sin IA): revisa los valores."
    return [normalizar(p, opciones, fuente="Local (regex)")]
