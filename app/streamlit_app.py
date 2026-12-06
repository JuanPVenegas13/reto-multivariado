"""App: sube una ficha técnica en PDF y obtén las 10 grasas más parecidas del catálogo.

Correr con:  uv run streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from reto_multivariado.catalogo import RAIZ, cargar_catalogo
from reto_multivariado.extraccion import (
    MODELO_CLAUDE,
    extraer_con_claude,
    extraer_local,
    texto_pdf,
)
from reto_multivariado.recomendador import (
    VARIABLES,
    RecomendadorBaseline,
    RecomendadorGower,
    _fmt,
    variables_de,
)
from reto_multivariado.regresion import ajustar_todos, rellenar_estimados

load_dotenv(RAIZ / ".env")
CARPETA_PDF = RAIZ / "pdf"

ETIQUETAS = {
    "aceite_base": "Aceite base", "espesante": "Espesante",
    "penetracion_cono_25c": "Penetración de cono 25 °C (0.1 mm)",
    "estabilidad_mecanica_pct": "Estabilidad mecánica (%)",
    "visc_aceite_base_40c_cst": "Visc. aceite base 40 °C (cSt)",
    "punto_gota_c": "Punto de gota (°C)", "lavado_agua_80c_pct": "Lavado por agua 80 °C (%)",
    "factor_velocidad": "Factor de velocidad (n·dm)",
    "desgaste_4bolas_mm": "Desgaste 4 bolas (mm)", "soldadura_4bolas_kgf": "Soldadura 4 bolas (kgf)",
    "carga_timken_lb": "Carga Timken OK (lb)", "temp_servicio_min_c": "Temp. servicio mín (°C)",
    "temp_servicio_max_c": "Temp. servicio máx (°C)", "corrosion_1b": "Corrosión al cobre",
    "visc_40c_cst": "Visc. 40 °C (cSt)", "visc_100c_cst": "Visc. 100 °C (cSt)",
    "indice_viscosidad": "Índice de viscosidad", "punto_flama_c": "Punto de flama (°C)",
    "punto_congelamiento_c": "Punto de congelamiento (°C)",
}
CORTA = {"penetracion_cono_25c": "Penetración", "estabilidad_mecanica_pct": "Estab. mecánica",
         "visc_aceite_base_40c_cst": "Visc. base", "punto_gota_c": "Punto de gota",
         "lavado_agua_80c_pct": "Lavado agua", "factor_velocidad": "Factor vel.",
         "desgaste_4bolas_mm": "Desgaste 4B", "soldadura_4bolas_kgf": "Soldadura 4B",
         "carga_timken_lb": "Timken", "temp_servicio_min_c": "T mín", "temp_servicio_max_c": "T máx"}
SIN_DATO = "— sin dato —"

st.set_page_config(page_title="Recomendador de grasas", page_icon="🛢️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg,#0f4c75 0%,#3282b8 55%,#00b4d8 100%);
       color:white;padding:1.6rem 2rem;border-radius:18px;margin-bottom:1.2rem;
       box-shadow:0 8px 24px rgba(15,76,117,.25);}
.hero h1 {color:white;margin:0;font-size:2.1rem;}
.hero p {margin:.35rem 0 0 0;opacity:.92;font-size:1.05rem;}
.paso {display:inline-block;background:#3282b8;color:white;border-radius:999px;
       width:1.9rem;height:1.9rem;text-align:center;line-height:1.9rem;font-weight:700;margin-right:.5rem;}
.podio {border-radius:16px;padding:1rem 1.1rem;color:white;min-height:150px;
        box-shadow:0 6px 18px rgba(0,0,0,.12);}
.podio .pos {font-size:.9rem;opacity:.9;} .podio .cod {font-size:1.45rem;font-weight:800;}
.podio .sim {font-size:2rem;font-weight:800;line-height:1.1;} .podio .det {font-size:.85rem;opacity:.92;}
.oro {background:linear-gradient(135deg,#f7b733,#fc4a1a);}
.plata {background:linear-gradient(135deg,#8e9eab,#5f6f7f);}
.bronce {background:linear-gradient(135deg,#b06a3b,#7a3e17);}
</style>
""", unsafe_allow_html=True)

st.markdown("""<div class="hero"><h1>🛢️ Recomendador de grasas equivalentes</h1>
<p>Sube la ficha técnica de un competidor → la IA extrae sus propiedades → el modelo de
similitud (Gower) encuentra los productos más parecidos del catálogo.</p></div>""",
            unsafe_allow_html=True)


# --- Recursos cacheados ------------------------------------------------------------

@st.cache_resource(show_spinner="Cargando catálogo y entrenando los modelos…")
def recursos(completar: bool):
    catalogo_base, fuente = cargar_catalogo()
    # Regresión lineal: se ajusta siempre con los datos medidos (catálogo sin completar)
    regresiones = ajustar_todos(catalogo_base)
    catalogo = rellenar_estimados(catalogo_base, regresiones) if completar else catalogo_base
    modelos = {"Gower (principal)": RecomendadorGower().fit(catalogo)}
    # El baseline ajusta un PCA por familia: requiere datos de grasas y aceites
    if all((catalogo["familia"] == f).any() for f in VARIABLES):
        modelos["Baseline PCA + coseno"] = RecomendadorBaseline("coseno").fit(catalogo)
        modelos["Baseline PCA + euclidiana"] = RecomendadorBaseline("euclidiana").fit(catalogo)
    return catalogo_base, catalogo, fuente, modelos, regresiones


@st.cache_data(show_spinner=False)
def extraer(pdf_bytes: bytes, motor: str, modelo: str, nombre: str, _api_key: str | None,
            _opciones: dict) -> tuple[list[dict], str]:
    texto = texto_pdf(pdf_bytes)
    if motor == "claude":
        return extraer_con_claude(pdf_bytes, _opciones, api_key=_api_key, modelo=modelo), texto
    return extraer_local(texto, _opciones, nombre=nombre), texto


with st.sidebar:
    st.header("⚙️ Configuración")
    completar_catalogo = st.toggle(
        "Completar huecos del catálogo con regresión", value=False,
        help="Rellena el factor de velocidad (grasas) y la visc. a 100 °C (aceites) de los productos "
             "que no lo tienen medido, usando la regresión lineal. Así esos productos también se "
             "comparan en esa variable. Apagado = solo datos medidos.")

catalogo_base, catalogo, fuente_catalogo, modelos, regresiones = recursos(completar_catalogo)
gower: RecomendadorGower = modelos["Gower (principal)"]
familias_catalogo = sorted(catalogo["familia"].dropna().unique())

# --- Barra lateral -------------------------------------------------------------------

with st.sidebar:
    api_key_env = os.environ.get("ANTHROPIC_API_KEY", "")
    api_key = st.text_input("API key de Anthropic", value=api_key_env, type="password",
                            help="Se lee de ANTHROPIC_API_KEY o del archivo .env. Sin key se usa el extractor local.")
    opciones_motor = ["Claude (IA)", "Local (sin IA)"]
    motor_lbl = st.radio("Motor de extracción", opciones_motor, index=0 if api_key else 1,
                         help="Claude lee el PDF completo (tablas, imágenes, varios grados). "
                              "El local usa reglas de texto: sirve para probar sin API.")
    motor = "claude" if motor_lbl.startswith("Claude") else "local"
    modelo_claude = st.text_input("Modelo de Claude", MODELO_CLAUDE, disabled=motor != "claude")
    if motor == "claude" and not api_key:
        st.warning("Falta la API key: la extracción con Claude fallará.")
    st.divider()
    metodo = st.selectbox("Método de recomendación", list(modelos))
    if len(modelos) == 1:
        st.caption("El baseline PCA se habilita cuando el catálogo incluye grasas y aceites.")
    k = st.slider("¿Cuántas recomendaciones?", 3, 20, 10)
    st.divider()
    st.caption(f"📚 Catálogo: **{len(catalogo)}** productos "
               f"({', '.join(f'{f}: {(catalogo.familia == f).sum()}' for f in familias_catalogo)})")
    st.caption(f"Fuente: `{fuente_catalogo}`")

# --- Paso 1: PDF (opcional) ----------------------------------------------------------------

st.markdown('### <span class="paso">1</span>Sube la ficha técnica <small>(opcional)</small>',
            unsafe_allow_html=True)
st.caption("Si no tienes PDF, salta al paso 2 y captura las propiedades a mano.")
c1, c2 = st.columns([3, 2])
with c1:
    subido = st.file_uploader("Ficha técnica en PDF", type=["pdf"], label_visibility="collapsed")
with c2:
    ejemplos = sorted(p.name for p in CARPETA_PDF.glob("*.pdf")) if CARPETA_PDF.exists() else []
    ejemplo = st.selectbox("…o elige un ejemplo de la carpeta `pdf/`", ["(ninguno)", *ejemplos],
                           disabled=subido is not None)

pdf_bytes = nombre_pdf = None
if subido is not None:
    pdf_bytes, nombre_pdf = subido.getvalue(), subido.name
elif ejemplo != "(ninguno)":
    pdf_bytes, nombre_pdf = (CARPETA_PDF / ejemplo).read_bytes(), ejemplo

prod: dict = {}          # producto extraído del PDF ({} = captura manual)
pref = "manual"          # prefijo de las llaves de los widgets de la ficha
ext = None
if pdf_bytes is not None:
    huella = hashlib.sha1(pdf_bytes).hexdigest()[:12]
    nombre_base = Path(nombre_pdf).stem
    clave_ext = f"{huella}-{motor}-{modelo_claude}"
    col_b, col_info = st.columns([1, 3])
    with col_b:
        lanzar = st.button("✨ Extraer ficha", type="primary", width="stretch")
    with col_info:
        st.caption(f"📄 **{nombre_pdf}** · {len(pdf_bytes) / 1024:,.0f} KB · motor: **{motor_lbl}**")

    if lanzar:
        with st.status("Leyendo la ficha técnica…", expanded=True) as estado:
            try:
                st.write("📄 Extrayendo texto del PDF")
                if motor == "claude":
                    st.write(f"🤖 Enviando el documento a {modelo_claude}")
                productos, texto = extraer(pdf_bytes, motor, modelo_claude, nombre_base,
                                           api_key or None, gower.opciones("grasa"))
                st.session_state["extraccion"] = {"clave": clave_ext, "productos": productos,
                                                  "texto": texto, "pdf": nombre_pdf}
                estado.update(label=f"Listo: {len(productos)} producto(s) detectado(s)",
                              state="complete", expanded=False)
            except Exception as e:  # noqa: BLE001 - se muestra al usuario
                estado.update(label="Error en la extracción", state="error")
                st.error(f"{type(e).__name__}: {e}")
                if motor == "claude":
                    st.info("Puedes cambiar a **Local (sin IA)** en la barra lateral, "
                            "o capturar la ficha a mano en el paso 2.")

    ext = st.session_state.get("extraccion")
    if not ext or ext["clave"] != clave_ext:
        ext = None
        st.info("Pulsa **✨ Extraer ficha** para llenar el paso 2 desde el PDF.")
    elif not ext["productos"]:
        st.error("No se detectó ningún producto en la ficha: captura los valores a mano.")
    else:
        productos = ext["productos"]
        if len(productos) > 1:
            nombres = [f"{p.get('nombre') or 'Producto'}"
                       + (f" · NLGI {p['grado_nlgi']:g}" if p.get("grado_nlgi") is not None else "")
                       for p in productos]
            elegido = st.radio("La ficha trae varios grados. ¿Cuál quieres comparar?", range(len(productos)),
                               format_func=lambda i: nombres[i], horizontal=True)
        else:
            elegido = 0
        prod = productos[elegido]
        pref = f"{clave_ext}-{elegido}"

        info = st.columns(4)
        info[0].metric("Producto", prod.get("nombre") or nombre_base)
        info[1].metric("Grado NLGI", f"{prod['grado_nlgi']:g}" if prod.get("grado_nlgi") is not None else "—")
        info[2].metric("Motor", prod.get("fuente", motor_lbl))
        info[3].metric("NSF H1", "Sí" if prod.get("requiere_nsf") else "No")
        if prod.get("notas"):
            st.caption(f"📝 {prod['notas']}")

nombre_base = Path(nombre_pdf).stem if prod else "captura_manual"

# --- Paso 2: ficha editable (siempre disponible) ----------------------------------------------

st.markdown('### <span class="paso">2</span>Captura o ajusta la ficha', unsafe_allow_html=True)
if prod:
    st.caption("Los valores vienen del PDF. Corrige o borra lo que haga falta: las recomendaciones se "
               "actualizan al instante. Los campos vacíos no cuentan en la distancia.")
else:
    st.caption("Captura a mano las propiedades que conozcas. Los campos vacíos no cuentan en la distancia.")

familia_pdf = prod.get("familia", "grasa") if prod else None
if familia_pdf and familia_pdf not in familias_catalogo:
    st.warning(f"La ficha parece ser de **{familia_pdf}**, pero el catálogo solo tiene {familias_catalogo}. "
               "Se compara como grasa.")
    familia_pdf = familias_catalogo[0]
familia = st.radio("Familia", familias_catalogo, horizontal=True, key=f"{pref}-familia",
                   index=familias_catalogo.index(familia_pdf or ("grasa" if "grasa" in familias_catalogo
                                                                    else familias_catalogo[0])),
                   format_func=str.capitalize)
pref = f"{pref}-{familia}"

v = VARIABLES[familia]
consulta = {"familia": familia}
with st.container(border=True):
    cc = st.columns(3)
    opciones = gower.opciones(familia)
    for i, c in enumerate(v["categoricas"]):
        lista = list(opciones[c])
        extraido = prod.get(c)
        if extraido and extraido not in lista:
            lista.append(extraido)
        indice = lista.index(extraido) + 1 if extraido in lista else 0
        sel = cc[i].selectbox(ETIQUETAS[c], [SIN_DATO, *lista], index=indice, key=f"{pref}-{c}")
        if extraido and extraido not in opciones[c]:
            cc[i].caption(f"⚠️ «{extraido}» no existe en el catálogo")
        if sel != SIN_DATO:
            consulta[c] = sel
    corr_opts = {SIN_DATO: None, "1a (sin manchas)": 0.0, "1b (ligera)": 1.0}
    corr_ini = {None: 0, 0.0: 1, 1.0: 2}.get(prod.get("corrosion_1b"), 0)
    corr = cc[2].selectbox(ETIQUETAS["corrosion_1b"], list(corr_opts), index=corr_ini, key=f"{pref}-corr")
    if corr_opts[corr] is not None:
        consulta["corrosion_1b"] = corr_opts[corr]
    nsf = st.toggle("Solo productos con registro NSF H1 (grado alimenticio)",
                    value=bool(prod.get("requiere_nsf")), key=f"{pref}-nsf")
    consulta["requiere_nsf"] = nsf

    nums = v["numericas"]
    filas = [nums[i:i + 4] for i in range(0, len(nums), 4)]
    for fila in filas:
        cols = st.columns(4)
        for col, c in zip(cols, fila):
            val = col.number_input(ETIQUETAS.get(c, c), value=prod.get(c), key=f"{pref}-{c}",
                                   format="%g", step=None, placeholder="sin dato")
            if val is not None:
                consulta[c] = float(val)

# --- Paso 3: regresión lineal para el dato que falta ------------------------------------------

st.markdown('### <span class="paso">3</span>Completar con regresión lineal', unsafe_allow_html=True)
reg = next((m for m in regresiones.values() if m.esp.familia == familia), None)
estimados: dict[str, float] = {}
with st.container(border=True):
    if reg is None:
        st.caption("No hay modelo de regresión para esta familia.")
    else:
        obj, esp, met = reg.esp.objetivo, reg.esp, reg.metricas_
        predictores = [*esp.numericas, *esp.categoricas]
        lbl_obj = ETIQUETAS.get(obj, obj)
        formula = " + ".join(f"log₁₀ {ETIQUETAS.get(c, c)}" if c in esp.log else ETIQUETAS.get(c, c)
                             for c in predictores)
        st.markdown(f"**Modelo:** {'log₁₀ ' if obj in esp.log else ''}{lbl_obj} ~ {formula}")
        st.caption(f"Ajustado con {met['n']} {familia}s del catálogo con el dato medido · "
                   f"R² = {met['R2']:.2f} · R² ajustado ({met['p']} regresores) = {met['R2_ajustado']:.2f} · "
                   f"R² (validación cruzada) = {met['R2_cv']:.2f} · "
                   f"error relativo mediano = {met['error_relativo_mediano_cv']:.0%}")

        faltan = [c for c in predictores if c not in consulta]
        malos = [c for c in esp.numericas if c in esp.log and consulta.get(c, 1) <= 0]
        x_consulta = pd.DataFrame([{c: consulta.get(c) for c in predictores}])
        if faltan:
            estado_obj = "ya está capturado" if obj in consulta else "falta"
            st.info(f"{lbl_obj} {estado_obj}. Para estimarlo con la regresión hacen falta: "
                    + ", ".join(f"**{ETIQUETAS.get(c, c)}**" for c in faltan) + ".")
        elif malos:
            st.warning("Las variables en log deben ser > 0: " + ", ".join(ETIQUETAS.get(c, c) for c in malos))
        else:
            pred = float(reg.predecir(x_consulta).iloc[0])
            # Banda aproximada del 95 % con el RMSE de validación cruzada (en la escala del modelo)
            rmse = met["RMSE_cv_escala_modelo"]
            if obj in esp.log:
                bajo, alto = pred / 10 ** (1.96 * rmse), pred * 10 ** (1.96 * rmse)
            else:
                bajo, alto = pred - 1.96 * rmse, pred + 1.96 * rmse
            nuevas = [c for c in esp.categoricas
                      if consulta[c] not in reg.modelo_.steps[0][1].named_transformers_["cat"]
                      .categories_[esp.categoricas.index(c)]]
            if nuevas:
                st.warning("Categoría sin datos de entrenamiento (se trata como la categoría base): "
                           + ", ".join(f"{ETIQUETAS.get(c, c)} = {consulta[c]}" for c in nuevas))
            r1, r2 = st.columns([1, 2])
            if obj in consulta:
                medido = consulta[obj]
                r1.metric(f"{lbl_obj} (estimado)", _fmt(pred),
                          delta=f"{(pred / medido - 1):+.0%} vs. medido" if medido else None,
                          delta_color="off")
                r2.caption(f"La ficha ya trae {lbl_obj} = **{_fmt(medido)}**: se usa el valor medido. "
                           f"La estimación sirve para validar el dato (intervalo ≈95 %: "
                           f"{_fmt(bajo)} – {_fmt(alto)}).")
            else:
                r1.metric(f"{lbl_obj} (estimado)", _fmt(pred))
                r2.caption(f"La ficha no trae {lbl_obj}. Intervalo aproximado del 95 %: "
                           f"**{_fmt(bajo)} – {_fmt(alto)}**.")
                if r2.toggle("Usar el valor estimado en la recomendación", value=True, key=f"{pref}-usar-reg"):
                    consulta[obj] = pred
                    estimados[obj] = pred
    if completar_catalogo:
        n_est = sum(int((catalogo_base[f"{m.esp.objetivo}"].isna()
                         & catalogo[f"{m.esp.objetivo}"].notna()).sum()) for m in regresiones.values())
        st.caption(f"🗂️ Catálogo completado: {n_est} valores del catálogo son estimados por regresión "
                   "(se marcan como «~ valor» en el detalle).")

llenadas = [c for c in variables_de(familia) if c in consulta]
if not llenadas:
    st.warning("La ficha no tiene ninguna variable llena: captura al menos una para recomendar.")
    st.stop()

# --- Paso 4: recomendaciones ---------------------------------------------------------------

st.markdown(f'### <span class="paso">4</span>Top {k} productos equivalentes', unsafe_allow_html=True)

modelo = modelos[metodo]
try:
    res = modelo.recomendar(consulta, k=k)
except ValueError as e:
    st.error(str(e))
    st.stop()

for aviso in gower.avisos(consulta):
    st.warning(aviso, icon="⚠️")

if res.empty:
    st.error("Ningún producto pasa el filtro (¿NSF activado?).")
    st.stop()

if "similitud" not in res:
    # Gower: distancia en [0, 1] → similitud = 1 − d. Euclidiana: se reescala al rango del top.
    if metodo.startswith("Gower"):
        res["similitud"] = 1 - res["distancia"]
    else:
        d = res["distancia"]
        res["similitud"] = 1 / (1 + d)
res["similitud"] = res["similitud"].clip(lower=0)

extra_cols = [c for c in ["subtitulo", "descripcion", "aplicaciones", "beneficios", "textura"]
              if c in catalogo.columns]
cat_idx = catalogo.set_index("codigo")
tabla = res.join(cat_idx[["aceite_base", "espesante", "grado_nlgi", "nsf", *extra_cols]], on="codigo")

m = st.columns(4)
m[0].metric("Variables usadas", f"{len(llenadas)} de {len(variables_de(familia))}")
m[1].metric("Productos comparados", int(((catalogo.familia == familia) & (catalogo.nsf | (not nsf))).sum()))
m[2].metric("Mejor similitud", f"{tabla['similitud'].iloc[0]:.0%}")
m[3].metric("Método", metodo.split(" (")[0])

# Podio
podio = st.columns(3)
for i, (clase, medalla) in enumerate([("oro", "🥇"), ("plata", "🥈"), ("bronce", "🥉")]):
    if i >= len(tabla):
        break
    f = tabla.iloc[i]
    cobertura = f" · cobertura {f['cobertura']}" if "cobertura" in f else ""
    sub = f.get("subtitulo") if isinstance(f.get("subtitulo"), str) else ""
    podio[i].markdown(
        f"""<div class="podio {clase}"><div class="pos">{medalla} Posición {i + 1}</div>
        <div class="cod">{f['codigo']}</div><div class="sim">{f['similitud']:.0%}</div>
        <div class="det">{(f['espesante'] or '—')} · {(f['aceite_base'] or '—')}{cobertura}</div>
        <div class="det">{sub[:110]}{'…' if len(sub) > 110 else ''}</div></div>""",
        unsafe_allow_html=True)

st.write("")
tab_tabla, tab_graf, tab_radar, tab_reg = st.tabs(["📋 Ranking", "📊 Similitud", "🕸️ Perfil vs. ficha",
                                                   "📈 Regresión: ¿qué modificar?"])

with tab_tabla:
    mostrar = tabla.reset_index()[["posicion", "codigo", "similitud", *(["cobertura"] if "cobertura" in tabla else []),
                                   "espesante", "aceite_base", "grado_nlgi", "nsf",
                                   *(["subtitulo"] if "subtitulo" in tabla else [])]]
    st.dataframe(
        mostrar, hide_index=True, width="stretch",
        column_config={
            "posicion": st.column_config.NumberColumn("#", width="small"),
            "codigo": "Código",
            "similitud": st.column_config.ProgressColumn("Similitud", format="percent", min_value=0, max_value=1),
            "cobertura": st.column_config.TextColumn("Variables comparadas",
                                                     help="Cuántas de las variables de la ficha tiene también el producto"),
            "espesante": "Espesante", "aceite_base": "Aceite base",
            "grado_nlgi": st.column_config.NumberColumn("NLGI", format="%g"),
            "nsf": st.column_config.CheckboxColumn("NSF"),
            "subtitulo": st.column_config.TextColumn("Descripción", width="large"),
        })
    st.download_button("⬇️ Descargar ranking (CSV)", mostrar.to_csv(index=False).encode("utf-8"),
                       file_name=f"recomendaciones_{nombre_base}.csv", mime="text/csv")

with tab_graf:
    orden = tabla.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=orden["similitud"], y=orden["codigo"], orientation="h",
        marker=dict(color=orden["similitud"], colorscale="Blues", cmin=max(0, orden["similitud"].min() - 0.1), cmax=1),
        text=[f"{s:.0%}" for s in orden["similitud"]], textposition="outside",
        hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(height=40 * len(orden) + 80, margin=dict(l=10, r=30, t=10, b=10),
                      xaxis=dict(range=[0, 1.08], tickformat=".0%", title="Similitud"), yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

with tab_radar:
    num_llenas = [c for c in v["numericas"] if c in consulta]
    if len(num_llenas) < 3:
        st.info("Se necesitan al menos 3 variables numéricas en la ficha para el radar.")
    else:
        esc = gower.escaladores_[familia]
        q = esc.transform(pd.DataFrame([consulta]).reindex(columns=v["numericas"]))[num_llenas].iloc[0]
        elegir = st.multiselect("Productos a comparar", list(tabla["codigo"]), default=list(tabla["codigo"][:3]))
        ejes = [CORTA.get(c, c) for c in num_llenas]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[*q.values, q.values[0]], theta=[*ejes, ejes[0]], name="Ficha PDF",
                                      line=dict(color="#fc4a1a", width=3), fill="toself", opacity=0.35))
        escalados = gower.escalados_[familia]
        for cod in elegir:
            fila = catalogo.index[catalogo.codigo == cod][0]
            r = escalados.loc[fila, num_llenas]
            fig.add_trace(go.Scatterpolar(r=[*r.values, r.values[0]], theta=[*ejes, ejes[0]], name=cod))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)), height=520,
                          margin=dict(l=40, r=40, t=30, b=30))
        st.plotly_chart(fig, width="stretch")
        st.caption("Escala 0–1 del recomendador (log en viscosidad/factor de velocidad, recorte p1–p99). "
                   "Huecos = el producto no tiene ese dato.")

with tab_reg:
    if reg is None:
        st.info("No hay modelo de regresión para esta familia.")
    else:
        obj, lbl_obj = reg.esp.objetivo, ETIQUETAS.get(reg.esp.objetivo, reg.esp.objetivo)
        st.caption(f"Con la regresión de **{lbl_obj}** se calcula cuánto habría que mover cada predictor "
                   f"de un producto recomendado para que llegue al {lbl_obj} de la ficha "
                   "(un predictor a la vez, los demás fijos).")
        q1, q2 = st.columns(2)
        cod_mod = q1.selectbox("Producto recomendado", list(tabla["codigo"]), key="reg-codigo")
        deseado = q2.number_input(f"{lbl_obj} deseado", value=consulta.get(obj), format="%g", step=None,
                                  placeholder="captúralo o estímalo en el paso 3",
                                  key=f"reg-deseado-{pref}-{consulta.get(obj)}")
        if deseado is None or deseado <= 0:
            st.info(f"Indica un {lbl_obj} deseado (> 0).")
        else:
            try:
                plan = reg.que_modificar(catalogo_base, cod_mod, float(deseado))
            except (KeyError, ValueError) as e:
                st.warning(str(e))
            else:
                a = plan.attrs
                st.markdown(f"**{cod_mod}** tiene {lbl_obj} = **{_fmt(a['actual'])}** ({a['origen']}); "
                            f"objetivo = **{_fmt(a['valor_deseado'])}**.")
                ajustes = plan[plan["tipo"] == "ajustar variable"]
                if not ajustes.empty:
                    st.markdown("**Ajustar una variable numérica**")
                    st.dataframe(pd.DataFrame({
                        "Variable": ajustes["variable"].map(lambda c: ETIQUETAS.get(c, c)),
                        "Valor actual": ajustes["valor_actual"].astype(float),
                        "Valor necesario": ajustes["valor_necesario"].astype(float),
                        "Cambio (%)": ajustes["cambio_pct"].astype(float),
                        "Dentro del rango del catálogo": ajustes["dentro_del_catalogo"],
                    }), hide_index=True, width="stretch", column_config={
                        "Valor actual": st.column_config.NumberColumn(format="%.4g"),
                        "Valor necesario": st.column_config.NumberColumn(format="%.4g"),
                        "Cambio (%)": st.column_config.NumberColumn(format="%+.0f %%")})
                cambios = plan[plan["tipo"] == "cambiar categoría"]
                if not cambios.empty:
                    st.markdown(f"**…o cambiar de categoría** (efecto estimado sobre {lbl_obj})")
                    st.dataframe(pd.DataFrame({
                        "Variable": cambios["variable"].map(lambda c: ETIQUETAS.get(c, c)),
                        "De": cambios["valor_actual"].astype(str),
                        "A": cambios["valor_necesario"].astype(str),
                        f"{lbl_obj} resultante": cambios[f"{obj}_resultante"].astype(float),
                    }), hide_index=True, width="stretch", column_config={
                        f"{lbl_obj} resultante": st.column_config.NumberColumn(format="%.4g")})
        with st.expander("Coeficientes y métricas del modelo"):
            st.caption("**R²**: varianza explicada en los datos de ajuste. **R² ajustado**: "
                       "1 − (1 − R²)(n − 1)/(n − p − 1); penaliza cada regresor extra (p cuenta las "
                       "columnas del one-hot), así que solo sube si la variable aporta más de lo que "
                       "aportaría por azar. **R²_cv**: R² sobre productos que el modelo no vio "
                       "(validación cruzada de 5 folds).")
            st.dataframe(pd.DataFrame([reg.metricas_]), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3f")
                                        for c in ["R2", "R2_ajustado", "R2_cv"]})
            st.dataframe(reg.coeficientes_, hide_index=True, width="stretch", column_config={
                "coeficiente": st.column_config.NumberColumn(format="%.4f"),
                "error_estandar": st.column_config.NumberColumn(format="%.4f"),
                "t": st.column_config.NumberColumn(format="%.2f"),
                "p_value": st.column_config.NumberColumn(format="%.4f"),
                "interpretacion": st.column_config.TextColumn(width="large")})

# --- Detalle por producto -------------------------------------------------------------------

st.markdown("#### 🔍 Detalle de cada recomendación")
for _, f in tabla.reset_index().iterrows():
    with st.expander(f"#{f['posicion']} · {f['codigo']} — {f['similitud']:.0%}"):
        izq, der = st.columns([3, 2])
        with izq:
            comp = gower.comparar(consulta, f["codigo"])
            comp = comp[comp["pedido"].notna() | comp["producto"].notna()].copy()
            comp["variable"] = comp["variable"].map(lambda c: ETIQUETAS.get(c, c))
            for col in ("pedido", "diferencia"):
                comp[col] = comp[col].map(lambda x: f"{x:g}" if isinstance(x, (int, float, np.floating)) and not pd.isna(x)
                                          else (x if isinstance(x, str) else "—"))
            for var in estimados:
                comp.loc[comp["variable"] == ETIQUETAS.get(var, var), "pedido"] += " (estimado)"
            comp["producto"] = comp["producto"].fillna("—")
            if estimados or completar_catalogo:
                st.caption("«(estimado)» y «~ valor» = calculado con la regresión lineal, no medido.")
            st.dataframe(comp, hide_index=True, width="stretch", column_config={
                "variable": "Variable", "pedido": "Ficha PDF", "producto": "Producto",
                "diferencia": "Diferencia",
                "aporte_distancia": st.column_config.ProgressColumn("Aporte a la distancia", min_value=0,
                                                                    max_value=1, format="%.2f")})
        with der:
            for c, titulo in [("descripcion", "Descripción"), ("aplicaciones", "Aplicaciones"),
                              ("beneficios", "Beneficios")]:
                txt = f.get(c)
                if isinstance(txt, str) and txt.strip():
                    st.markdown(f"**{titulo}**")
                    st.caption(txt.strip()[:600])

if ext:
    with st.expander("📄 Texto extraído del PDF"):
        st.text(ext["texto"][:8000] or "(el PDF no tiene capa de texto: solo Claude puede leerlo)")
with st.expander("🧾 Consulta enviada al modelo"):
    st.json(consulta)
