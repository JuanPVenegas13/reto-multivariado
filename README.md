# reto-multivariado
## App: recomendador desde una ficha técnica en PDF

```bash
uv sync
uv run streamlit run app/streamlit_app.py
```

1. Sube un PDF (o elige uno de `pdf/`).
2. **✨ Extraer ficha**: Claude lee el PDF completo (tablas, imágenes, varios grados NLGI)
   y devuelve las variables del recomendador en JSON con esquema estricto.
   Sin API key se usa un extractor local con reglas (menos preciso).
3. Revisa/corrige los valores: el top 10 (Gower) se recalcula al instante.

**API key:** copia `.env.example` a `.env` y pon `ANTHROPIC_API_KEY=...`, o pégala en la barra lateral.

**Catálogo:** se usa `data/processed/productos_limpios.parquet` si existe; si no, el `.age`
descifrado con la llave del equipo (`.age/key.txt` o `AGE_KEY_FILE`, tras `dvc pull`);
si no, `data/raw/datos_grasas_Tec.csv` pasado por `limpiar()`. El baseline PCA solo se
habilita cuando el catálogo tiene grasas y aceites.

Código: `src/reto_multivariado/catalogo.py`, `src/reto_multivariado/extraccion.py`, `app/streamlit_app.py`.
