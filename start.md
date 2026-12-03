# Inicio rápido: correr la app del recomendador

Pasos de principio a fin para tener la app de Streamlit funcionando en tu máquina.

## 0. Requisitos (una sola vez)

| Herramienta | Para qué | Instalación (macOS) |
|---|---|---|
| `git` | bajar el repo | ya viene con Xcode CLT (`xcode-select --install`) |
| `uv` | Python 3.13 + dependencias | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (o `brew install uv`) |
| `age` | descifrar los datos confidenciales | `brew install age` |

En Windows: `winget install astral-sh.uv` y `winget install FiloSottile.age` (usa Git Bash para los `.sh`).

No hace falta instalar Python a mano: `uv` baja la versión de `.python-version` (3.13).

## 1. Bajar el código

Primera vez:

```bash
git clone https://github.com/JuanPVenegas13/reto-multivariado.git
cd reto-multivariado
```

Si ya lo tienes:

```bash
cd reto-multivariado
git checkout main
git pull
```

## 2. Instalar dependencias

```bash
uv sync
```

Crea `.venv/` con todo lo de `pyproject.toml` / `uv.lock`. Repite `uv sync` después de cada `git pull`.

## 3. Credenciales y llaves (pídelas al equipo por un canal privado)

Nada de esto se sube a Git.

1. Copia la plantilla de variables de entorno:

   ```bash
   cp .env.example .env
   ```

2. Llena `.env`:

   ```dotenv
   ANTHROPIC_API_KEY=sk-ant-...          # opcional: solo para extraer PDFs con Claude
   DVC_AWS_ACCESS_KEY_ID=...             # token de DagsHub para bajar los datos
   DVC_AWS_SECRET_ACCESS_KEY=...
   ```

3. Guarda la llave privada de `age` del equipo en `.age/key.txt`
   (o apunta `AGE_KEY_FILE` a donde la tengas).

## 4. Bajar y descifrar los datos

```bash
uv run ./scripts/setup_dvc_remote.sh   # configura el remote de DVC con tus credenciales
uv run dvc pull                        # baja los .age de DagsHub
./scripts/dvc_decrypt.sh               # crea data/processed/productos_limpios.parquet, etc.
```

> Si te saltas `dvc_decrypt.sh`, la app igual descifra el catálogo en memoria siempre que
> `age` esté instalado y exista `.age/key.txt`.

## 5. Correr la app

```bash
uv run streamlit run app/streamlit_app.py
```

Se abre en <http://localhost:8501>.

## 6. Cómo se usa

1. **Ficha en PDF (opcional):** sube un PDF o elige uno de la carpeta `pdf/` (si la tienes
   localmente) y pulsa **✨ Extraer ficha**.
2. **Captura o ajusta la ficha:** el formulario está **siempre** disponible. Puedes llenar
   todo a mano sin PDF, elegir la familia (grasa/aceite) y corregir lo que extrajo el PDF.
3. **Completar con regresión lineal:** si falta el *factor de velocidad* (grasas) o la
   *visc. a 100 °C* (aceites) y están sus predictores, la app lo estima, muestra el
   intervalo aproximado del 95 % y te deja usarlo (o no) en la recomendación.
4. **Top de productos equivalentes:** ranking, gráfica, radar y la pestaña
   **📈 Regresión: ¿qué modificar?** (cuánto mover cada predictor de un producto
   recomendado para llegar al valor de la ficha).

En la barra lateral: motor de extracción, método de recomendación, número de resultados y
**Completar huecos del catálogo con regresión** (rellena los productos del catálogo que no
tienen ese dato medido; en el detalle aparecen como `~ valor`).

## 7. Extracción de PDFs: con Claude o sin IA

| Motor | Qué necesitas | Calidad |
|---|---|---|
| **Claude (IA)** | `ANTHROPIC_API_KEY` en `.env` o pegada en la barra lateral | Lee tablas, imágenes y fichas con varios grados NLGI |
| **Local (sin IA)** | nada | Reglas de texto; sirve para probar, revisa los valores |

- Sin API key la app arranca directamente en el motor **Local (sin IA)**: todo lo demás
  (captura manual, regresión, recomendaciones) funciona igual.
- El modelo de Claude por defecto está en `src/reto_multivariado/extraccion.py`
  (`MODELO_CLAUDE`) y se puede cambiar en la barra lateral.
- La key de la API es distinta de la suscripción de Claude/Claude Code: se crea en
  <https://console.anthropic.com/> → *API Keys*.
- Si usas **Claude Code** en tu terminal, puedes abrirlo en la carpeta del repo y pedirle
  "sigue start.md y corre la app": ejecutará estos mismos pasos (te pedirá las llaves).

## 8. Verificar que todo está bien

```bash
uv run pytest -q
```

## Problemas comunes

| Síntoma | Solución |
|---|---|
| `No se encontró ningún catálogo` | Faltan los datos: paso 4 (y revisa `.age/key.txt`). |
| `dvc pull` pide credenciales / 403 | Revisa `.env` y vuelve a correr `uv run ./scripts/setup_dvc_remote.sh`. |
| `'age' no está instalado` | `brew install age` (paso 0). |
| Error de autenticación al extraer con Claude | API key vacía o inválida: cámbiala o usa **Local (sin IA)**. |
| `ModuleNotFoundError` tras un `git pull` | `uv sync`. |
| El puerto 8501 está ocupado | `uv run streamlit run app/streamlit_app.py --server.port 8502` |
