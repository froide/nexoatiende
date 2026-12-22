"""NexoAtiende — Panel de operaciones (Streamlit + Plotly).

Consume exclusivamente resultados.csv (registros que superaron la validación).
La ruta puede ser un archivo local o un objeto S3 (s3://bucket/clave).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import streamlit as st

from modelo import RUTA_MODELO, registro_a_features

RUTA_POR_DEFECTO = os.environ.get("NEXO_RESULTADOS", "s3://nexoatiende-salida-872849/salida/resultados.csv")
# Ejemplo S3: s3://nexoatiende-salida-872849/salida/resultados.csv

COLUMNAS = [
    "registro_id", "periodo", "zona", "canal", "solicitudes",
    "personal_turno", "tiempo_medio_atencion_min", "carga_operativa",
]
NUMERICAS = ["solicitudes", "personal_turno", "tiempo_medio_atencion_min", "carga_operativa"]
ORDEN_ZONAS = ["Norte", "Centro", "Sur"]
ORDEN_CANALES = ["Web", "Presencial"]

# Paleta sobria y consistente
COLOR_ZONA = {"Norte": "#4C78A8", "Centro": "#72B7B2", "Sur": "#B279A2"}
COLOR_CANAL = {"Web": "#5B7DB1", "Presencial": "#E0A458"}
COLOR_LINEA = "#4C78A8"
COLOR_OBSERVADO = "#4C78A8"
COLOR_PREDICHO = "#C06C4F"


# ---------------------------------------------------------------- formato chileno
def fmt(valor: float, decimales: int = 0) -> str:
    """12345.678 -> '12.345,68' (miles con punto, decimales con coma)."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


# ---------------------------------------------------------------- carga de datos
def _cliente_s3():
    """Cliente S3. En Streamlit Community Cloud usa los Secrets (sección [aws]); en local o con un
    rol (EC2, SSO, perfil) usa la cadena de credenciales estándar de AWS. Nada va en el código."""
    import boto3  # import perezoso: solo se necesita con S3

    try:
        cfg = st.secrets["aws"]
    except Exception:  # sin archivo de secretos o sin sección [aws]
        cfg = None
    if cfg:
        return boto3.client(
            "s3",
            aws_access_key_id=cfg["aws_access_key_id"],
            aws_secret_access_key=cfg["aws_secret_access_key"],
            region_name=cfg.get("region", "us-east-2"),
        )
    return boto3.client("s3")


def _leer_bytes(ruta: str) -> bytes:
    """Lee bytes desde S3 (boto3, credenciales del rol/perfil configurado) o disco."""
    if ruta.startswith("s3://"):
        u = urlparse(ruta)
        obj = _cliente_s3().get_object(Bucket=u.netloc, Key=u.path.lstrip("/"))
        return obj["Body"].read()
    with open(ruta, "rb") as f:
        return f.read()


@st.cache_data(show_spinner="Cargando datos…")
def cargar_datos(ruta: str) -> pd.DataFrame:
    """Carga resultados.csv desde una ruta local o s3://. Valida columnas y tipos."""
    if ruta.startswith("s3://"):
        df = pd.read_csv(io.BytesIO(_leer_bytes(ruta)))
    else:
        df = pd.read_csv(ruta)

    faltantes = [c for c in COLUMNAS if c not in df.columns]
    if faltantes:
        raise KeyError(", ".join(faltantes))

    for c in NUMERICAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["periodo"] = df["periodo"].astype(str)
    return df.dropna(subset=NUMERICAS)


@st.cache_data(show_spinner=False)
def contar_rechazados(ruta_resultados: str) -> int | None:
    """Cuenta registros en errores.json (mismo directorio). None si no está disponible."""
    ruta = ruta_resultados.rsplit("/", 1)[0] + "/errores.json" if "/" in ruta_resultados else "errores.json"
    try:
        datos = json.loads(_leer_bytes(ruta))
    except Exception:
        return None
    if isinstance(datos, dict):
        for clave in ("errores", "rechazados", "registros"):
            if isinstance(datos.get(clave), list):
                return len(datos[clave])
        return len(datos)
    return len(datos) if isinstance(datos, list) else None


# ---------------------------------------------------------------- lógica
def aplicar_filtros(df: pd.DataFrame, periodos: list[str], zona: str, canal: str) -> pd.DataFrame:
    out = df[df["periodo"].isin(periodos)]
    if zona != "Todas":
        out = out[out["zona"] == zona]
    if canal != "Todos":
        out = out[out["canal"] == canal]
    return out


def _ponderado(df: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    """Tiempo medio ponderado por solicitudes, agrupado."""
    d = df.assign(_tx=df["tiempo_medio_atencion_min"] * df["solicitudes"])
    g = d.groupby(por, as_index=False).agg(
        tx=("_tx", "sum"), solicitudes=("solicitudes", "sum"), personal=("personal_turno", "sum")
    )
    g["tiempo_medio"] = g["tx"] / g["solicitudes"]
    g["carga"] = g["solicitudes"] / g["personal"]
    return g


def calcular_kpis(df: pd.DataFrame) -> dict:
    sol = df["solicitudes"].sum()
    return {
        "solicitudes": sol,
        "tiempo_medio": (df["tiempo_medio_atencion_min"] * df["solicitudes"]).sum() / sol,
        "carga": sol / df["personal_turno"].sum(),
        "observaciones": len(df),
    }


def _estilo(fig: go.Figure, titulo: str, x: str, y: str) -> go.Figure:
    fig.update_layout(
        title=titulo, xaxis_title=x, yaxis_title=y, separators=",.",
        template="plotly_white", margin=dict(t=60, b=40, l=10, r=10),
        legend_title_text="",
    )
    return fig


def construir_graficos(df: pd.DataFrame) -> dict[str, go.Figure]:
    # 1. Evolución mensual
    mes = _ponderado(df, ["periodo"]).sort_values("periodo")
    f1 = px.line(mes, x="periodo", y="solicitudes", markers=True, text="solicitudes",
                 color_discrete_sequence=[COLOR_LINEA])
    f1.update_traces(texttemplate="%{y:,.0f}", textposition="top center")
    f1.update_xaxes(type="category")
    _estilo(f1, "Evolución mensual de solicitudes", "Periodo (AAAA-MM)", "Solicitudes")

    # 2. Tiempo medio ponderado por zona
    zona = _ponderado(df, ["zona"])
    f2 = px.bar(zona, x="zona", y="tiempo_medio", color="zona", text="tiempo_medio",
                color_discrete_map=COLOR_ZONA, category_orders={"zona": ORDEN_ZONAS})
    f2.update_traces(texttemplate="%{y:,.2f} min")
    f2.update_layout(showlegend=False)
    _estilo(f2, "Tiempo medio de atención por zona (ponderado)", "Zona", "Tiempo medio (min)")

    # 3. Carga operativa por zona y canal
    zc = _ponderado(df, ["zona", "canal"])
    f3 = px.bar(zc, x="zona", y="carga", color="canal", barmode="group", text="carga",
                color_discrete_map=COLOR_CANAL,
                category_orders={"zona": ORDEN_ZONAS, "canal": ORDEN_CANALES})
    f3.update_traces(texttemplate="%{y:,.2f}")
    _estilo(f3, "Carga operativa por zona y canal", "Zona", "Carga (solicitudes por persona)")

    # 4. Distribución del tiempo de atención
    f4 = px.histogram(df, x="tiempo_medio_atencion_min", nbins=12, color="canal",
                      color_discrete_map=COLOR_CANAL, category_orders={"canal": ORDEN_CANALES},
                      barmode="overlay", opacity=0.75, text_auto=True)
    _estilo(f4, "Distribución del tiempo de atención por registro", "Tiempo medio (min)", "Observaciones")

    return {"mensual": f1, "tiempo_zona": f2, "carga": f3, "distribucion": f4}


# ---------------------------------------------------------------- modelo de regresión
@st.cache_resource(show_spinner=False)
def cargar_modelo(ruta: str, firma: float) -> dict:
    """Carga el modelo entrenado por modelo.py. `firma` (fecha del archivo) invalida la caché
    si se vuelve a entrenar. Si falla, lanza excepción (que Streamlit no guarda en caché)."""
    return joblib.load(ruta)


def obtener_modelo() -> dict | None:
    """Devuelve el artefacto del modelo o None (con aviso) si no existe o no se puede leer."""
    try:
        return cargar_modelo(str(RUTA_MODELO), RUTA_MODELO.stat().st_mtime)
    except FileNotFoundError:
        st.info(f"Aún no hay modelo entrenado (se esperaba `{RUTA_MODELO.name}`). "
                "Ejecuta `python modelo.py` y recarga esta página.")
    except Exception as e:
        st.warning(f"No se pudo cargar el modelo `{RUTA_MODELO.name}`: {e}. "
                   "Vuelve a ejecutar `python modelo.py`.")
    return None


def grafico_observado_vs_predicho(prueba: pd.DataFrame) -> go.Figure:
    lo = float(min(prueba["observado"].min(), prueba["predicho"].min())) - 1
    hi = float(max(prueba["observado"].max(), prueba["predicho"].max())) + 1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Referencia (predicho = observado)",
                             line=dict(color="#9AA0A6", dash="dash")))
    # segmentos de error: del valor observado (sobre la diagonal) al predicho
    xs, ys = [], []
    for o, p in zip(prueba["observado"], prueba["predicho"]):
        xs += [o, o, None]
        ys += [o, p, None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Error de predicción",
                             line=dict(color="#C9CDD2", width=1)))
    info = prueba["zona"] + " · " + prueba["canal"] + " · " + prueba["periodo"]
    fig.add_trace(go.Scatter(x=prueba["observado"], y=prueba["observado"], mode="markers", name="Observado",
                             text=info, marker=dict(color="white", size=10, line=dict(color=COLOR_OBSERVADO, width=2)),
                             hovertemplate="%{text}<br>Observado: %{x:,.1f} min<extra></extra>"))
    fig.add_trace(go.Scatter(x=prueba["observado"], y=prueba["predicho"], mode="markers", name="Predicho",
                             text=info, marker=dict(color=COLOR_PREDICHO, size=10, symbol="diamond"),
                             hovertemplate="%{text}<br>Observado: %{x:,.1f} min<br>Predicho: %{y:,.1f} min<extra></extra>"))
    fig.update_layout(
        title=f"Observado vs. predicho (conjunto de prueba, n = {len(prueba)})",
        xaxis_title="Tiempo observado (min)", yaxis_title="Tiempo predicho (min)", separators=",.",
        template="plotly_white", margin=dict(t=60, b=40, l=10, r=10), legend_title_text="",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def vista_prediccion() -> None:
    st.subheader("Predicción del tiempo medio de atención")
    art = obtener_modelo()
    if art is None:
        return
    mae = art["metricas"]["MAE"]
    rg = art["rangos"]

    with st.form("form_prediccion"):
        c1, c2 = st.columns(2)
        solicitudes = c1.number_input("Solicitudes", min_value=1, value=int(round(sum(rg["solicitudes"]) / 2)), step=1)
        personal = c2.number_input("Personal de turno", min_value=1, value=int(round(sum(rg["personal_turno"]) / 2)), step=1)
        zona = c1.selectbox("Zona", ORDEN_ZONAS)
        canal = c2.selectbox("Canal", ORDEN_CANALES)
        mes = st.slider("Mes", 1, 12, 3)
        enviado = st.form_submit_button("Estimar")

    if enviado:
        X = registro_a_features(solicitudes, personal, zona, canal, mes, art["columnas"])
        st.session_state["prediccion"] = float(art["modelo"].predict(X)[0])
        st.session_state["fuera_rango"] = (
            not rg["solicitudes"][0] <= solicitudes <= rg["solicitudes"][1]
            or not rg["personal_turno"][0] <= personal <= rg["personal_turno"][1]
            or not rg["mes"][0] <= mes <= rg["mes"][1]
        )

    if "prediccion" in st.session_state:
        pred = st.session_state["prediccion"]
        a, b = st.columns(2)
        a.metric("Predicción del modelo", f"{fmt(pred, 1)} min")
        b.metric("MAE del modelo (prueba)", f"{fmt(mae, 2)} min")
        if pred <= 0:
            st.warning("El modelo entregó un valor no positivo: la combinación está fuera de lo que aprendió.")
        if st.session_state.get("fuera_rango"):
            st.warning("Algún valor está fuera del rango de entrenamiento "
                       f"(solicitudes {fmt(rg['solicitudes'][0])}–{fmt(rg['solicitudes'][1])}, "
                       f"personal {fmt(rg['personal_turno'][0])}–{fmt(rg['personal_turno'][1])}, "
                       f"meses {rg['mes'][0]}–{rg['mes'][1]}): la estimación es una extrapolación.")
    st.caption("Estimación referencial. Modelo entrenado con 60 registros sintéticos; "
               "no representa una operación real. Esta predicción no forma parte de los indicadores observados.")


# ---------------------------------------------------------------- interfaz
def vista_descriptiva(ruta: str, df: pd.DataFrame) -> None:
    periodos_disp = sorted(df["periodo"].unique())
    periodos = st.sidebar.multiselect("Periodo", periodos_disp, default=periodos_disp)
    zona = st.sidebar.selectbox("Zona", ["Todas"] + ORDEN_ZONAS)
    canal = st.sidebar.selectbox("Canal", ["Todos"] + ORDEN_CANALES)
    st.sidebar.caption("Los filtros aplican a la vista descriptiva (indicadores y gráficos observados).")

    filtrado = aplicar_filtros(df, periodos, zona, canal)
    if filtrado.empty:
        st.warning("Los filtros seleccionados no arrojan registros. Ajusta los filtros.")
        return

    k = calcular_kpis(filtrado)
    rech = contar_rechazados(ruta)
    c = st.columns(3)
    c[0].metric("Solicitudes totales", fmt(k["solicitudes"]))
    c[1].metric("Tiempo medio de atención", f"{fmt(k['tiempo_medio'], 2)} min")
    c[2].metric("Carga operativa promedio", f"{fmt(k['carga'], 2)} solicitudes por persona")
    d = st.columns(3)
    d[0].metric("Observaciones", fmt(k["observaciones"]))
    d[1].metric("Registros rechazados", "n/d" if rech is None else fmt(rech),
                help="Total en errores.json; no depende de los filtros. Esos registros no se usan en el panel.")

    g = construir_graficos(filtrado)
    st.plotly_chart(g["mensual"], width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(g["tiempo_zona"], width="stretch")
    b.plotly_chart(g["carga"], width="stretch")
    st.plotly_chart(g["distribucion"], width="stretch")

    st.subheader("Calidad del modelo: observado vs. predicho")
    art = obtener_modelo()
    if art is not None:
        st.plotly_chart(grafico_observado_vs_predicho(art["prueba"]), width="stretch")
        st.caption("Calculado sobre el conjunto de prueba del modelo (no cambia con los filtros). "
                   "Los valores predichos no se usan en ningún indicador.")

    st.caption(
        "Notas: el tiempo medio de atención es un promedio ponderado por solicitudes, "
        "Σ(tiempo × solicitudes) / Σ solicitudes, no un promedio simple. "
        "La carga operativa (Σ solicitudes / Σ personal de turno) no es una tasa temporal: "
        "indica solicitudes por persona, no solicitudes por hora o día."
    )


def main() -> None:
    st.set_page_config(page_title="NexoAtiende — Panel de operaciones", layout="wide")
    st.title("NexoAtiende — Panel de operaciones")
    st.caption("Datos sintéticos con fines académicos. No contienen información personal.")

    ruta = st.sidebar.text_input("Ruta de resultados.csv (local o s3://)", RUTA_POR_DEFECTO).strip()

    try:
        df = cargar_datos(ruta)
    except FileNotFoundError:
        st.error(f"No se encontró el archivo. Ruta esperada: `{ruta}`")
        st.stop()
    except KeyError as e:
        st.error(f"Falta(n) la(s) columna(s) requerida(s) en resultados.csv: {e.args[0]}")
        st.stop()
    except Exception as e:  # S3: clave inexistente, sin credenciales, etc.
        st.error(f"No se pudo leer `{ruta}`: {e}")
        st.stop()

    if df.empty:
        st.warning("El archivo no contiene registros válidos.")
        st.stop()

    st.sidebar.header("Filtros")
    tab_desc, tab_pred = st.tabs(["Panel descriptivo", "Predicción"])
    with tab_desc:
        vista_descriptiva(ruta, df)
    with tab_pred:
        vista_prediccion()


if __name__ == "__main__":
    main()
