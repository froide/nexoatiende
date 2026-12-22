"""NexoAtiende — regresión lineal múltiple del tiempo medio de atención.

Uso:  python modelo.py
Lee resultados.csv (local o s3://, ver variable NEXO_RESULTADOS), entrena, imprime las
métricas y guarda modelo_nexoatiende.joblib junto a este archivo.
Solo se usan registros aceptados (resultados.csv); errores.json nunca se lee aquí.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

RUTA_DATOS = os.environ.get("NEXO_RESULTADOS", "resultados.csv")
RUTA_MODELO = Path(__file__).resolve().parent / "modelo_nexoatiende.joblib"

OBJETIVO = "tiempo_medio_atencion_min"
ZONAS = ["Centro", "Norte", "Sur"]          # Centro = referencia (primera categoría)
CANALES = ["Presencial", "Web"]             # Presencial = referencia
REQUERIDAS = ["registro_id", "periodo", "zona", "canal", "solicitudes",
              "personal_turno", OBJETIVO, "carga_operativa"]
NUMERICAS = ["solicitudes", "personal_turno", OBJETIVO, "carga_operativa"]
SEMILLA = 42


# ------------------------------------------------------------------ datos
def leer_resultados(ruta: str) -> pd.DataFrame:
    """Lee resultados.csv desde disco o S3 (boto3, credenciales del rol/perfil configurado)."""
    if ruta.startswith("s3://"):
        import boto3

        u = urlparse(ruta)
        cuerpo = boto3.client("s3").get_object(Bucket=u.netloc, Key=u.path.lstrip("/"))["Body"].read()
        return pd.read_csv(io.BytesIO(cuerpo))
    return pd.read_csv(ruta)


def verificar(df: pd.DataFrame) -> pd.DataFrame:
    """Verifica columnas, tipos y nulos; informa por pantalla."""
    faltan = [c for c in REQUERIDAS if c not in df.columns]
    if faltan:
        raise KeyError(f"Faltan columnas en resultados.csv: {', '.join(faltan)}")
    print("Tipos:\n" + df[REQUERIDAS].dtypes.to_string())
    nulos = df[REQUERIDAS].isna().sum()
    print(f"\nNulos por columna: {int(nulos.sum())} en total")
    if nulos.sum():
        print(nulos[nulos > 0].to_string())
    for c in NUMERICAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    antes = len(df)
    df = df.dropna(subset=REQUERIDAS)
    if len(df) < antes:
        print(f"Se descartaron {antes - len(df)} filas con nulos o valores no numéricos.")
    return df


def preparar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Matriz de variables explicativas. Sin identificadores. One-hot con drop_first=True.

    Las categorías están fijadas (ZONAS, CANALES), de modo que el orden de columnas es siempre
    el mismo y la referencia es Centro / Presencial, también al predecir un solo registro.
    No ajusta nada con los datos (no hay escalado), así que no hay fuga de información.
    """
    X = pd.DataFrame({
        "solicitudes": df["solicitudes"].astype(float),
        "personal_turno": df["personal_turno"].astype(float),
        "carga_operativa": df["carga_operativa"].astype(float),
        "mes": (df["periodo"].astype(str).str[5:7].astype(int) if "periodo" in df
                else df["mes"].astype(int)),
        "zona": pd.Categorical(df["zona"], categories=ZONAS),
        "canal": pd.Categorical(df["canal"], categories=CANALES),
    }, index=df.index)
    return pd.get_dummies(X, columns=["zona", "canal"], drop_first=True, dtype=float)


def registro_a_features(solicitudes: float, personal_turno: float, zona: str, canal: str,
                        mes: int, columnas: list[str]) -> pd.DataFrame:
    """Una fila con las mismas columnas y orden del entrenamiento (carga = solicitudes/personal)."""
    fila = pd.DataFrame([{
        "solicitudes": solicitudes, "personal_turno": personal_turno,
        "carga_operativa": solicitudes / personal_turno,
        "mes": mes, "zona": zona, "canal": canal,
    }])
    return preparar_features(fila).reindex(columns=columnas, fill_value=0.0)


def interpretar(nombre: str, coef: float) -> str:
    signo = "aumenta" if coef >= 0 else "disminuye"
    m = f"{abs(coef):.2f}".replace(".", ",")
    base = {
        "solicitudes": "+1 solicitud",
        "personal_turno": "+1 persona de turno",
        "carga_operativa": "+1 solicitud por persona",
        "mes": "+1 mes calendario",
        "zona_Norte": "zona Norte (vs. Centro)",
        "zona_Sur": "zona Sur (vs. Centro)",
        "canal_Web": "canal Web (vs. Presencial)",
    }[nombre]
    return f"{base}: el tiempo {signo} {m} min, con el resto constante"


# ------------------------------------------------------------------ entrenamiento
def entrenar(df: pd.DataFrame) -> dict:
    X = preparar_features(df)
    y = df[OBJETIVO]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEMILLA)

    modelo = LinearRegression().fit(X_tr, y_tr)
    pred = modelo.predict(X_te)
    base = np.full(len(y_te), y_tr.mean())   # línea base: promedio del entrenamiento

    metricas = {
        "MAE": mean_absolute_error(y_te, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
        "R2": r2_score(y_te, pred),
        "MAE_linea_base": mean_absolute_error(y_te, base),
        "n_train": len(X_tr), "n_test": len(X_te),
    }
    coef = pd.DataFrame({"variable": X.columns, "coeficiente": modelo.coef_})
    coef["interpretacion"] = [interpretar(v, c) for v, c in zip(coef["variable"], coef["coeficiente"])]

    prueba = df.loc[X_te.index, ["zona", "canal", "periodo"]].copy()
    prueba["observado"] = y_te.to_numpy()
    prueba["predicho"] = pred

    return {
        "modelo": modelo,
        "columnas": list(X.columns),
        "intercepto": float(modelo.intercept_),
        "coeficientes": coef,
        "metricas": metricas,
        "prueba": prueba.reset_index(drop=True),
        "rangos": {c: (float(df[c].min()), float(df[c].max())) for c in ["solicitudes", "personal_turno"]}
                  | {"mes": (int(X["mes"].min()), int(X["mes"].max()))},
    }


def main() -> None:
    print(f"Leyendo {RUTA_DATOS}")
    df = verificar(leer_resultados(RUTA_DATOS))
    art = entrenar(df)
    m = art["metricas"]

    print(f"\nRegistros: {len(df)} -> entrenamiento {m['n_train']}, prueba {m['n_test']} "
          f"(test_size=0.2, random_state={SEMILLA})")
    print("\nMétricas sobre el conjunto de PRUEBA")
    print(f"  MAE               : {m['MAE']:.2f} min")
    print(f"  RMSE              : {m['RMSE']:.2f} min")
    print(f"  R2                : {m['R2']:.2f}")
    print(f"  MAE línea base    : {m['MAE_linea_base']:.2f} min (predice el promedio del entrenamiento)")
    print(f"\nIntercepto: {art['intercepto']:.4f} min")
    with pd.option_context("display.max_colwidth", None, "display.width", 200):
        print(art["coeficientes"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    joblib.dump(art, RUTA_MODELO)
    print(f"\nModelo guardado en {RUTA_MODELO.name}")


if __name__ == "__main__":
    main()
