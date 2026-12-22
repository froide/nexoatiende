# NexoAtiende — Panel de operaciones

Dashboard Streamlit + Plotly sobre `resultados.csv` (solo registros validados; nunca lee el archivo original ni los rechazados, salvo el *conteo* de `errores.json`). Datos sintéticos.

## Instalación
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución
1. Entrenar el modelo (genera `modelo_nexoatiende.joblib`):
```bash
python modelo.py
```
2. Abrir el dashboard:
```bash
streamlit run app.py
```
Se abre en http://localhost:8501. Si no existe el modelo, la app funciona igual y avisa que falta ejecutar `python modelo.py`.

Con datos de S3 (ambos pasos): `NEXO_RESULTADOS="s3://nexoatiende-salida-872849/salida/resultados.csv" python modelo.py` y lo mismo antes de `streamlit run app.py`.

## Origen de los datos
- **Por defecto:** el objeto de S3 `s3://nexoatiende-salida-872849/salida/resultados.csv` (o lo que indique `NEXO_RESULTADOS`). Para un archivo local, escribe `resultados.csv` en el campo de la barra lateral.
- **Otra ruta o S3:** escríbela en el campo de la barra lateral, o define la variable de entorno:
  ```bash
  NEXO_RESULTADOS="s3://nexoatiende-salida-872849/salida/resultados.csv" streamlit run app.py
  ```
  S3 usa boto3 con el rol/perfil ya configurado (`aws configure`, `AWS_PROFILE`, SSO…). No hay credenciales en el código. `errores.json` se busca en la misma carpeta/prefijo (solo para el conteo; si no existe se muestra "n/d").

> El `resultados.csv` incluido es un **dato de prueba sintético** de 60 filas que reproduce los totales esperados. Reemplázalo por el real o apunta a S3.

## Despliegue en Streamlit Community Cloud (acceso a S3)
La nube de Streamlit no tiene tu perfil de AWS, por eso aparece `Unable to locate credentials`. Hay que darle credenciales por **Secrets**, nunca en el repositorio:

1. En IAM crea un usuario solo para esto (sin consola) con esta política de solo lectura, y genera una clave de acceso:
   ```json
   {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "s3:GetObject",
     "Resource": "arn:aws:s3:::nexoatiende-salida-872849/salida/*"}]}
   ```
2. En share.streamlit.io: la app → Settings → Secrets, pega:
   ```toml
   [aws]
   aws_access_key_id = "..."
   aws_secret_access_key = "..."
   region = "us-east-2"
   ```
3. Guarda y reinicia (Reboot) la app. Si rotas o eliminas la clave en AWS, actualiza el secreto.

El código usa `[aws]` de Secrets si existe y, si no, la cadena estándar de credenciales de AWS (local, perfil, rol).

## Si no hay datos
- Archivo inexistente: el panel muestra la ruta esperada. Verifica la ruta o el nombre del bucket/clave y tus permisos (`s3:GetObject`).
- Falta una columna: el panel indica cuál.
- Filtros sin registros: aparece una advertencia; amplía periodo/zona/canal.

## Indicadores (60 registros válidos)
| Indicador | Fórmula | Valor esperado |
|---|---|---|
| Solicitudes totales | Σ solicitudes | 8.550 |
| Tiempo medio de atención (ponderado) | Σ(tiempo × solicitudes) / Σ solicitudes | 22,28 min |
| Carga operativa promedio | Σ solicitudes / Σ personal_turno | 28,50 solicitudes por persona |
| Observaciones | cantidad de filas | 60 |

## Vistas de la aplicación (con el dato de prueba; verificadas con `streamlit.testing`)
| Vista | Solicitudes | Tiempo medio | Carga | Obs. |
|---|---|---|---|---|
| **General** (todos los filtros) | 8.550 | 22,28 min | 28,50 | 60 |
| **Zona = Centro** | 2.834 | 22,69 min | 28,34 | 18 |
| **Canal = Presencial** | 2.410 | 26,81 min | 28,35 | 18 |

- **General:** 5 tarjetas, línea mensual con marcadores, barras de tiempo por zona (Norte/Centro/Sur), barras agrupadas de carga por zona y canal, e histograma de tiempos.
- **Zona Centro:** el gráfico de tiempo por zona queda con una sola barra, la de carga muestra solo Centro (Web y Presencial) y la línea mensual baja a solo las solicitudes de Centro.
- **Canal Presencial:** el tiempo medio sube (los tiempos presenciales son mayores) y la carga muestra solo barras Presencial. Los valores concretos dependen de los datos; con el CSV real serán distintos.

## Modelo de regresión (modelo.py)
Regresión lineal múltiple de `tiempo_medio_atencion_min`. Variables: solicitudes, personal_turno, carga_operativa, mes (1–12, extraído de `periodo`), zona y canal (one-hot, `drop_first=True`, referencia Centro y Presencial). `registro_id` se excluye: es un identificador único sin relación causal con el tiempo y solo permitiría memorizar filas. Partición 80/20 con `random_state=42` (48 entrenamiento, 12 prueba). Sin escalado, por lo que los coeficientes están en unidades originales. Entrena solo con `resultados.csv` (registros aceptados).

### Métricas (conjunto de prueba, resultados.csv real de S3)
| Métrica | Valor |
|---|---|
| MAE | 2,58 min |
| RMSE | 2,95 min |
| R² | 0,58 |
| MAE línea base (promedio del entrenamiento) | 4,02 min |

El `resultados.csv` local incluido es un dato de prueba inventado: con él se obtiene un ajuste distinto (MAE 3,63; R² −0,17). Las métricas de arriba corresponden a los datos reales leídos de S3.

### Coeficientes (intercepto 13,03 min)
| Variable | Coeficiente | Interpretación (resto constante) |
|---|---|---|
| solicitudes | 0,0667 | +1 solicitud: +0,07 min |
| personal_turno | −0,8415 | +1 persona de turno: −0,84 min |
| carga_operativa | 0,1376 | +1 solicitud por persona: +0,14 min |
| mes | 0,3204 | +1 mes: +0,32 min |
| zona_Norte | −2,2268 | Norte tarda 2,23 min menos que Centro |
| zona_Sur | −1,2083 | Sur tarda 1,21 min menos que Centro |
| canal_Web | −1,3632 | Web tarda 1,36 min menos que Presencial |

`solicitudes`, `personal_turno` y `carga_operativa` están relacionadas entre sí (la carga es su cociente), así que sus coeficientes no deben leerse de forma aislada.

### Limitaciones y mejora prioritaria
1. Solo 60 registros y 12 de prueba: las métricas son inestables y cambian con otra partición.
2. Solo 6 meses (enero–junio): `mes` no captura estacionalidad y fuera de ese rango la estimación es extrapolación (la app lo avisa).
3. Supone relaciones lineales y variables correlacionadas entre sí (colinealidad); no hay datos de variables clave como complejidad del trámite.
Mejora prioritaria: con datos reales, validación cruzada o una partición temporal sobre más periodos, en lugar de una sola partición aleatoria.

## Notas
El tiempo medio es ponderado por solicitudes (no promedio simple ni promedio de promedios). La carga operativa no es una tasa temporal: son solicitudes por persona de turno.
