import json
import os
import re
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults

st.set_page_config(page_title="Pronóstico de demanda", layout="wide")

# ----------------------------------------------------------------------------- archivos
CARPETA = os.path.dirname(os.path.abspath(__file__))
F_SERIE = os.path.join(CARPETA, "serie_modelo.csv")        # obligatorio
F_MODELO = os.path.join(CARPETA, "modelo_sarima.pkl")      # se crea solo si no existe
F_CONFIG = os.path.join(CARPETA, "config.json")            # obligatorio
F_SEGUIMIENTO = os.path.join(CARPETA, "seguimiento.csv")   # se crea al registrar meses
F_VENTAS = os.path.join(CARPETA, "ventas_limpio.csv")      # opcional (pestaña Datos)

for f in (F_SERIE, F_CONFIG):
    if not os.path.exists(f):
        st.error(f"Falta el archivo {os.path.basename(f)} en la carpeta de la app.")
        st.stop()

with open(F_CONFIG) as f:
    CFG = json.load(f)
CFG_TXT = json.dumps(CFG, sort_keys=True)
KG = CFG["kg_por_bolsa"]
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


# ----------------------------------------------------------------------------- funciones
def leer_serie():
    s = pd.read_csv(F_SERIE, index_col=0, parse_dates=True).iloc[:, 0]
    s.name = "toneladas"
    return s.asfreq("MS")


def ajustar(serie):
    return SARIMAX(
        serie,
        order=tuple(CFG["order"]),
        seasonal_order=tuple(CFG["seasonal_order"]),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)


@st.cache_resource
def cargar_modelo(firma_serie):
    """Usa el modelo guardado si está al día con la serie; si no, lo reentrena y lo guarda."""
    if os.path.exists(F_MODELO) and os.path.getmtime(F_MODELO) >= firma_serie:
        try:
            return SARIMAXResults.load(F_MODELO)
        except Exception:
            pass
    res = ajustar(leer_serie())
    res.save(F_MODELO)
    return res


def pronosticar(res, h, nivel):
    fc = res.get_forecast(h)
    ic = fc.conf_int(alpha=1 - nivel / 100)
    return fc.predicted_mean, np.maximum(ic.iloc[:, 0], 0), ic.iloc[:, 1]


def f_prom12(tr, h):
    return np.repeat(tr.iloc[-12:].mean(), h)


def f_prom_est(tr, h, anios=6):
    ref = tr.iloc[-12 * anios:]
    bloque = np.arange(len(ref)) // 12
    desv = ref - ref.groupby(bloque).transform("mean")
    efecto = desv.groupby(desv.index.month).mean()
    idx_f = pd.date_range(tr.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    return tr.iloc[-12:].mean() + efecto.reindex(idx_f.month).values


def metricas(real, pred, train=None, lo=None, hi=None):
    real = pd.Series(np.asarray(real))
    pred = pd.Series(np.asarray(pred))
    err = real - pred
    wape = 100 * err.abs().sum() / real.sum()
    out = {
        "MAE (t)": err.abs().mean(),
        "RMSE (t)": np.sqrt((err ** 2).mean()),
        "WAPE (%)": wape,
        "Precisión (%)": 100 - wape,
        "Sesgo (%)": 100 * err.sum() / real.sum(),
    }
    if train is not None and len(train) > 12:
        out["MASE"] = err.abs().mean() / train.diff(12).abs().mean()
    if lo is not None:
        out["Cobertura IC (%)"] = 100 * ((real >= np.asarray(lo)) & (real <= np.asarray(hi))).mean()
    return out


@st.cache_data(show_spinner="Evaluando el modelo con los últimos meses...")
def evaluar_holdout(firma, cfg_txt, h):
    serie = leer_serie()
    tr, te = serie.iloc[:-h], serie.iloc[-h:]
    res = ajustar(tr)
    fc = res.get_forecast(h)
    ic80, ic95 = fc.conf_int(alpha=0.20), fc.conf_int(alpha=0.05)
    return {
        "tr": tr, "te": te,
        "SARIMA": fc.predicted_mean.values,
        "Promedio 12 meses": f_prom12(tr, h),
        "Promedio 12m + estacional": f_prom_est(tr, h),
        "lo80": np.maximum(ic80.iloc[:, 0].values, 0), "hi80": ic80.iloc[:, 1].values,
        "lo95": np.maximum(ic95.iloc[:, 0].values, 0), "hi95": ic95.iloc[:, 1].values,
    }


@st.cache_data(show_spinner="Validación móvil en curso (puede tardar un minuto)...")
def validacion_movil(firma, cfg_txt, H=12):
    serie = leer_serie()
    fines = pd.date_range("2018-12-01", serie.index[-1] - pd.DateOffset(months=H), freq="6MS")
    filas = []
    for fin in fines:
        tr = serie.loc[:fin]
        te = serie.loc[fin + pd.offsets.MonthBegin(1):].iloc[:H]
        if len(te) < H or len(tr) < 48:
            continue
        preds = {
            "SARIMA": ajustar(tr).forecast(H).values,
            "Promedio 12 meses": f_prom12(tr, H),
            "Promedio 12m + estacional": f_prom_est(tr, H),
        }
        for nombre, p in preds.items():
            filas.append({"corte": fin, "modelo": nombre, **metricas(te.values, p)})
    return pd.DataFrame(filas)


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


def etiqueta(d):
    return f"{MESES[d.month - 1]} {d.year}"


def eje_fechas(ax, fechas, cada=3, rot=45):
    """Eje X con etiquetas como 'Oct 2026'. cada = separación en meses entre etiquetas."""
    fechas = pd.DatetimeIndex(fechas)
    marcas = fechas[(fechas.month - 1) % cada == 0]
    ax.set_xticks(marcas)
    ax.set_xticklabels([etiqueta(d) for d in marcas], rotation=rot, ha="right")



COLS_VENTAS = ["fecha", "cliente", "nota", "bolsas", "peso_kg", "monto"]
COLS_HISTORIAL = ["fecha", "cliente", "nota", "bolsas", "peso_kg", "monto", "precio_bolsa", "precio_kg", "archivo"]


def leer_ventas(limpiar=True):
    """Historial de ventas (una fila por venta). Vacío si todavía no existe el archivo.
    limpiar=True convierte a número las columnas numéricas (textos como 'S/N' pasan a vacío);
    limpiar=False deja el archivo tal cual, para reescribirlo sin perder nada."""
    if not os.path.exists(F_VENTAS):
        return pd.DataFrame(columns=COLS_HISTORIAL).astype({"fecha": "datetime64[ns]"})
    v = pd.read_csv(F_VENTAS, parse_dates=["fecha"])
    if limpiar:
        for c in ["nota", "bolsas", "peso_kg", "monto", "precio_bolsa", "precio_kg"]:
            if c in v.columns:
                v[c] = pd.to_numeric(v[c], errors="coerce")
    return v


def vacio_mes():
    return pd.DataFrame(
        {
            "fecha": pd.Series(dtype="datetime64[ns]"),
            "cliente": pd.Series(dtype="object"),
            "nota": pd.Series(dtype="float64"),
            "bolsas": pd.Series(dtype="float64"),
            "peso_kg": pd.Series(dtype="float64"),
            "monto": pd.Series(dtype="float64"),
        }
    )


def _norm_col(c):
    c = unicodedata.normalize("NFKD", str(c)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", c.lower())


def _destino(c):
    c = _norm_col(c)
    if c == "fecha":
        return "fecha"
    if c == "cliente":
        return "cliente"
    if "nota" in c:
        return "nota"
    if "precio" in c:
        return None
    if "bolsa" in c:
        return "bolsas"
    if c == "peso":
        return "peso_kg"
    if c in ("monto", "bs", "importe", "total"):
        return "monto"
    return None


def leer_archivo_mes(archivo):
    """Lee un Excel o CSV con las ventas del mes (misma estructura que los archivos anuales)."""
    if archivo.name.lower().endswith(".csv"):
        raw = pd.read_csv(archivo, header=None)
    else:
        raw = pd.read_excel(archivo, header=None)
    fila = None
    for i in range(min(15, len(raw))):
        if raw.iloc[i].astype(str).str.strip().str.lower().eq("fecha").any():
            fila = i
            break
    if fila is None:
        raise ValueError("No encontré la fila de encabezados (debe incluir una columna 'Fecha').")
    df = raw.iloc[fila + 1:].copy()
    df.columns = [_destino(c) or f"_x{i}" for i, c in enumerate(raw.iloc[fila])]
    df = df.loc[:, ~df.columns.duplicated()]
    for c in COLS_VENTAS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[COLS_VENTAS].copy()
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    for c in ["nota", "bolsas", "peso_kg", "monto"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["fecha"])                                  # separadores y totales no tienen fecha
    df = df[df[["bolsas", "peso_kg"]].notna().any(axis=1)]
    return df.reset_index(drop=True)


def preparar_ventas(df, inicio, fin, hist):
    """Limpia y valida las ventas ingresadas. Devuelve (tabla limpia, errores, avisos)."""
    errores, avisos = [], []
    if df is None or len(df) == 0:
        return vacio_mes(), ["Agrega al menos una venta."], []
    d = df.copy().dropna(how="all")
    if len(d) == 0:
        return vacio_mes(), ["Agrega al menos una venta."], []

    cl = d["cliente"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True).str.title()
    d["cliente"] = cl.where(~cl.isin(["", "Nan", "None", "<Na>", "Nat"]), np.nan)
    d["fecha"] = pd.to_datetime(d["fecha"], errors="coerce")
    for c in ["nota", "bolsas", "peso_kg", "monto"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["peso_kg"] = d["peso_kg"].fillna(d["bolsas"] * KG)
    d["bolsas"] = d["bolsas"].fillna(d["peso_kg"] / KG)

    if d["fecha"].isna().any():
        errores.append(f"{int(d['fecha'].isna().sum())} fila(s) sin fecha válida.")
    else:
        dias = d["fecha"].dt.normalize()
        fuera = int(((dias < inicio) | (dias > fin)).sum())
        if fuera:
            errores.append(f"{fuera} fila(s) con fecha fuera de {etiqueta(inicio)}.")
    if d["cliente"].isna().any():
        errores.append(f"{int(d['cliente'].isna().sum())} fila(s) sin cliente.")
    if d["peso_kg"].isna().any() or (d["peso_kg"] <= 0).any():
        errores.append("Hay filas sin cantidad: indica las bolsas o el peso (mayor que 0).")

    notas = d["nota"].dropna()
    if notas.duplicated().any():
        rep = [int(x) for x in sorted(notas[notas.duplicated()].unique())]
        errores.append(f"Número de nota repetido dentro del mes: {rep[:8]}.")
    if len(hist) and notas.isin(hist["nota"].dropna()).any():
        ya = [int(x) for x in sorted(notas[notas.isin(hist["nota"].dropna())].unique())]
        errores.append(f"Estas notas ya existen en el historial: {ya[:8]}.")

    if d["nota"].isna().any():
        avisos.append("Hay ventas sin número de nota.")
    if len(notas) and len(hist) and hist["nota"].notna().any():
        ultima = hist["nota"].max()
        if notas.min() != ultima + 1:
            avisos.append(f"La numeración no continúa: última nota registrada {int(ultima)}, "
                          f"primera de este mes {int(notas.min())}.")
        faltan = int((notas.sort_values().diff().dropna() - 1).clip(lower=0).sum())
        if faltan:
            avisos.append(f"Faltan {faltan} número(s) de nota dentro del mes: revisa que no falten ventas.")
    desv = ((d["peso_kg"] - d["bolsas"] * KG).abs() > 1).sum()
    if desv:
        avisos.append(f"{int(desv)} fila(s) con peso distinto de bolsas × {KG} kg (otra presentación o error).")
    if d["monto"].isna().any():
        avisos.append("Hay ventas sin monto: no se calculará su precio por kg.")
    if len(hist):
        nuevos = sorted(set(d["cliente"].dropna()) - set(hist["cliente"].dropna()))
        if nuevos:
            avisos.append("Clientes que no están en el historial: " + ", ".join(nuevos[:6]) +
                          ". Verifica que no sean errores de escritura.")
    return d, errores, avisos


def guardar_mes(siguiente, total_t, detalle, pron, bajo, alto, serie_actual):
    """Escribe el mes en el historial de ventas, la serie del modelo y el seguimiento."""
    if detalle is not None and len(detalle):
        nuevas = detalle.copy()
        nuevas["precio_bolsa"] = nuevas["monto"] / nuevas["bolsas"]
        nuevas["precio_kg"] = nuevas["monto"] / nuevas["peso_kg"]
        nuevas["archivo"] = f"app {siguiente.strftime('%Y-%m')}"
        nuevas = nuevas[COLS_HISTORIAL]
        hist = leer_ventas(limpiar=False)
        todo = nuevas if len(hist) == 0 else pd.concat([hist, nuevas], ignore_index=True)
        todo = todo.sort_values("fecha", kind="stable").reset_index(drop=True)
        todo.to_csv(F_VENTAS, index=False)

    fila = pd.DataFrame([{"mes": siguiente.strftime("%Y-%m-%d"), "pronostico": pron,
                          "bajo80": bajo, "alto80": alto, "real": total_t}])
    if os.path.exists(F_SEGUIMIENTO):
        fila = pd.concat([pd.read_csv(F_SEGUIMIENTO), fila])
    fila.to_csv(F_SEGUIMIENTO, index=False)

    nueva = pd.concat([serie_actual, pd.Series([total_t], index=[siguiente])])
    nueva.name = "toneladas"
    nueva.to_csv(F_SERIE, header=True, index_label="fecha")


# ----------------------------------------------------------------------------- datos y modelo
serie = leer_serie()
firma = os.path.getmtime(F_SERIE)
modelo = cargar_modelo(firma)

st.sidebar.header("Parámetros")
horizonte = st.sidebar.slider("Meses a pronosticar", 3, 24, 12)
nivel = st.sidebar.radio("Intervalo de confianza", [80, 95], horizontal=True)
unidad = st.sidebar.radio("Unidad", ["Toneladas", "Bolsas (50 kg)"])
dec = 0 if unidad.startswith("Bolsas") else 1
u_corta = "bolsas" if unidad.startswith("Bolsas") else "t"


def u(x):
    return x * 1000 / KG if unidad.startswith("Bolsas") else x


st.sidebar.markdown("---")
st.sidebar.caption(
    f"Modelo SARIMA{tuple(CFG['order'])}{tuple(CFG['seasonal_order'])}\n\n"
    f"Datos: {serie.index[0].strftime('%m/%Y')} a {serie.index[-1].strftime('%m/%Y')} "
    f"({len(serie)} meses)\n\n1 bolsa = {KG} kg"
)

st.title("Pronóstico de demanda")

t_pron, t_hist, t_est, t_des, t_seg, t_dat = st.tabs(
    ["Pronóstico", "Histórico", "Estacionalidad", "Desempeño del modelo", "Seguimiento", "Datos"]
)

# ============================================================================= PRONÓSTICO
with t_pron:
    media, lo, hi = pronosticar(modelo, horizonte, nivel)
    idx = media.index
    ref_simple = f_prom_est(serie, horizonte)
    anio_ant = serie.reindex(idx - pd.DateOffset(years=1))

    tabla = pd.DataFrame(
        {
            "Pronóstico": u(media.values),
            f"Mínimo {nivel}%": u(lo.values),
            f"Máximo {nivel}%": u(hi.values),
            "Referencia simple": u(ref_simple),
            "Mismo mes año anterior": u(anio_ant.values),
        },
        index=idx,
    )
    tabla["Variación vs año anterior (%)"] = 100 * (tabla["Pronóstico"] / tabla["Mismo mes año anterior"] - 1)

    total = tabla["Pronóstico"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Total {horizonte} meses ({u_corta})", f"{total:,.0f}")
    c2.metric(f"Promedio mensual ({u_corta})", f"{tabla['Pronóstico'].mean():,.0f}")
    if anio_ant.notna().all():
        var = 100 * (total / tabla["Mismo mes año anterior"].sum() - 1)
        c3.metric("Vs mismos meses del año anterior", f"{var:+.1f}%")
    else:
        c3.metric("Vs año anterior", "n/d")
    c4.metric("Mes más alto / más bajo",
              f"{MESES[tabla['Pronóstico'].idxmax().month - 1]} / {MESES[tabla['Pronóstico'].idxmin().month - 1]}")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    hist = serie.iloc[-36:]
    ax.plot(hist.index, u(hist.values), color="black", lw=2, label="Real")
    ax.plot(idx, tabla["Pronóstico"], color="tab:green", lw=2.5, marker="o", label="Pronóstico")
    ax.plot(idx, tabla["Referencia simple"], color="tab:orange", lw=1.5, ls="--", label="Referencia simple")
    ax.fill_between(idx, tabla.iloc[:, 1], tabla.iloc[:, 2], color="tab:green", alpha=0.2, label=f"Intervalo {nivel}%")
    ax.axvline(idx[0], color="gray", ls=":")
    ax.set_ylabel(unidad)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", ncol=4)
    ax.set_title("Últimos 36 meses reales y pronóstico")
    eje_fechas(ax, hist.index.append(idx), cada=3)
    mostrar(fig)

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.subheader("Detalle por mes")
        t = tabla.copy()
        t.index = [etiqueta(d) for d in t.index]
        t = t.round(dec)
        t["Variación vs año anterior (%)"] = tabla["Variación vs año anterior (%)"].round(1).values
        st.dataframe(t, height=(len(t) + 1) * 35 + 3)
        st.download_button("Descargar pronóstico (CSV)", t.to_csv().encode("utf-8"),
                           file_name="pronostico.csv", mime="text/csv")
    with col_b:
        st.subheader("Comparación con el año anterior")
        comp = tabla.dropna(subset=["Mismo mes año anterior"]).iloc[:12]
        if len(comp):
            fig, ax = plt.subplots(figsize=(6, 4))
            x = np.arange(len(comp))
            ax.bar(x - 0.2, comp["Mismo mes año anterior"], 0.4, color="lightgray", label="Año anterior")
            ax.bar(x + 0.2, comp["Pronóstico"], 0.4, color="tab:green", label="Pronóstico")
            ax.set_xticks(x)
            ax.set_xticklabels([MESES[d.month - 1] for d in comp.index])
            ax.set_ylabel(unidad)
            ax.legend()
            ax.grid(alpha=0.3, axis="y")
            mostrar(fig)
        else:
            st.write("No hay datos del año anterior para esos meses.")

    st.info(
        "**Cómo usarlo:** el valor central sirve de referencia. Para evitar faltantes planifica con el "
        "máximo del intervalo; el mínimo es lo que casi seguro se vende. El total del período es más "
        "estable que cada mes por separado. La *referencia simple* es el nivel de los últimos 12 meses "
        "más el efecto estacional: si coincide con el modelo, el pronóstico es robusto."
    )

# ============================================================================= HISTÓRICO
with t_hist:
    st.caption("Serie con abril y mayo de 2020 (COVID) suavizados, tal como se usó para entrenar el modelo.")
    d = serie.to_frame("t")
    d["anio"] = d.index.year
    anual = d.groupby("anio")["t"].agg(total="sum", meses="count", promedio="mean")
    completo = anual["meses"] == 12
    anual["var"] = np.where(completo & completo.shift(1, fill_value=False), anual["total"].pct_change() * 100, np.nan)

    col_a, col_b = st.columns([3, 2])
    with col_a:
        fig, ax = plt.subplots(figsize=(8, 4))
        colores = ["tab:blue" if c else "lightsteelblue" for c in completo]
        ax.bar(anual.index.astype(str), u(anual["total"]), color=colores)
        ax.set_ylabel(f"Total anual ({unidad})")
        ax.set_title("Demanda total por año (claro = año incompleto)")
        ax.tick_params(axis="x", rotation=60)
        ax.grid(alpha=0.3, axis="y")
        mostrar(fig)
    with col_b:
        ta = pd.DataFrame({
            "Meses": anual["meses"],
            f"Total ({u_corta})": u(anual["total"]).round(0),
            f"Promedio mensual ({u_corta})": u(anual["promedio"]).round(dec),
            "Var. vs año anterior (%)": anual["var"].round(1),
        })
        ta.index = ta.index.astype(str)
        st.dataframe(ta, height=380)

    st.subheader("Mapa de calor: año × mes")
    piv = d.assign(mes=d.index.month).pivot(index="anio", columns="mes", values="t")
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow(u(piv.values), aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(12))
    ax.set_xticklabels(MESES)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    vals = u(piv.values)
    vmax = np.nanmax(vals)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if not np.isnan(vals[i, j]):
                ax.text(j, i, f"{vals[i, j]:,.0f}", ha="center", va="center", fontsize=7,
                        color="white" if vals[i, j] > 0.6 * vmax else "black")
    fig.colorbar(im, ax=ax, label=unidad)
    mostrar(fig)

    st.subheader("Curva mensual por año")
    anios = list(piv.index)
    elegidos = st.multiselect("Años a resaltar (vacío = todos)", anios, default=anios[-2:])
    cmap = plt.get_cmap("tab20", len(anios))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, a in enumerate(anios):
        if not elegidos:
            ax.plot(range(1, 13), u(piv.loc[a].values), color=cmap(i), lw=1.5, marker="o", ms=3, label=str(a))
        elif a in elegidos:
            ax.plot(range(1, 13), u(piv.loc[a].values), color=cmap(i), lw=3, marker="o", ms=5, label=str(a), zorder=3)
        else:
            ax.plot(range(1, 13), u(piv.loc[a].values), color="lightgray", lw=1, zorder=1)
    ax.plot(range(1, 13), u(piv.mean().values), color="red", lw=3.5, ls="--", marker="s", label="Promedio", zorder=10)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MESES)
    ax.set_ylabel(unidad)
    ax.grid(alpha=0.3)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", ncol=2, fontsize=8)
    mostrar(fig)

# ============================================================================= ESTACIONALIDAD
with t_est:
    if len(serie) >= 36:
        stl = STL(serie, period=12, robust=True).fit()
        fuerza = max(0.0, 1 - stl.resid.var() / (stl.seasonal + stl.resid).var())
        efecto = stl.seasonal.groupby(stl.seasonal.index.month).mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Fuerza estacional (0 a 1)", f"{fuerza:.2f}")
        c2.metric("Mes más fuerte", MESES[int(efecto.idxmax()) - 1])
        c3.metric("Mes más débil", MESES[int(efecto.idxmin()) - 1])

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(MESES, u(efecto.values), color=["tab:green" if v >= 0 else "tab:red" for v in efecto.values])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel(f"Efecto sobre el nivel ({unidad})")
        ax.set_title("Efecto estacional promedio por mes")
        ax.grid(alpha=0.3, axis="y")
        mostrar(fig)

        fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
        axs[0].plot(stl.trend.index, u(stl.trend), color="tab:blue")
        axs[0].set_title("Tendencia (nivel de fondo)")
        axs[1].plot(stl.seasonal.index, u(stl.seasonal), color="tab:green")
        axs[1].set_title("Componente estacional")
        axs[2].plot(stl.resid.index, u(stl.resid), color="tab:gray")
        axs[2].set_title("Residuo (lo que no explican ni nivel ni estación)")
        for a in axs:
            a.grid(alpha=0.3)
        plt.tight_layout()
        mostrar(fig)
        nivel_est = "floja" if fuerza < 0.3 else ("moderada" if fuerza < 0.5 else "marcada")
        st.info(
            f"La estacionalidad es {nivel_est} (fuerza {fuerza:.2f}). Los meses extremos se alejan hasta "
            "un 10 % del nivel, pero el mes explica una parte pequeña de la variación: pesa más el nivel "
            "de cada año. Fuerza < 0.3 = floja; entre 0.3 y 0.5 = moderada; > 0.5 = marcada. "
            "Los gráficos de descomposición reflejan también la mayor volatilidad reciente."
        )
    else:
        st.write("Se necesitan al menos 36 meses de datos.")

# ============================================================================= DESEMPEÑO
with t_des:
    st.subheader("Prueba con los últimos meses")
    h = st.slider("Meses reservados para la prueba (el modelo se reentrena sin ellos)", 6, 24, 12)
    ev = evaluar_holdout(firma, CFG_TXT, h)
    te, tr = ev["te"], ev["tr"]
    filas = {n: metricas(te.values, ev[n], tr) for n in ["SARIMA", "Promedio 12 meses", "Promedio 12m + estacional"]}
    filas["SARIMA"]["Cobertura IC (%)"] = metricas(te.values, ev["SARIMA"], tr, ev["lo80"], ev["hi80"])["Cobertura IC (%)"]
    mt = pd.DataFrame(filas).T
    ref = mt.loc["Promedio 12 meses", "MAE (t)"]
    mt["Mejora vs promedio 12m (%)"] = 100 * (1 - mt["MAE (t)"] / ref)
    st.dataframe(mt.round(2))
    st.caption("Cobertura IC: % de meses reales dentro del intervalo de 80 % (debería rondar 80). "
               "Sesgo negativo = el modelo pronostica de más. MASE < 1 = supera repetir el año anterior.")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(te.index, u(te.values), color="black", lw=2.5, label="Real")
    ax.plot(te.index, u(ev["SARIMA"]), color="tab:green", lw=2, marker="o", label="SARIMA")
    ax.plot(te.index, u(ev["Promedio 12 meses"]), color="tab:orange", ls="--", label="Promedio 12 meses")
    ax.fill_between(te.index, u(ev["lo80"]), u(ev["hi80"]), color="tab:green", alpha=0.2, label="Intervalo 80%")
    ax.set_ylabel(unidad)
    ax.grid(alpha=0.3)
    ax.legend(ncol=4)
    ax.set_title("Pronóstico vs. real en los meses de prueba")
    eje_fechas(ax, te.index, cada=1 if len(te) <= 12 else 2)
    mostrar(fig)

    det = pd.DataFrame({"Real": u(te.values), "Pronóstico": u(ev["SARIMA"])}, index=te.index)
    det["Error"] = det["Real"] - det["Pronóstico"]
    det["Error (%)"] = 100 * det["Error"] / det["Real"]
    det.index = [etiqueta(d) for d in det.index]
    st.dataframe(det.round(1), height=(len(det) + 1) * 35 + 3)

    st.subheader("Validación móvil (varios cortes en el tiempo)")
    st.write("Reentrena el modelo en distintas fechas y pronostica 12 meses cada vez. "
             "Es la medida más representativa del error típico.")
    if st.button("Ejecutar validación móvil"):
        st.session_state["vm"] = True
    if st.session_state.get("vm"):
        vm = validacion_movil(firma, CFG_TXT)
        if len(vm):
            prom = vm.groupby("modelo")[["MAE (t)", "RMSE (t)", "WAPE (%)", "Precisión (%)", "Sesgo (%)"]].mean()
            st.dataframe(prom.sort_values("MAE (t)").round(2))
            pv = vm.pivot(index="corte", columns="modelo", values="MAE (t)")
            fig, ax = plt.subplots(figsize=(11, 4))
            for c in pv.columns:
                ax.plot(pv.index, pv[c], marker="o", label=c)
            ax.set_ylabel("MAE (t)")
            ax.set_title("Error por fecha de corte")
            eje_fechas(ax, pv.index, cada=1)
            ax.grid(alpha=0.3)
            ax.legend()
            mostrar(fig)
        else:
            st.write("No hay suficientes datos para la validación móvil.")

    st.subheader("Diagnóstico del modelo ajustado")
    col_a, col_b = st.columns(2)
    with col_a:
        pa = pd.DataFrame({"Coeficiente": modelo.params, "p-valor": modelo.pvalues}).round(3)
        st.write("Parámetros")
        st.dataframe(pa)
        lb = acorr_ljungbox(modelo.resid.iloc[13:], lags=[12, 24])
        lb.index = ["12 rezagos", "24 rezagos"]
        st.write("Ljung-Box de residuos (p > 0.05 = no queda estructura sin explicar)")
        st.dataframe(lb.round(3))
    with col_b:
        fig, axs = plt.subplots(2, 1, figsize=(6, 5))
        axs[0].plot(modelo.resid.iloc[13:], color="tab:gray")
        axs[0].axhline(0, color="black", lw=0.8)
        axs[0].set_title("Residuos del modelo")
        plot_acf(modelo.resid.iloc[13:], lags=24, ax=axs[1], title="ACF de residuos")
        plt.tight_layout()
        mostrar(fig)

# ============================================================================= SEGUIMIENTO
with t_seg:
    st.write("Cada vez que cierra un mes, registra las ventas reales. La app guarda lo que el modelo había "
             "pronosticado para ese mes, lo compara, actualiza el historial de clientes y reentrena con el dato nuevo.")
    siguiente = serie.index[-1] + pd.offsets.MonthBegin(1)
    fin_mes = siguiente + pd.offsets.MonthEnd(0)
    hist = leer_ventas()

    for k, v0 in (("df_mes", None), ("ed_ver", 0), ("up_ver", 0)):
        if k not in st.session_state:
            st.session_state[k] = vacio_mes() if k == "df_mes" else v0

    st.subheader(f"Registrar el mes de {etiqueta(siguiente)}")
    modo = st.radio("Cómo registrar el mes",
                    ["Con detalle de ventas (recomendado)", "Solo el total del mes (toneladas)"],
                    horizontal=True)

    detalle, errores, avisos, total_t = None, [], [], 0.0

    if modo.startswith("Solo"):
        total_t = st.number_input("Demanda real del mes (toneladas)", min_value=0.0, value=0.0, step=1.0)
        st.caption(f"= {total_t * 1000 / KG:,.0f} bolsas. Con esta opción la pestaña Datos no se actualiza "
                   "con clientes ni precios de ese mes.")
        if total_t <= 0:
            errores.append("Ingresa las toneladas reales (mayor que 0).")
    else:
        if len(hist) and hist["nota"].notna().any():
            st.caption(f"Última nota en el historial: {int(hist['nota'].max())}. "
                       f"Las fechas deben estar entre el {siguiente.strftime('%d/%m/%Y')} y el {fin_mes.strftime('%d/%m/%Y')}.")
        elif not len(hist):
            st.info("No se encontró ventas_limpio.csv en la carpeta de la app: el historial de clientes "
                    "empezará con los meses registrados desde aquí.")

        subido = st.file_uploader("Opcional: subir el Excel o CSV de ventas del mes",
                                  type=["xls", "xlsx", "csv"], key=f"up_{st.session_state['up_ver']}")
        if subido is not None and st.session_state.get("up_nombre") != (subido.name, st.session_state["up_ver"]):
            try:
                st.session_state["df_mes"] = leer_archivo_mes(subido)
                st.session_state["ed_ver"] += 1
                st.session_state["up_nombre"] = (subido.name, st.session_state["up_ver"])
                st.success(f"Se cargaron {len(st.session_state['df_mes'])} ventas. Revísalas abajo antes de guardar.")
            except Exception as e:
                st.error(f"No pude leer el archivo: {e}")

        st.write("Ventas del mes (agrega filas con el signo + al final de la tabla; si indicas solo bolsas "
                 f"o solo peso, el otro se calcula con {KG} kg por bolsa):")
        editado = st.data_editor(
            st.session_state["df_mes"],
            num_rows="dynamic",
            key=f"ed_{st.session_state['ed_ver']}",
            column_config={
                "fecha": st.column_config.DateColumn("Fecha", format="DD/MM/YYYY"),
                "cliente": st.column_config.TextColumn("Cliente"),
                "nota": st.column_config.NumberColumn("Nro. nota", step=1, format="%d"),
                "bolsas": st.column_config.NumberColumn("Bolsas", min_value=0),
                "peso_kg": st.column_config.NumberColumn("Peso (kg)", min_value=0),
                "monto": st.column_config.NumberColumn("Monto (Bs)", min_value=0),
            },
        )
        detalle, errores, avisos = preparar_ventas(editado, siguiente, fin_mes, hist)
        total_t = detalle["peso_kg"].sum() / 1000 if len(detalle) else 0.0

    # --- vista previa del mes frente al pronóstico
    m1, l1, h1 = pronosticar(modelo, 1, 80)
    pron_mes, bajo_mes, alto_mes = float(m1.iloc[0]), float(l1.iloc[0]), float(h1.iloc[0])

    for e in errores:
        st.error(e)
    for a in avisos:
        st.warning(a)

    if total_t > 0 and (detalle is None or not errores):
        if detalle is not None and len(detalle):
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Toneladas", f"{total_t:,.1f}")
            c2.metric("Bolsas", f"{detalle['bolsas'].sum():,.0f}")
            c3.metric("Pedidos", f"{len(detalle)}")
            c4.metric("Clientes", f"{detalle['cliente'].nunique()}")
            kg_tot = detalle["peso_kg"].sum()
            monto_ok = detalle["monto"].notna().all() and detalle["monto"].sum() > 0
            c5.metric("Bs por kg", f"{detalle['monto'].sum() / kg_tot:,.2f}" if monto_ok else "n/d")
            top = (detalle.groupby("cliente")["peso_kg"].sum().sort_values(ascending=False) / 1000).head(5)
            st.caption("Mayores clientes del mes (t): " + " · ".join(f"{c}: {v:.1f}" for c, v in top.items()))
        dentro = bajo_mes <= total_t <= alto_mes
        st.write(f"**Pronóstico del modelo para {etiqueta(siguiente)}:** {pron_mes:,.1f} t "
                 f"(intervalo 80 %: {bajo_mes:,.1f} a {alto_mes:,.1f} t). "
                 f"El real, {total_t:,.1f} t, queda **{'dentro' if dentro else 'fuera'}** del intervalo.")

    puede = (not errores) and total_t > 0
    if st.button("Guardar y reentrenar", disabled=not puede):
        guardar_mes(siguiente, float(total_t), detalle, pron_mes, bajo_mes, alto_mes, serie)
        st.session_state["df_mes"] = vacio_mes()
        st.session_state["ed_ver"] += 1
        st.session_state["up_ver"] += 1
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.subheader("Historial de seguimiento")
    if os.path.exists(F_SEGUIMIENTO):
        seg = pd.read_csv(F_SEGUIMIENTO, parse_dates=["mes"])
        seg["error"] = seg["real"] - seg["pronostico"]
        seg["error_pct"] = 100 * seg["error"] / seg["real"]
        seg["dentro80"] = (seg["real"] >= seg["bajo80"]) & (seg["real"] <= seg["alto80"])
        sesgo = 100 * seg["error"].sum() / seg["real"].sum()
        ultimos = seg.tail(3)
        if len(ultimos) == 3 and not ultimos["dentro80"].any():
            st.error("Los últimos 3 meses cayeron fuera del intervalo de 80 %: el nivel de la demanda "
                     "cambió. Conviene reentrenar con una ventana más reciente desde el notebook.")
        elif not ultimos["dentro80"].all():
            st.warning("Hay meses recientes fuera del intervalo de 80 %. Vigila el próximo cierre.")
        else:
            st.success("Los últimos meses registrados están dentro del intervalo esperado.")
        m1_, m2_, m3_ = st.columns(3)
        m1_.metric("Meses registrados", len(seg))
        m2_.metric("Sesgo acumulado", f"{sesgo:+.1f}%")
        m3_.metric("Dentro del intervalo 80%", f"{100 * seg['dentro80'].mean():.0f}%")
        ver = seg.copy()
        ver["mes"] = ver["mes"].map(etiqueta)
        ver = ver.rename(columns={"pronostico": "Pronóstico (t)", "bajo80": "Mín 80% (t)",
                                  "alto80": "Máx 80% (t)", "real": "Real (t)", "error": "Error (t)",
                                  "error_pct": "Error (%)", "dentro80": "Dentro 80%"})
        st.dataframe(ver.round(1).set_index("mes"))
    else:
        st.write("Aún no hay meses registrados.")

# ============================================================================= DATOS
with t_dat:
    st.subheader("Serie mensual usada por el modelo")
    sm = serie.to_frame("Toneladas")
    sm["Bolsas (50 kg)"] = sm["Toneladas"] * 1000 / KG
    sm.index = [etiqueta(d) for d in sm.index]
    st.dataframe(sm.round(1), height=300)
    st.download_button("Descargar serie (CSV)", sm.round(1).to_csv().encode("utf-8"),
                       file_name="serie_mensual.csv", mime="text/csv")

    v = leer_ventas().dropna(subset=["fecha"])
    if len(v):
        st.subheader("Clientes y ventas")
        fin = v["fecha"].max()
        anios_v = sorted(v["fecha"].dt.year.unique(), reverse=True)
        opciones = ["Últimos 12 meses", "Último mes registrado", "Últimos 3 meses", "Todo el historial"] + \
                   [f"Año {a}" for a in anios_v]
        per = st.selectbox("Período", opciones)
        if per.startswith("Año"):
            sel = v[v["fecha"].dt.year == int(per.split()[1])]
        elif per == "Todo el historial":
            sel = v
        else:
            n_m = {"Últimos 12 meses": 12, "Último mes registrado": 1, "Últimos 3 meses": 3}[per]
            sel = v[v["fecha"] >= (fin.to_period("M") - (n_m - 1)).start_time]

        kg = sel["peso_kg"].sum()
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Pedidos", f"{len(sel):,}")
        c2.metric("Clientes activos", f"{sel['cliente'].nunique():,}")
        c3.metric(f"Volumen ({u_corta})", f"{u(kg / 1000):,.{dec}f}")
        c4.metric("Monto (Bs)", f"{sel['monto'].sum():,.0f}")
        c5.metric("Bs por kg", f"{sel['monto'].sum() / kg:,.2f}" if kg > 0 and sel["monto"].notna().any() else "n/d")
        st.caption(f"Datos hasta {fin.strftime('%d/%m/%Y')}. "
                   f"Ventas registradas desde la app: {int(v['archivo'].astype(str).str.startswith('app').sum())}.")

        g = sel.groupby("cliente").agg(kg=("peso_kg", "sum"), pedidos=("peso_kg", "size"),
                                       monto=("monto", "sum")).sort_values("kg", ascending=False)
        if len(g) and g["kg"].sum() > 0:
            g["part"] = 100 * g["kg"] / g["kg"].sum()
            top10 = g.head(10)
            col_a, col_b = st.columns([3, 2])
            with col_a:
                tt = pd.DataFrame({
                    f"Volumen ({u_corta})": u(top10["kg"] / 1000).round(dec),
                    "Participación (%)": top10["part"].round(1),
                    "Pedidos": top10["pedidos"],
                    "Monto (Bs)": top10["monto"].round(0),
                })
                st.write(f"Principales clientes · los 5 mayores concentran el {g['part'].head(5).sum():.0f}% del volumen")
                st.dataframe(tt)
            with col_b:
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.barh(top10.index[::-1], u(top10["kg"].values[::-1] / 1000), color="tab:blue")
                ax.set_xlabel(unidad)
                ax.grid(alpha=0.3, axis="x")
                mostrar(fig)

        st.subheader("Evolución mensual de pedidos y clientes")
        mm = v.groupby(v["fecha"].dt.to_period("M").dt.start_time).agg(
            kg=("peso_kg", "sum"), pedidos=("peso_kg", "size"), clientes=("cliente", "nunique"),
            monto=("monto", "sum"))
        fig, ax = plt.subplots(figsize=(11, 3.8))
        rec = mm.iloc[-36:]
        ax.plot(rec.index, rec["pedidos"], marker="o", ms=3, label="Pedidos", color="tab:blue")
        ax.plot(rec.index, rec["clientes"], marker="o", ms=3, label="Clientes activos", color="tab:orange")
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title("Últimos 36 meses")
        eje_fechas(ax, rec.index, cada=3)
        mostrar(fig)
        tm = pd.DataFrame({
            f"Volumen ({u_corta})": u(mm["kg"] / 1000).round(dec),
            "Pedidos": mm["pedidos"],
            "Clientes": mm["clientes"],
            "Bs por kg": (mm["monto"] / mm["kg"]).round(2),
        }).iloc[-12:]
        tm.index = [etiqueta(d) for d in tm.index]
        st.dataframe(tm)

        if "precio_kg" in v.columns:
            pk = v.groupby(v["fecha"].dt.year)["precio_kg"].median()
            fig, ax = plt.subplots(figsize=(9, 3.5))
            ax.plot(pk.index, pk.values, marker="o", color="tab:purple")
            ax.set_ylabel("Bs por kg (mediana)")
            ax.set_title("Precio por kg por año")
            ax.grid(alpha=0.3)
            mostrar(fig)

        st.subheader("Detalle de ventas del período")
        det = sel.sort_values("fecha", ascending=False)[["fecha", "cliente", "nota", "bolsas", "peso_kg", "monto"]].copy()
        det["fecha"] = det["fecha"].dt.strftime("%d/%m/%Y")
        st.dataframe(det, height=300)
        st.download_button("Descargar historial completo de ventas (CSV)",
                           v.to_csv(index=False).encode("utf-8"),
                           file_name="ventas_limpio.csv", mime="text/csv")
    else:
        st.caption("Para ver clientes y precios, copia `ventas_limpio.csv` en la carpeta de la app "
                   "o registra un mes con detalle en la pestaña Seguimiento.")
