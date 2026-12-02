"""Web del asistente de merma para fruterías.  Ejecutar: streamlit run app.py"""
import time

import pandas as pd
import streamlit as st

from inferencia import ErrorApp, SistemaMerma, abrir_imagen

st.set_page_config(page_title="Clasificador de fruta", page_icon="🍎", layout="wide")

AVISOS = {"mantener": (st.success, "✅"), "retirar": (st.error, "⛔"),
          "revisar": (st.warning, "🔎")}


@st.cache_resource(show_spinner="Cargando los modelos…")
def cargar_sistema():
    inicio = time.perf_counter()
    sistema = SistemaMerma()
    return sistema, time.perf_counter() - inicio


def barras(probabilidades):
    st.bar_chart(
        pd.DataFrame({"probabilidad": list(probabilidades.values())},
                     index=list(probabilidades)),
        horizontal=True, height=60 + 40 * len(probabilidades),
    )


st.title("🍎 Clasificador de fruta")
st.write("Suba fotos de fruta: se identifica cuál es, si está buena o mala y qué hacer.")

try:
    sistema, segundos_carga = cargar_sistema()
except ErrorApp as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Sobre el clasificador")
    st.write("**Frutas:** " + ", ".join(sistema.tipo.clases))
    st.write("**Estado** (buena o mala): " + ", ".join(sorted(sistema.frutas_con_estado)))
    st.write(f"Pide revisión si la confianza es menor a **{sistema.confianza_minima:.0%}**.")
    st.write(f"Marca «mala» desde una probabilidad de **{sistema.umbral_mala:.0%}**.")
    st.caption(f"MobileNetV2 · {sistema.tipo.ancho}×{sistema.tipo.alto} px · "
               f"carga de modelos: {segundos_carga:.1f} s")
    st.caption("Ante un producto desconocido el modelo puede equivocarse con alta "
               "confianza. Verifique siempre antes de decidir.")

archivos = st.file_uploader(
    "Seleccione una o varias imágenes",
    type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True,
)
if not archivos:
    st.info("Seleccione una imagen para comenzar.")
    st.stop()

resumen = []
for archivo in archivos:
    with st.container(border=True):
        try:
            imagen = abrir_imagen(archivo)
            inicio = time.perf_counter()
            r = sistema.analizar(imagen)
            ms = (time.perf_counter() - inicio) * 1000
        except ErrorApp as e:
            st.error(f"{archivo.name}: {e}")
            continue
        except Exception:
            st.error(f"{archivo.name}: no fue posible clasificar esta imagen.")
            continue

        col_imagen, col_resultado = st.columns([1, 2], gap="large")
        with col_imagen:
            st.image(imagen, caption=archivo.name, width="stretch")
        with col_resultado:
            mostrar, icono = AVISOS[r["nivel"]]
            mostrar(f"**{r['accion']}**", icon=icono)
            col_fruta, col_estado = st.columns(2)
            with col_fruta:
                st.metric("Fruta predicha", r["fruta"].capitalize())
                st.caption(f"Confianza: {r['confianza']:.1%}")
                barras(r["p_tipo"])
            with col_estado:
                st.metric("Estado", (r["estado"] or "no evaluado").capitalize())
                if r["p_estado"]:
                    st.caption(f"Probabilidad de «mala»: {r['p_estado']['mala']:.1%}")
                    barras(r["p_estado"])
            st.caption(f"Tiempo de respuesta: {ms:.0f} ms")

    resumen.append({
        "imagen": archivo.name, "fruta": r["fruta"],
        "confianza": round(r["confianza"], 3), "estado": r["estado"] or "no evaluado",
        "acción": r["accion"],
    })

if len(resumen) > 1:
    st.subheader("Resumen")
    tabla = pd.DataFrame(resumen)
    st.dataframe(tabla, hide_index=True)
    st.download_button("Descargar resumen (CSV)",
                       tabla.to_csv(index=False).encode("utf-8-sig"),
                       "resumen_fruta.csv", "text/csv")
