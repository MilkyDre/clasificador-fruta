"""Lógica de inferencia, compartida por la app y la prueba automática."""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).resolve().parent
FORMATOS = ("JPEG", "MPO", "PNG", "WEBP", "BMP")  # MPO: JPG de algunos celulares


class ErrorApp(Exception):
    """Error previsible, con un mensaje que el usuario puede entender."""


def leer_json(ruta):
    try:
        return json.loads(Path(ruta).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ErrorApp(f"No se encontró el archivo {Path(ruta).name}.")
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ErrorApp(f"El archivo {Path(ruta).name} está mal escrito o dañado.")


class Clasificador:
    """Un modelo .keras junto con su clases.json (generado en la Unidad 3)."""

    def __init__(self, ruta_modelo, ruta_clases):
        self.info = leer_json(BASE / ruta_clases)
        try:
            self.clases = list(self.info["clases"])
            self.alto, self.ancho = self.info["tamano_imagen"]
        except (KeyError, TypeError, ValueError):
            raise ErrorApp(f"A {Path(ruta_clases).name} le faltan «clases» o «tamano_imagen».")

        ruta = BASE / ruta_modelo
        if not ruta.is_file():
            raise ErrorApp(f"No se encontró el modelo «{ruta_modelo}».")
        try:
            # compile=False: para predecir no se necesita el optimizador
            self.modelo = tf.keras.models.load_model(ruta, compile=False)
        except Exception as e:
            raise ErrorApp(
                f"No se pudo cargar «{ruta.name}». Instale las versiones de "
                f"requirements.txt. Detalle: {str(e)[:300]}"
            )

        if self.modelo.input_shape != (None, self.alto, self.ancho, 3):
            raise ErrorApp(
                f"«{ruta.name}» espera {self.modelo.input_shape} y las clases "
                f"indican {self.alto}×{self.ancho} RGB."
            )
        if self.modelo.output_shape[-1] != len(self.clases):
            raise ErrorApp(
                f"«{ruta.name}» tiene {self.modelo.output_shape[-1]} salidas y "
                f"{Path(ruta_clases).name} tiene {len(self.clases)} clases."
            )
        # Calentamiento: la primera predicción es más lenta
        self.probabilidades(Image.new("RGB", (self.ancho, self.alto)))

    def preprocesar(self, imagen):
        """Igual que el entrenamiento: RGB y tf.image.resize (bilineal), valores 0-255.

        No se divide por 255: preprocess_input de MobileNetV2 está dentro del modelo.
        """
        x = np.asarray(imagen.convert("RGB"), dtype=np.uint8)
        x = tf.image.resize(x, (self.alto, self.ancho))
        return tf.expand_dims(x, 0)

    def probabilidades(self, imagen):
        salida = self.modelo.predict(self.preprocesar(imagen), verbose=0)[0]
        return {c: float(p) for c, p in zip(self.clases, salida)}


class SistemaMerma:
    """Los dos modelos en cadena, con las reglas de sistema_merma.ipynb."""

    def __init__(self, ruta_config=BASE / "config.json"):
        c = leer_json(ruta_config)
        try:
            self.confianza_minima = float(c["confianza_minima_tipo"])
            self.frutas_con_estado = set(c["frutas_con_estado"])
            self.tipo = Clasificador(c["modelo_tipo"]["modelo"], c["modelo_tipo"]["clases"])
            self.estado = Clasificador(c["modelo_estado"]["modelo"], c["modelo_estado"]["clases"])
            umbral = self.estado.info.get("umbral_mala")
            self.umbral_mala = float(
                c["umbral_mala_por_defecto"] if umbral is None else umbral
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ErrorApp(f"config.json está incompleto o mal escrito: {e}")
        if "mala" not in self.estado.clases:
            raise ErrorApp("El modelo de estado no tiene la clase «mala».")

    def analizar(self, imagen):
        p_tipo = self.tipo.probabilidades(imagen)
        fruta = max(p_tipo, key=p_tipo.get)
        r = {"fruta": fruta, "confianza": p_tipo[fruta], "p_tipo": p_tipo,
             "estado": None, "p_estado": None}

        if r["confianza"] < self.confianza_minima or fruta == "otro":
            r["nivel"] = "revisar"
            r["accion"] = "Revisión manual: producto fuera del catálogo o foto dudosa"
        elif fruta not in self.frutas_con_estado:
            r["nivel"] = "revisar"
            r["accion"] = "Revisión manual del estado (sin datos de calidad para esta fruta)"
        else:
            r["p_estado"] = self.estado.probabilidades(imagen)
            mala = r["p_estado"]["mala"] >= self.umbral_mala
            r["estado"] = "mala" if mala else "buena"
            r["nivel"] = "retirar" if mala else "mantener"
            r["accion"] = ("Retirar de la góndola: derivar a jugos o compost" if mala
                           else "Mantener a la venta")
        return r


def abrir_imagen(origen):
    """Abre y valida una imagen (ruta o archivo subido)."""
    try:
        imagen = Image.open(origen)
        if imagen.format not in FORMATOS:
            raise ErrorApp("Formato no permitido. Use una imagen JPG, PNG, WEBP o BMP.")
        imagen.load()  # fuerza la lectura: detecta archivos dañados
        return ImageOps.exif_transpose(imagen)  # respeta la orientación del celular
    except Image.DecompressionBombError:
        raise ErrorApp("La imagen es demasiado grande. Use una versión más pequeña.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise ErrorApp("El archivo no es una imagen válida o está dañado.")
