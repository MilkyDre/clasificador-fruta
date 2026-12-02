# Clasificador de fruta (asistente de merma)

Aplicación web local (Streamlit) que usa los dos modelos de la Unidad 3.
Para cada foto indica la fruta, su estado y la acción sugerida.

| Modelo | Clases | Entrada |
|---|---|---|
| Tipo (MobileNetV2 con fine-tuning) | frutilla, manzana, naranja, otro, platano | 160×160 RGB |
| Estado (MobileNetV2) | buena, mala | 160×160 RGB |

## Reglas (las de `sistema_merma.ipynb`)

1. Confianza de tipo menor a 0,60, o clase `otro`: revisión manual.
2. Frutilla: revisión manual del estado (no hay datos de calidad).
3. Manzana, naranja o plátano: «mala» si P(mala) ≥ 0,45, y se retira; si no, se mantiene.

La confianza mínima se cambia en `config.json` y el umbral de «mala» en
`modelos/clases_estado.json`.

## Instalar y ejecutar

Requiere **Python 3.12** de 64 bits. En Windows: doble clic en `iniciar.bat`.
La primera vez necesita internet y tarda varios minutos.

Manualmente, desde esta carpeta (símbolo del sistema):

```
py -3.12 -m venv %USERPROFILE%\venv_fruta
%USERPROFILE%\venv_fruta\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Se abre en http://localhost:8501. Para detener: Ctrl + C.

Versiones: TensorFlow 2.21.0 (la del entrenamiento) y Keras 3.13.2 (la que guardó los modelos).

## Prueba automática

Con el entorno activado:

```
python probar_modelo.py
```

Ejecuta `casos_prueba.csv`, compara con lo esperado y guarda
`evidencias/resultado_pruebas.csv`. Falla si la exactitud de fruta es menor
a 0,50 o si no rechaza el archivo dañado.

## Preprocesamiento

RGB y `tf.image.resize` bilineal a 160×160, igual que en el entrenamiento, con
valores 0–255. La normalización (`preprocess_input`) está dentro de los modelos.
La app además respeta la orientación EXIF de las fotos de celular.

`sistema_merma.ipynb` redimensiona con PIL (otro método), por lo que sus puntajes
difieren un poco de los de la app.

## Resultados de referencia

19 casos (15 fotos de `imagenes_nuevas/`, 3 variantes y 1 archivo dañado),
ejecutados en Linux con las versiones indicadas:

- Fruta: 14/18 correctas (0,78). En las 15 fotos originales: 11/15.
- Estado: 11/12 correctas entre las evaluadas; 3 con dato quedaron sin evaluar.

## Limitaciones

- Kiwi y guinda (fuera del catálogo) se clasifican como manzana y se sugiere
  mantenerlas a la venta. Causa probable: la clase `otro` no las representa bien.
- Dos de las naranjas se clasifican como manzana con confianza sobre 0,75.
- Un plátano bueno oscurecido artificialmente se marca como «mala».
- El modelo siempre responde con una de sus clases.

## Versión en la nube (Streamlit Community Cloud)

1. En share.streamlit.io, conectar GitHub y elegir este repositorio, rama `main`, archivo `app.py`.
2. En *Advanced settings*, elegir **Python 3.12** (la nube usa una versión más nueva por defecto).
3. Desplegar. Si el repositorio es privado, dar acceso a Streamlit cuando lo pida.

El plan gratuito tiene memoria limitada (cerca de 1 GB); esta app no se probó en ese entorno.
