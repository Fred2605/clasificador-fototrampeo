"""Demo: sube una foto de cámara trampa y mira qué animales hay.

Se publica en Hugging Face Spaces. En local: python demo/app.py
"""
import csv
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, ImageFont, ImageOps

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parent)]  # en el Space el paquete está junto a app.py; en el repo, un nivel arriba
from fototrampeo.clasificar import clasificar_foto, etiqueta, obtener_modelo, resumen  # noqa: E402
from fototrampeo.detector import MegaDetector  # noqa: E402
from fototrampeo.especies import POR_CLAVE  # noqa: E402
from fototrampeo.modelo import Clasificador  # noqa: E402

MAX_FOTOS = 20
VERDE, AMBAR, GRIS = '#86C77A', '#E6A23C', '#BDBDBD'

detector = MegaDetector()
clasificador = Clasificador(obtener_modelo(os.environ.get('MODELO')))


def fuente_con_tildes(tamano):
    """La fuente por defecto de Pillow no tiene tildes ni eñes: se busca una del sistema que sí las tenga."""
    for nombre in ('DejaVuSans.ttf', 'arial.ttf', 'LiberationSans-Regular.ttf'):
        try:
            return ImageFont.truetype(nombre, tamano)
        except OSError:
            continue
    return ImageFont.load_default(size=tamano)


def dibujar(imagen, detecciones):
    img = imagen.copy()
    d = ImageDraw.Draw(img)
    ancho, alto = img.size
    grosor = max(2, ancho // 250)
    fuente = fuente_con_tildes(max(14, ancho // 40))
    for det in detecciones:
        x, y, w, h = det.bbox
        caja = [x * ancho, y * alto, (x + w) * ancho, (y + h) * alto]
        color = AMBAR if det.clase in ('persona', 'vehiculo') else GRIS if det.clase == 'no_identificado' else VERDE
        d.rectangle(caja, outline=color, width=grosor)
        texto = f'{det.nombre}  {det.confianza:.0%}'
        izq, arr, der, aba = d.textbbox((0, 0), texto, font=fuente)
        alto_texto = aba - arr + 8
        tope = caja[1] - alto_texto if caja[1] >= alto_texto else caja[1]
        d.rectangle([caja[0], tope, caja[0] + der - izq + 10, tope + alto_texto], fill=color)
        d.text((caja[0] + 5, tope + 4 - arr), texto, fill='#13230F', font=fuente)
    return img


def filas_tabla(detecciones):
    filas = []
    for det in detecciones:
        especie = POR_CLAVE.get(det.clase)
        otras = ', '.join(f'{etiqueta(c)} {p:.0%}' for c, p in det.alternativas if c != det.clase)
        filas.append([det.nombre, especie.cientifico if especie else '—', f'{det.confianza:.0%}', otras or '—'])
    return filas


def una_foto(imagen):
    if imagen is None:
        return None, 'Sube una foto o elige un ejemplo.', []
    imagen = ImageOps.exif_transpose(imagen).convert('RGB')
    dets = clasificar_foto(imagen, detector, clasificador)
    texto = f'**{resumen(dets)}**'
    if any(d.clase == 'no_identificado' for d in dets):
        texto += '\n\nEl modelo no está seguro de alguna especie: revisa las otras posibilidades en la tabla.'
    return dibujar(imagen, dets), texto, filas_tabla(dets)


def varias_fotos(archivos):
    if not archivos:
        return None, 'Sube una o más fotos.', []
    archivos = archivos[:MAX_FOTOS]
    salida = Path(tempfile.mkdtemp()) / 'resultados_fototrampeo.csv'
    total, vacias = Counter(), 0
    with open(salida, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['archivo', 'resumen', 'especie_principal', 'confianza'])
        for ruta in archivos:
            with Image.open(ruta) as img:
                dets = clasificar_foto(img, detector, clasificador)
            total.update(d.clase for d in dets)
            vacias += not dets
            w.writerow([Path(ruta).name, resumen(dets), dets[0].nombre if dets else '', f'{dets[0].confianza:.2f}' if dets else ''])
    texto = f'**{len(archivos)} fotos**, {vacias} sin animales.'
    if len(archivos) == MAX_FOTOS:
        texto += f' En esta demo se procesan hasta {MAX_FOTOS} fotos por vez.'
    return str(salida), texto, [[etiqueta(c), n] for c, n in total.most_common()]


EJEMPLOS = sorted(str(p) for p in (AQUI / 'ejemplos').glob('*.jpg'))
DESCRIPCION = """
# Clasificador de fototrampeo

Sube una foto de una cámara trampa del bosque tropical sudamericano. **MegaDetector** encuentra a los animales y un
clasificador entrenado con fotos de 34 cámaras de la Orinoquía colombiana dice la especie. Reconoce 18 grupos de
fauna, como sajino, huangana, añuje, majaz, sachavaca y tigrillo, y descarta las falsas alarmas (hojas, troncos o sombras).

Corre en CPU: cada foto tarda entre 5 y 15 segundos. [Código, métricas y límites del modelo](https://github.com/Fred2605/clasificador-fototrampeo).
"""
CREDITOS = ('Fotos de ejemplo y datos de entrenamiento: [Orinoquía Camera Traps](https://lila.science/datasets/orinoquia-camera-traps/) '
            '(LILA BC), licencia CDLA-Permissive-1.0. Detector: [MegaDetector](https://github.com/agentmorris/MegaDetector).')

with gr.Blocks(title='Clasificador de fototrampeo') as demo:
    gr.Markdown(DESCRIPCION)
    with gr.Tab('Una foto'):
        with gr.Row():
            with gr.Column():
                entrada = gr.Image(type='pil', label='Foto de cámara trampa')
                boton = gr.Button('Clasificar', variant='primary')
                if EJEMPLOS:
                    gr.Examples(EJEMPLOS, inputs=entrada, label='Fotos de cámaras que el modelo nunca vio')
            with gr.Column():
                imagen = gr.Image(type='pil', label='Resultado')
                texto = gr.Markdown()
                tabla = gr.Dataframe(headers=['Especie', 'Nombre científico', 'Confianza', 'Otras posibilidades'],
                                     interactive=False, wrap=True, column_widths=['24%', '22%', '17%', '37%'])
        boton.click(una_foto, entrada, [imagen, texto, tabla])
        entrada.upload(una_foto, entrada, [imagen, texto, tabla])
    with gr.Tab('Varias fotos'):
        archivos = gr.File(file_count='multiple', file_types=['image'], label=f'Hasta {MAX_FOTOS} fotos')
        boton_varias = gr.Button('Clasificar todas', variant='primary')
        texto_varias = gr.Markdown()
        conteo = gr.Dataframe(headers=['Especie', 'Detecciones'], interactive=False)
        csv_salida = gr.File(label='Resultados (CSV)')
        boton_varias.click(varias_fotos, archivos, [csv_salida, texto_varias, conteo])
    gr.Markdown(CREDITOS)

if __name__ == '__main__':
    demo.launch()
