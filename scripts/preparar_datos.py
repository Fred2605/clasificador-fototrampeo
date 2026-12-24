"""Prepara los datos de entrenamiento a partir de Orinoquía Camera Traps (LILA BC).

  python scripts/preparar_datos.py seleccionar   # escribe datos/manifiesto.csv (no descarga fotos)
  python scripts/preparar_datos.py descargar     # baja cada foto del manifiesto y guarda solo el recorte

Decisiones:
- Las cajas vienen de los resultados de MegaDetector v5a que LILA publica para todo el conjunto,
  así no hace falta correr el detector sobre 100 000 fotos.
- Una cámara trampa dispara ráfagas de fotos casi iguales. Por eso se toman a lo sumo 2 fotos por
  secuencia y se limita el número de secuencias por clase.
- Solo se usan secuencias de una sola especie, y la clase «vacío» sale solo de secuencias sin
  ningún animal: en las secuencias mixtas la etiqueta de una foto no siempre es la del animal que
  se ve, y las fotos «vacías» con una detección suelen mostrar al animal saliendo del cuadro.
- La partición se hace por cámara, no por foto: las cámaras de validación y de prueba no aparecen
  en el entrenamiento. Así las métricas miden cómo le va al modelo en un lugar que nunca vio.
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import io
import json
import random
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from fototrampeo.especies import CLAVES, DESDE_ORINOQUIA  # noqa: E402

DATOS = RAIZ / 'datos'
CRUDOS = DATOS / 'crudos'
RECORTES = DATOS / 'recortes'
MANIFIESTO = DATOS / 'manifiesto.csv'

URL_META = 'https://storage.googleapis.com/public-datasets-lila/orinoquia-camera-traps/orinoquia_camera_traps_metadata.zip'
URL_MD = ('https://lila.science/public/lila-md-results/'
          'orinoquia-camera-traps_public_mdv5a.0.0_results.filtered_rde_0.150_0.850_10_0.200.json.zip')
URL_FOTOS = 'https://storage.googleapis.com/public-datasets-lila/orinoquia-camera-traps/public/'
AGENTE = {'User-Agent': 'clasificador-fototrampeo'}

SEMILLA = 2026
CONF_ANIMAL = 0.5        # confianza mínima del detector para usar una foto con animal
CONF_VACIO = 0.2         # umbral de uso del detector: lo que pasa este umbral en una foto vacía es una falsa alarma
FOTOS_POR_SECUENCIA = 2
MAX_SECUENCIAS = 350
MAX_SECUENCIAS_VACIO = 700
CAMARAS_VALIDACION = 7
CAMARAS_PRUEBA = 8
COLUMNAS = ['id', 'archivo', 'clase', 'categoria', 'ubicacion', 'secuencia', 'fecha', 'conf', 'x', 'y', 'w', 'h', 'particion']


def bajar_json(url, nombre):
    destino = CRUDOS / nombre
    if not destino.exists():
        CRUDOS.mkdir(parents=True, exist_ok=True)
        print('Descargando', url)
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENTE), timeout=120) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
        destino.write_bytes(zf.read(zf.namelist()[0]))
    return json.loads(destino.read_text(encoding='utf-8'))


def secuencia_confiable(clase, clases_de_la_secuencia):
    """La etiqueta de una foto vale si en su secuencia no aparece ninguna otra especie.

    Para un animal se toleran fotos vacías en la secuencia (llega o se va); para «vacío», la
    secuencia entera tiene que estar vacía.
    """
    return not clases_de_la_secuencia - {clase, 'vacio'}


def candidatos():
    """Fotos utilizables, con su clase y la mejor caja del detector."""
    meta = bajar_json(URL_META, 'orinoquia_camera_traps.json')
    md = bajar_json(URL_MD, 'megadetector_v5a_orinoquia.json')
    cats = {c['id']: c['name'] for c in meta['categories']}
    etiquetas = collections.defaultdict(set)
    for a in meta['annotations']:
        etiquetas[a['image_id']].add(cats[a['category_id']])
    fotos = {i['file_name']: i for i in meta['images']}
    # Clases de cada secuencia. En las secuencias con más de una especie la etiqueta de cada foto
    # no siempre es la del animal que se ve (ej.: una foto de sajinos marcada como coatí), y las
    # fotos «vacías» de una secuencia con animales suelen mostrar al animal saliendo del cuadro.
    clases_secuencia = collections.defaultdict(set)
    for i in meta['images']:
        for nombre in etiquetas[i['id']]:
            clases_secuencia[i['seq_id']].add(DESDE_ORINOQUIA.get(nombre, nombre))
    salida = []
    for r in md['images']:
        archivo = r['file'].replace('\\', '/')
        foto = fotos.get(archivo)
        if foto is None or r.get('failure'):
            continue
        nombres = etiquetas[foto['id']]
        if len(nombres) != 1:
            continue  # fotos con dos especies o sin etiqueta: no sirven para entrenar un recorte
        categoria = next(iter(nombres))
        clase = DESDE_ORINOQUIA.get(categoria)
        if clase is None:
            continue
        if not secuencia_confiable(clase, clases_secuencia[foto['seq_id']]):
            continue
        animales = sorted((d for d in r.get('detections') or [] if d['category'] == '1'), key=lambda d: -d['conf'])
        if not animales:
            continue
        mejor = animales[0]
        if mejor['conf'] < (CONF_VACIO if clase == 'vacio' else CONF_ANIMAL):
            continue
        salida.append({
            'id': archivo.rsplit('.', 1)[0].replace('/', '_'), 'archivo': archivo, 'clase': clase,
            'categoria': categoria, 'ubicacion': foto['location'], 'secuencia': foto['seq_id'],
            'fecha': foto.get('datetime', '')[:10], 'conf': mejor['conf'],
            'x': mejor['bbox'][0], 'y': mejor['bbox'][1], 'w': mejor['bbox'][2], 'h': mejor['bbox'][3],
        })
    return salida


def muestrear(filas, azar):
    """A lo sumo 2 fotos por secuencia (las de mayor confianza) y un tope de secuencias por clase."""
    por_secuencia = collections.defaultdict(list)
    for f in filas:
        por_secuencia[(f['clase'], f['secuencia'])].append(f)
    por_clase = collections.defaultdict(list)
    for (clase, _), grupo in sorted(por_secuencia.items()):
        grupo.sort(key=lambda f: (-f['conf'], f['archivo']))
        por_clase[clase].append(grupo[:FOTOS_POR_SECUENCIA])
    elegidas = []
    for clase in CLAVES:
        grupos = por_clase.get(clase, [])
        tope = MAX_SECUENCIAS_VACIO if clase == 'vacio' else MAX_SECUENCIAS
        if len(grupos) > tope:
            grupos = azar.sample(grupos, tope)
        for g in grupos:
            elegidas.extend(g)
    return elegidas


def particionar(filas, azar, intentos=20000):
    """Reparte las cámaras en entrenamiento, validación y prueba.

    Se prueban muchos repartos al azar y se elige el que deja a cada clase lo más cerca posible
    del 15 % de sus fotos en validación y del 15 % en prueba.
    """
    camaras = sorted({f['ubicacion'] for f in filas})
    cuenta = collections.Counter((f['clase'], f['ubicacion']) for f in filas)
    total = collections.Counter(f['clase'] for f in filas)
    mejor, mejor_costo = None, float('inf')
    for _ in range(intentos):
        orden = camaras[:]
        azar.shuffle(orden)
        val = set(orden[:CAMARAS_VALIDACION])
        prueba = set(orden[CAMARAS_VALIDACION:CAMARAS_VALIDACION + CAMARAS_PRUEBA])
        costo = 0.0
        for clase, n in total.items():
            for grupo in (val, prueba):
                parte = sum(cuenta[(clase, c)] for c in grupo) / n
                costo += (parte - 0.15) ** 2 + (10 * (0.06 - parte) ** 2 if parte < 0.06 else 0)
        if costo < mejor_costo:
            mejor, mejor_costo = (val, prueba), costo
    val, prueba = mejor
    for f in filas:
        f['particion'] = 'validacion' if f['ubicacion'] in val else 'prueba' if f['ubicacion'] in prueba else 'entrenamiento'
    return filas


def seleccionar(_args):
    azar = random.Random(SEMILLA)
    filas = particionar(muestrear(candidatos(), azar), azar)
    filas.sort(key=lambda f: (CLAVES.index(f['clase']), f['archivo']))
    DATOS.mkdir(exist_ok=True)
    with open(MANIFIESTO, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, COLUMNAS)
        w.writeheader()
        for f in filas:
            w.writerow({**f, 'conf': f"{f['conf']:.3f}", **{k: f'{f[k]:.4f}' for k in 'xywh'}})
    tabla = collections.Counter((f['clase'], f['particion']) for f in filas)
    print(f"{'clase':16s} {'entren.':>8s} {'valid.':>7s} {'prueba':>7s}")
    for c in CLAVES:
        print(f"{c:16s} {tabla[(c, 'entrenamiento')]:8d} {tabla[(c, 'validacion')]:7d} {tabla[(c, 'prueba')]:7d}")
    n = collections.Counter(f['particion'] for f in filas)
    print(f"{'total':16s} {n['entrenamiento']:8d} {n['validacion']:7d} {n['prueba']:7d}")
    print('Manifiesto:', MANIFIESTO.relative_to(RAIZ))


def leer_manifiesto():
    with open(MANIFIESTO, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def descargar(args):
    from PIL import Image

    from fototrampeo.recortes import recortar

    RECORTES.mkdir(parents=True, exist_ok=True)
    faltan = [f for f in leer_manifiesto() if not (RECORTES / f"{f['id']}.jpg").exists()]
    print(f'Faltan {len(faltan)} recortes')

    def una(f):
        for intento in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(URL_FOTOS + f['archivo'], headers=AGENTE), timeout=90) as r:
                    datos = r.read()
                foto = Image.open(io.BytesIO(datos))
                caja = [float(f[k]) for k in 'xywh']
                recortar(foto, caja).save(RECORTES / f"{f['id']}.jpg", quality=92)
                return None
            except Exception as e:  # red inestable: se reintenta con espera creciente
                error = e
                time.sleep(2 ** intento)
        return f"{f['archivo']}: {error}"

    inicio, hechos, fallas = time.time(), 0, []
    with cf.ThreadPoolExecutor(args.hilos) as ex:
        for res in ex.map(una, faltan):
            hechos += 1
            if res:
                fallas.append(res)
            if hechos % 200 == 0 or hechos == len(faltan):
                ritmo = hechos / (time.time() - inicio)
                quedan = (len(faltan) - hechos) / ritmo / 60
                print(f'{hechos}/{len(faltan)}  {ritmo:.1f} fotos/s  quedan ~{quedan:.0f} min  fallas {len(fallas)}', flush=True)
    if fallas:
        print('No se pudieron bajar:', *fallas[:20], sep='\n  ')
        sys.exit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='orden', required=True)
    sub.add_parser('seleccionar').set_defaults(fn=seleccionar)
    d = sub.add_parser('descargar')
    d.add_argument('--hilos', type=int, default=8)
    d.set_defaults(fn=descargar)
    a = p.parse_args()
    a.fn(a)
