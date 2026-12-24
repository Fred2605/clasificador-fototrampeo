"""Evalúa un modelo en las cámaras de prueba, que no se usaron ni para entrenar ni para elegir el modelo.

  python scripts/evaluar.py modelos/convnext_nano.pt

Escribe en resultados/: metricas.json, metricas.md (tabla para el README) y matriz_confusion.png.
También mide el primer paso, el detector, sobre todas las fotos de esas cámaras.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from fototrampeo.clasificar import UMBRAL_ESPECIE  # noqa: E402
from fototrampeo.especies import CLAVES, DESDE_ORINOQUIA, POR_CLAVE  # noqa: E402
from fototrampeo.modelo import Clasificador  # noqa: E402

RESULTADOS = RAIZ / 'resultados'
UMBRAL_DETECTOR = 0.2


def predecir(clasificador, filas, lote=64):
    probs = []
    for i in range(0, len(filas), lote):
        recortes = [Image.open(RAIZ / 'datos' / 'recortes' / f"{f['id']}.jpg") for f in filas[i:i + lote]]
        probs += [[p[c] for c in CLAVES] for p in clasificador.probabilidades(recortes)]
    return np.array(probs)


def metricas_detector(camaras):
    """Qué hace MegaDetector (umbral 0,2) con todas las fotos de las cámaras de prueba."""
    crudos = RAIZ / 'datos' / 'crudos'
    meta = json.loads((crudos / 'orinoquia_camera_traps.json').read_text(encoding='utf-8'))
    md = json.loads((crudos / 'megadetector_v5a_orinoquia.json').read_text(encoding='utf-8'))
    cats = {c['id']: c['name'] for c in meta['categories']}
    etiquetas = collections.defaultdict(set)
    for a in meta['annotations']:
        etiquetas[a['image_id']].add(cats[a['category_id']])
    fotos = {i['file_name']: i for i in meta['images']}
    vacias = vacias_filtradas = con_animal = animales_perdidos = 0
    for r in md['images']:
        foto = fotos.get(r['file'].replace('\\', '/'))
        if not foto or foto['location'] not in camaras:
            continue
        maxima = max((d['conf'] for d in r.get('detections') or []), default=0.0)
        nombres = etiquetas[foto['id']]
        if nombres == {'empty'}:
            vacias += 1
            vacias_filtradas += maxima < UMBRAL_DETECTOR
        elif nombres and all(DESDE_ORINOQUIA.get(n) not in (None, 'vacio') for n in nombres):
            con_animal += 1
            animales_perdidos += maxima < UMBRAL_DETECTOR
    return {'fotos_vacias': vacias, 'vacias_descartadas_por_el_detector': vacias_filtradas,
            'fotos_con_animal': con_animal, 'animales_sin_deteccion': animales_perdidos}


def matriz_png(matriz, ruta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    norm = matriz / matriz.sum(axis=1, keepdims=True).clip(min=1)
    nombres = [POR_CLAVE[c].nombre for c in CLAVES]
    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=150)
    ax.imshow(norm, cmap='Greens', vmin=0, vmax=1)
    ax.set_xticks(range(len(CLAVES)), nombres, rotation=55, ha='right', fontsize=9)
    ax.set_yticks(range(len(CLAVES)), nombres, fontsize=9)
    ax.set_xlabel('Predicción del modelo', fontsize=10)
    ax.set_ylabel('Especie real', fontsize=10)
    for i in range(len(CLAVES)):
        for j in range(len(CLAVES)):
            if matriz[i, j]:
                ax.text(j, i, f'{norm[i, j] * 100:.0f}', ha='center', va='center', fontsize=7,
                        color='white' if norm[i, j] > 0.55 else '#1f2a1f')
    ax.set_title('Matriz de confusión en las cámaras de prueba (% de cada fila)', fontsize=11, loc='left')
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('modelo')
    ap.add_argument('--particion', default='prueba')
    a = ap.parse_args()

    with open(RAIZ / 'datos' / 'manifiesto.csv', encoding='utf-8') as fh:
        filas = [f for f in csv.DictReader(fh) if f['particion'] == a.particion]
    clf = Clasificador(a.modelo)
    P = predecir(clf, filas)
    y = np.array([CLAVES.index(f['clase']) for f in filas])
    pred = P.argmax(1)
    top3 = float(np.mean([y[i] in np.argsort(-P[i])[:3] for i in range(len(y))]))
    # Con el umbral de la herramienta: qué parte recibe un nombre y cuánto acierta esa parte
    seguro = P.max(1) >= UMBRAL_ESPECIE

    # Por secuencia: se promedian las probabilidades de las fotos de una misma ráfaga
    grupos = collections.defaultdict(list)
    for i, f in enumerate(filas):
        grupos[f['secuencia']].append(i)
    ys = np.array([y[idx[0]] for idx in grupos.values()])
    ps = np.array([P[idx].mean(0).argmax() for idx in grupos.values()])

    prec, rec, f1, sop = precision_recall_fscore_support(y, pred, labels=list(range(len(CLAVES))), zero_division=0)
    matriz = np.zeros((len(CLAVES), len(CLAVES)), dtype=int)
    for t, p in zip(y, pred, strict=True):
        matriz[t, p] += 1
    camaras = sorted({f['ubicacion'] for f in filas})
    res = {
        'modelo': clf.arquitectura, 'particion': a.particion, 'camaras': camaras, 'recortes': len(filas),
        'exactitud': round(float((pred == y).mean()), 4), 'f1_macro': round(float(f1.mean()), 4),
        'exactitud_top3': round(top3, 4), 'secuencias': len(grupos),
        'exactitud_por_secuencia': round(float((ps == ys).mean()), 4),
        'umbral_especie': UMBRAL_ESPECIE, 'con_nombre': round(float(seguro.mean()), 4),
        'exactitud_con_nombre': round(float((pred[seguro] == y[seguro]).mean()), 4),
        'por_clase': {c: {'precision': round(float(prec[i]), 4), 'exhaustividad': round(float(rec[i]), 4),
                          'f1': round(float(f1[i]), 4), 'recortes': int(sop[i])} for i, c in enumerate(CLAVES)},
        'matriz_confusion': matriz.tolist(),
    }
    if (RAIZ / 'datos' / 'crudos' / 'megadetector_v5a_orinoquia.json').exists():
        res['detector'] = metricas_detector(set(camaras))
    RESULTADOS.mkdir(exist_ok=True)
    (RESULTADOS / 'metricas.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    matriz_png(matriz, RESULTADOS / 'matriz_confusion.png')

    lineas = ['| Clase | Nombre científico | Precisión | Exhaustividad | F1 | Recortes de prueba |', '|---|---|---:|---:|---:|---:|']
    for c in sorted(CLAVES, key=lambda c: -res['por_clase'][c]['f1']):
        m = res['por_clase'][c]
        e = POR_CLAVE[c]
        cifras = f"{m['precision']:.2f} | {m['exhaustividad']:.2f} | {m['f1']:.2f} | {m['recortes']}"
        cientifico = f'*{e.cientifico}*' if e.cientifico.strip('—') else ''
        lineas.append(f'| {e.etiqueta} | {cientifico} | {cifras} |')
    (RESULTADOS / 'metricas.md').write_text('\n'.join(lineas) + '\n', encoding='utf-8')

    print(f"{a.particion}: {len(filas)} recortes de {len(camaras)} cámaras")
    print(f"exactitud {res['exactitud']:.3f} | F1 macro {res['f1_macro']:.3f} | top-3 {top3:.3f}"
          f" | por secuencia {res['exactitud_por_secuencia']:.3f} ({len(grupos)} secuencias)")
    print(f"con umbral {UMBRAL_ESPECIE}: {res['con_nombre']:.1%} de los recortes reciben nombre y acierta en "
          f"{res['exactitud_con_nombre']:.1%}; el resto queda como «No identificado»")
    for c in CLAVES:
        m = res['por_clase'][c]
        print(f"  {c:16s} P {m['precision']:.2f}  R {m['exhaustividad']:.2f}  F1 {m['f1']:.2f}  n {m['recortes']}")
    if 'detector' in res:
        d = res['detector']
        print(f"detector: descarta {d['vacias_descartadas_por_el_detector']}/{d['fotos_vacias']} fotos vacías; "
              f"no detecta nada en {d['animales_sin_deteccion']}/{d['fotos_con_animal']} fotos con animal")


if __name__ == '__main__':
    main()
