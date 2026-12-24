"""Entrena el clasificador de especies con los recortes de datos/recortes.

  python scripts/entrenar.py --arquitectura convnext_nano.in12k_ft_in1k --epocas 20

Guarda el modelo con la mejor F1 macro en validación (cámaras que no se usan para entrenar)
y el historial de cada época en resultados/.
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from fototrampeo import modelo as M  # noqa: E402
from fototrampeo.especies import CLAVES  # noqa: E402

RECORTES = RAIZ / 'datos' / 'recortes'


def leer(particion, manifiesto=RAIZ / 'datos' / 'manifiesto.csv'):
    with open(manifiesto, encoding='utf-8') as fh:
        return [f for f in csv.DictReader(fh) if f['particion'] == particion]


class Recortes(Dataset):
    def __init__(self, filas, transformar):
        self.filas, self.transformar = filas, transformar

    def __len__(self):
        return len(self.filas)

    def __getitem__(self, i):
        f = self.filas[i]
        img = Image.open(RECORTES / f"{f['id']}.jpg").convert('RGB')
        return self.transformar(img), CLAVES.index(f['clase'])


def evaluar(modelo, cargador, dispositivo, amp=False):
    modelo.eval()
    y, p = [], []
    with torch.inference_mode(), torch.autocast(dispositivo, enabled=amp):
        for x, t in cargador:
            p.append(modelo(x.to(dispositivo, non_blocking=True)).float().argmax(1).cpu())
            y.append(t)
    y, p = torch.cat(y).numpy(), torch.cat(p).numpy()
    return float((y == p).mean()), float(f1_score(y, p, average='macro', labels=list(range(len(CLAVES)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arquitectura', default='convnext_nano.in12k_ft_in1k')
    ap.add_argument('--epocas', type=int, default=20)
    ap.add_argument('--lote', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--hilos', type=int, default=2)
    ap.add_argument('--salida', default=None, help='ruta del modelo (por defecto modelos/<arquitectura>.pt)')
    ap.add_argument('--manifiesto', default=str(RAIZ / 'datos' / 'manifiesto.csv'))
    # Precisión mixta (fp16): más rápida, pero en las GTX 16xx da pérdidas NaN, por eso no viene activada
    ap.add_argument('--amp', action='store_true', help='entrenar con precisión mixta (fp16)')
    a = ap.parse_args()

    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    dispositivo = 'cuda' if torch.cuda.device_count() else 'cpu'
    amp = a.amp and dispositivo == 'cuda'
    nombre = a.arquitectura.split('.')[0]
    salida = Path(a.salida) if a.salida else RAIZ / 'modelos' / f'{nombre}.pt'

    entrenamiento, validacion = leer('entrenamiento', a.manifiesto), leer('validacion', a.manifiesto)
    faltan = [f['id'] for f in entrenamiento + validacion if not (RECORTES / f"{f['id']}.jpg").exists()]
    if faltan:
        sys.exit(f'Faltan {len(faltan)} recortes. Corre antes: python scripts/preparar_datos.py descargar')

    cargar = dict(batch_size=a.lote, num_workers=a.hilos, pin_memory=dispositivo == 'cuda', persistent_workers=a.hilos > 0)
    c_ent = DataLoader(Recortes(entrenamiento, M.transformacion_entrenamiento()), shuffle=True, drop_last=True, **cargar)
    c_val = DataLoader(Recortes(validacion, M.transformacion_evaluacion()), shuffle=False, **cargar)

    # Las clases tienen entre 100 y 570 recortes: el peso 1/√n evita que el modelo ignore las raras
    n = Counter(f['clase'] for f in entrenamiento)
    pesos = torch.tensor([1 / math.sqrt(max(n[c], 1)) for c in CLAVES])
    pesos = (pesos / pesos.mean()).to(dispositivo)
    perdida = nn.CrossEntropyLoss(weight=pesos, label_smoothing=0.1)

    modelo = M.crear(a.arquitectura, len(CLAVES)).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=a.lr, weight_decay=0.05)
    pasos = a.epocas * len(c_ent)
    calentar = len(c_ent)  # una época de calentamiento y luego descenso coseno
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / calentar if s < calentar else 0.5 * (1 + math.cos(math.pi * (s - calentar) / max(pasos - calentar, 1))))
    escala = torch.amp.GradScaler(enabled=amp)

    historial, mejor = [], -1.0
    print(f'{a.arquitectura} en {dispositivo}: {len(entrenamiento)} recortes de entrenamiento, {len(validacion)} de validación')
    for epoca in range(1, a.epocas + 1):
        modelo.train()
        t0, suma, cuenta = time.time(), 0.0, 0
        for x, y in c_ent:
            x, y = x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)
            with torch.autocast(dispositivo, enabled=amp):
                valor = perdida(modelo(x), y)
            opt.zero_grad(set_to_none=True)
            escala.scale(valor).backward()
            escala.step(opt)
            escala.update()
            plan.step()
            suma += valor.item() * len(y)
            cuenta += len(y)
        exactitud, f1 = evaluar(modelo, c_val, dispositivo, amp)
        historial.append({'epoca': epoca, 'perdida': round(suma / cuenta, 4), 'exactitud_val': round(exactitud, 4),
                          'f1_macro_val': round(f1, 4), 'segundos': round(time.time() - t0, 1)})
        marca = ''
        if f1 > mejor:
            mejor = f1
            M.guardar(salida, modelo, a.arquitectura, CLAVES, {'epoca': epoca, 'f1_macro_val': f1, 'exactitud_val': exactitud})
            marca = '  * mejor'
        print(f'época {epoca:2d}  pérdida {suma / cuenta:.3f}  val: exactitud {exactitud:.3f}  F1 macro {f1:.3f}'
              f'  ({time.time() - t0:.0f} s){marca}', flush=True)

    (RAIZ / 'resultados').mkdir(exist_ok=True)
    resumen = {'arquitectura': a.arquitectura, 'epocas': a.epocas, 'lote': a.lote, 'lr': a.lr, 'amp': amp,
               'mejor_f1_macro_val': round(mejor, 4), 'historial': historial}
    texto = json.dumps(resumen, indent=2, ensure_ascii=False)
    (RAIZ / 'resultados' / f'entrenamiento_{salida.stem}.json').write_text(texto, encoding='utf-8')
    print(f'Mejor F1 macro en validación: {mejor:.3f}. Modelo en {salida}')


if __name__ == '__main__':
    main()
