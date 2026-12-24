import csv
from collections import defaultdict
from pathlib import Path

from fototrampeo.especies import CLASES, CLAVES, DESDE_ORINOQUIA

MANIFIESTO = Path(__file__).resolve().parents[1] / 'datos' / 'manifiesto.csv'


def leer():
    with open(MANIFIESTO, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def test_las_claves_son_unicas_y_cada_categoria_va_a_una_sola_clase():
    assert len(set(CLAVES)) == len(CLAVES)
    origenes = [o for c in CLASES for o in c.origen]
    assert len(origenes) == len(set(origenes)) == len(DESDE_ORINOQUIA)


def test_ninguna_camara_esta_en_dos_particiones():
    particiones = defaultdict(set)
    for f in leer():
        particiones[f['ubicacion']].add(f['particion'])
    mezcladas = {c: p for c, p in particiones.items() if len(p) > 1}
    assert not mezcladas


def test_ninguna_secuencia_esta_en_dos_particiones():
    particiones = defaultdict(set)
    for f in leer():
        particiones[f['secuencia']].add(f['particion'])
    assert all(len(p) == 1 for p in particiones.values())


def test_cada_clase_tiene_ejemplos_en_las_tres_particiones():
    cuenta = defaultdict(int)
    for f in leer():
        cuenta[(f['clase'], f['particion'])] += 1
    for c in CLAVES:
        for p in ('entrenamiento', 'validacion', 'prueba'):
            assert cuenta[(c, p)] >= 20, (c, p)


def test_el_manifiesto_solo_usa_clases_conocidas_y_cajas_validas():
    for f in leer():
        assert f['clase'] in CLAVES and DESDE_ORINOQUIA[f['categoria']] == f['clase']
        x, y, w, h = (float(f[k]) for k in 'xywh')
        assert 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1


def test_solo_se_usan_secuencias_de_una_sola_especie():
    import importlib.util
    ruta = MANIFIESTO.parents[1] / 'scripts' / 'preparar_datos.py'
    spec = importlib.util.spec_from_file_location('preparar_datos', ruta)
    preparar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preparar)
    confiable = preparar.secuencia_confiable
    assert confiable('sajino', {'sajino'})
    assert confiable('sajino', {'sajino', 'vacio'})          # el animal entra o sale del cuadro
    assert not confiable('achuni', {'achuni', 'sajino'})     # grupo mixto: la etiqueta puede ser del otro
    assert not confiable('venado', {'venado', 'unknown'})    # otro animal sin identificar
    assert confiable('vacio', {'vacio'})
    assert not confiable('vacio', {'vacio', 'anuje'})        # la «falsa alarma» puede ser el añuje saliendo
