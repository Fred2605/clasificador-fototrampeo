# Datos

Las fotos vienen de **Orinoquía Camera Traps**, publicado en
[LILA BC](https://lila.science/datasets/orinoquia-camera-traps/): unas 105 000 fotos de una red
de 50 cámaras trampa que funcionó de enero a julio de 2020 en dos reservas naturales privadas del
departamento del Meta, en la Orinoquía colombiana. Cada foto está etiquetada por especie.
Las cajas de los animales vienen de los resultados de MegaDetector v5a que LILA publica para
el mismo conjunto.

Este repositorio no guarda fotos. Guarda solo `manifiesto.csv`: qué foto se usa, su clase, la
caja del animal, la cámara y la partición (entrenamiento, validación o prueba). Los recortes se
bajan con:

```bash
python scripts/preparar_datos.py seleccionar   # rehace manifiesto.csv (ya viene hecho)
python scripts/preparar_datos.py descargar     # 9 957 recortes, unos 200 MB
```

## Licencia y cita

Los datos tienen la licencia
[Community Data License Agreement – Permissive 1.0](LICENCIA-CDLA-Permissive-1.0.txt). Si los
usas, cita el trabajo original:

> Vélez J, McShea W, Shamon H, Castiblanco-Camacho PJ, Tabak MA, Chalmers C, Fergus P,
> Fieberg J. 2023. An evaluation of platforms for processing camera-trap data using artificial
> intelligence. *Methods in Ecology and Evolution* 14(2): 459–477.
> [doi:10.1111/2041-210X.14044](https://doi.org/10.1111/2041-210X.14044)
