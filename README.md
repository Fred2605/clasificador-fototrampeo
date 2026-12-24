# Clasificador de fototrampeo

[![Pruebas](https://github.com/Fred2605/clasificador-fototrampeo/actions/workflows/pruebas.yml/badge.svg)](https://github.com/Fred2605/clasificador-fototrampeo/actions/workflows/pruebas.yml)

Reconoce la fauna del bosque tropical sudamericano en fotos de cámaras trampa. Un proyecto de
monitoreo junta miles de fotos por campaña, y la mayoría están vacías o muestran siempre a las
mismas especies; revisarlas a mano toma semanas. Este programa encuentra a los animales en cada
foto, dice qué especie es y con qué confianza, y deja para revisión humana solo lo dudoso.

Funciona en dos pasos: **MegaDetector** encuentra animales, personas y vehículos, y una red
entrenada aquí clasifica cada animal en **18 grupos de fauna** (sajino, huangana, añuje, majaz,
sachavaca, tigrillo, paujil…) o lo descarta como falsa alarma.

[Resultados](#resultados) · [Cómo funciona](#cómo-funciona) · [Decisiones](#decisiones-de-diseño) ·
[Uso](#uso) · [Límites](#límites) · [Licencias](#licencias-y-créditos)

En las cámaras de prueba, que el modelo nunca vio, el 82 % de los animales sale con nombre y de esos
acierta el 93 %; el resto queda marcado para revisión.

![La demo: un achuni (coatí) detectado y clasificado con 85 % de confianza](demo/captura.jpg)

## Resultados

Medidos una sola vez, con el modelo ya elegido, en las **8 cámaras de prueba**: el modelo no las vio
ni al entrenar ni al elegir entre arquitecturas. Son 1 462 recortes de 783 secuencias.

| Métrica | Valor |
|---|---:|
| Exactitud | 84,3 % |
| F1 macro (promedio de las 19 clases) | 0,823 |
| La especie correcta está entre las 3 primeras opciones | 93,4 % |
| Exactitud por secuencia (promediando las fotos de cada ráfaga) | 86,2 % |
| Recortes que reciben nombre (confianza de 50 % o más) | 82,2 % |
| Exactitud en esos recortes | 93,0 % |

En la práctica: de cada 100 animales, unos 82 salen con nombre y el modelo acierta en 93 de cada 100
de ellos; los otros 18 quedan como «No identificado», con las tres opciones más probables, para
que una persona los revise.

**El detector** (MegaDetector v5a con umbral 0,2), medido en todas las fotos de esas cámaras,
descarta 3 294 de 3 432 fotos vacías (96 %) y no detecta nada en 192 de 12 838 fotos con animales
(1,5 %).

![Matriz de confusión en las cámaras de prueba](resultados/matriz_confusion.png)

Los errores que quedan son los esperables: sajino y huangana (dos pecaríes muy parecidos, sobre todo
de noche), paujil y pava de Spix (dos crácidos) y vacas de noche que salen como sachavaca. La foto de
ejemplo de huangana de la demo sale como sajino por esa razón. La clase «vacío» es la más floja
(F1 0,41): en prueba hay solo 40 ejemplos y muchas falsas alarmas se parecen a un roedor o a un ave
pequeña; en ese caso la detección sale con nombre equivocado en vez de descartarse.

<details>
<summary>Resultados por clase</summary>

| Clase | Nombre científico | Precisión | Exhaustividad | F1 | Recortes de prueba |
|---|---|---:|---:|---:|---:|
| Venado | *Cervidae* | 0.97 | 0.97 | 0.97 | 73 |
| Achuni (coatí) | *Nasua nasua* | 0.94 | 0.92 | 0.93 | 106 |
| Tigrillo (ocelote) | *Leopardus pardalis* | 0.90 | 0.95 | 0.93 | 40 |
| Ganado vacuno | *Bos taurus* | 0.96 | 0.84 | 0.90 | 115 |
| Tamandúa | *Tamandua tetradactyla* | 0.90 | 0.90 | 0.90 | 115 |
| Roedor pequeño | *Rodentia* | 0.85 | 0.94 | 0.89 | 105 |
| Pava de Spix | *Penelope jacquacu* | 0.81 | 0.99 | 0.89 | 74 |
| Oso hormiguero gigante | *Myrmecophaga tridactyla* | 0.91 | 0.86 | 0.88 | 35 |
| Paujil | *Mitu salvini* | 0.95 | 0.82 | 0.88 | 77 |
| Añuje (agutí negro) | *Dasyprocta fuliginosa* | 0.89 | 0.87 | 0.88 | 135 |
| Majaz (paca) | *Cuniculus paca* | 0.81 | 0.89 | 0.85 | 56 |
| Zarigüeya (muca) | *Didelphidae* | 0.75 | 0.90 | 0.82 | 62 |
| Armadillo (carachupa) | *Dasypodidae* | 0.82 | 0.80 | 0.81 | 86 |
| Sajino (pecarí de collar) | *Pecari tajacu* | 0.81 | 0.78 | 0.80 | 113 |
| Manco (tayra) | *Eira barbara* | 0.75 | 0.81 | 0.78 | 26 |
| Otra ave | *Aves* | 0.88 | 0.64 | 0.74 | 76 |
| Huangana (pecarí de labio blanco) | *Tayassu pecari* | 0.75 | 0.68 | 0.71 | 95 |
| Sachavaca (tapir) | *Tapirus terrestris* | 0.53 | 0.94 | 0.67 | 33 |
| Sin animal (falsa alarma del detector) |  | 0.48 | 0.35 | 0.41 | 40 |

</details>

## Cómo funciona

```mermaid
flowchart LR
    F[Foto de la cámara] --> MD[MegaDetector v5a<br>cajas con confianza ≥ 0,2]
    MD -->|persona o vehículo| P[Se informa tal cual]
    MD -->|animal| R[Recorte cuadrado<br>de la caja + 15 %]
    R --> C[Clasificador<br>19 clases]
    C -->|«vacío»| X[Falsa alarma: se descarta]
    C -->|confianza ≥ 0,5| E[Especie]
    C -->|confianza < 0,5| N[«No identificado»<br>con las 3 opciones más probables]
```

1. **Detector.** MegaDetector v5a es un modelo abierto entrenado con millones de fotos de cámaras
   trampa de todo el mundo. No sabe de especies, pero es muy bueno separando fotos vacías de fotos
   con algo. Se usa con el umbral que recomiendan sus autores (0,2).
2. **Recorte.** Cada caja de animal se recorta en un cuadrado un 15 % más grande que la caja, así
   el clasificador ve al animal y un poco de su entorno, sin deformarlo.
3. **Clasificador.** Una EfficientNet-B0 preentrenada en ImageNet y ajustada con 7 120 recortes
   de 34 cámaras de la Orinoquía colombiana. Además de las 18 clases de fauna tiene una clase
   «vacío» para las falsas alarmas del detector (hojas, troncos, sombras, gotas en el lente).
4. **Umbral.** Si la clase más probable no llega al 50 %, la detección queda como «No
   identificado» y se muestran las tres opciones más probables. Es preferible pedir una revisión
   a dar un nombre equivocado.

## Decisiones de diseño

**Partición por cámara, no por foto.** Una cámara trampa dispara ráfagas de fotos casi iguales.
Si se reparten las fotos al azar, la misma ráfaga cae en entrenamiento y en prueba, y el modelo
parece mejor de lo que es. Aquí las cámaras de validación (7) y de prueba (8) no aparecen en el
entrenamiento (34), así que las métricas dicen cómo le irá al modelo en un lugar que nunca vio.
El reparto se eligió por búsqueda al azar para que cada clase tenga cerca del 15 % de sus fotos
en validación y otro 15 % en prueba; hay una prueba automática que verifica que ninguna cámara ni
secuencia se repita entre particiones.

**Dos fotos por secuencia y tope por clase.** De cada ráfaga se toman como máximo las dos fotos
donde el detector está más seguro, y cada clase aporta a lo sumo 350 secuencias. Sin esto, el
los sajinos (casi 25 000 fotos en el conjunto) y los añujes (14 000) dominarían el entrenamiento.

**Solo secuencias de una especie.** Al revisar las fotos de ejemplo apareció una de sajinos
etiquetada como coatí: en ese grupo mixto las etiquetas de las fotos se alternaban entre las dos
especies. Al medirlo, **519 de los 700 recortes de «vacío»** venían de secuencias con animales:
eran fotos marcadas como vacías donde el detector veía algo, casi siempre el animal entrando o
saliendo del cuadro. Entrenar con ellos le enseñaría al modelo a descartar animales reales. Ahora
solo se usan secuencias de una sola especie, y «vacío» sale solo de secuencias sin ningún animal.

**Una clase «vacío» en vez de subir el umbral del detector.** Subir el umbral de MegaDetector
quita falsas alarmas, pero también animales pequeños, lejanos o nocturnos. Es mejor dejar pasar
todo lo que supera 0,2 y que el clasificador, que ve el recorte de cerca, decida si es un animal.

**Grupos en vez de especies cuando no hay fotos suficientes.** Armadillos, venados, zarigüeyas,
roedores pequeños y «otras aves» son grupos: sus especies por separado tienen muy pocas fotos o
no se distinguen en una foto nocturna. Las clases desbalanceadas se compensan con pesos
proporcionales a 1/√n en la pérdida.

**EfficientNet-B0 en vez de ConvNeXt-Nano.** Se entrenaron las dos con los mismos datos y se
eligió por el F1 macro en validación: EfficientNet-B0 (4 millones de parámetros, 25 épocas) llegó a
0,847 y ConvNeXt-Nano (15 millones, 20 épocas) a 0,825. Además, EfficientNet-B0 pesa 16 MB en vez de
60 y es más rápida en CPU, que es donde corre la demo. El historial de cada entrenamiento está en
`resultados/entrenamiento_*.json`.

**fp32 en una GTX 1650.** El entrenamiento se hizo en una GPU de 4 GB. Con precisión mixta (fp16)
la pérdida daba NaN, un problema conocido de las GTX 16xx, así que se entrena en fp32 y la
precisión mixta queda como opción (`--amp`) para otras GPU.

## Uso

### Clasificar una carpeta de fotos

```bash
git clone https://github.com/Fred2605/clasificador-fototrampeo
cd clasificador-fototrampeo
pip install -e ".[detector]"
fototrampeo fotos_de_la_campaña/ --salida resultados.csv
```

La primera vez baja los pesos de MegaDetector (unos 280 MB) y los del clasificador (desde las
[versiones publicadas](https://github.com/Fred2605/clasificador-fototrampeo/releases)). Recorre las
subcarpetas y escribe un CSV con una fila por foto: resumen («2 × Sajino (pecarí de collar)»),
número de animales, especie principal, confianza y el detalle de cada detección en JSON. Con GPU
tarda menos de medio segundo por foto; en CPU, entre 5 y 15 segundos.

### Demo local

```bash
pip install -e ".[demo]"
python demo/app.py      # http://127.0.0.1:7860
```

### Reproducir el entrenamiento

```bash
pip install -e ".[detector,entrenamiento,pruebas]"
python scripts/preparar_datos.py seleccionar   # baja los metadatos y rehace el manifiesto (sale igual)
python scripts/preparar_datos.py descargar     # recortes de las fotos (~200 MB)
python scripts/entrenar.py --arquitectura efficientnet_b0.ra_in1k --epocas 25
python scripts/evaluar.py modelos/efficientnet_b0.pt  # escribe resultados/
pytest -q
```

### Estructura

```
fototrampeo/          paquete: detector, recortes, modelo, clasificación y línea de comandos
scripts/              preparar datos, entrenar, evaluar, elegir las fotos de ejemplo y armar el Space
datos/manifiesto.csv  qué foto se usa, su clase, su caja y su partición (las fotos no se guardan aquí)
resultados/           métricas en las cámaras de prueba y matriz de confusión
demo/                 aplicación Gradio y fotos de ejemplo
tests/                pruebas automáticas (corren en GitHub Actions)
```

## Límites

- **Una sola región.** Todas las fotos son de dos reservas del Meta, en Colombia, y de una sola
  campaña (2020). En otros bosques, con otras cámaras, a otra altura o con otro ángulo, la
  exactitud va a bajar. Antes de usarlo en un proyecto real hay que medirlo con unos cientos de
  fotos etiquetadas de ese lugar.
- **Solo conoce 18 grupos.** Puma, jaguar, monos, ardillas, zorros, caballos, reptiles y otras
  especies con pocas fotos en el conjunto no están entre las clases. Una foto de ellas va a salir
  como la especie más parecida o como «No identificado».
- **Sin personas en el entrenamiento.** LILA no publica las fotos con personas. Las personas las
  reconoce MegaDetector, no el clasificador.
- **No cuenta individuos.** Cuenta detecciones por foto. Para abundancias hace falta agrupar por
  secuencia y aplicar el criterio del estudio (por ejemplo, el máximo de individuos por evento).
- **Ayuda, no reemplaza, la revisión.** Está pensado para ordenar miles de fotos y mandar a
  revisión solo lo dudoso. Los registros raros o importantes deben confirmarse a mano.

## Licencias y créditos

- **Código:** MIT (ver [LICENSE](LICENSE)).
- **Datos:** [Orinoquía Camera Traps](https://lila.science/datasets/orinoquia-camera-traps/),
  publicado en LILA BC con licencia CDLA-Permissive-1.0. Cita: Vélez J, McShea W, Shamon H,
  Castiblanco-Camacho PJ, Tabak MA, Chalmers C, Fergus P, Fieberg J. 2023. An evaluation of
  platforms for processing camera-trap data using artificial intelligence. *Methods in Ecology and
  Evolution* 14(2): 459–477. Más detalles en [datos/README.md](datos/README.md).
- **Detector:** [MegaDetector](https://github.com/agentmorris/MegaDetector) (licencia MIT). Para
  correr usa YOLOv5, que tiene licencia **AGPL-3.0**: si distribuyes un servicio basado en este
  proyecto, revisa lo que eso implica.
- **Pesos preentrenados:** [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0).
- Las fotos de ejemplo de la demo son del mismo conjunto de datos, de cámaras de prueba.
