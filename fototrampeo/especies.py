"""Clases que reconoce el clasificador.

Cada clase junta una o más categorías del conjunto Orinoquía Camera Traps (LILA BC).
Los nombres comunes son los de la Amazonía peruana cuando existen; entre paréntesis va
el nombre más usado en el resto de Sudamérica.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Clase:
    clave: str           # identificador estable (se guarda en el modelo y en los CSV)
    nombre: str          # nombre común para mostrar
    otro_nombre: str     # nombre alternativo, o '' si no hay
    cientifico: str      # especie, o el grupo taxonómico si la clase junta varias
    origen: tuple        # categorías de Orinoquía que forman la clase

    @property
    def etiqueta(self):
        return f'{self.nombre} ({self.otro_nombre})' if self.otro_nombre else self.nombre


CLASES = (
    Clase('sajino', 'Sajino', 'pecarí de collar', 'Pecari tajacu', ('collared_peccary',)),
    Clase('huangana', 'Huangana', 'pecarí de labio blanco', 'Tayassu pecari', ('white-lipped_peccary',)),
    Clase('anuje', 'Añuje', 'agutí negro', 'Dasyprocta fuliginosa', ('black_agouti',)),
    Clase('majaz', 'Majaz', 'paca', 'Cuniculus paca', ('spotted_paca',)),
    Clase('armadillo', 'Armadillo', 'carachupa', 'Dasypodidae', ('unknown_armadillo', 'giant_armadillo')),
    Clase('achuni', 'Achuni', 'coatí', 'Nasua nasua', ('south_american_coati',)),
    Clase('sachavaca', 'Sachavaca', 'tapir', 'Tapirus terrestris', ('lowland_tapir',)),
    Clase('tamandua', 'Tamandúa', '', 'Tamandua tetradactyla', ('southern_tamandua',)),
    Clase('oso_hormiguero', 'Oso hormiguero gigante', '', 'Myrmecophaga tridactyla', ('giant_anteater',)),
    Clase('venado', 'Venado', '', 'Cervidae', ('unknown_cervid', 'white-tailed_deer', 'red_brocket_deer')),
    Clase('manco', 'Manco', 'tayra', 'Eira barbara', ('tayra',)),
    Clase('tigrillo', 'Tigrillo', 'ocelote', 'Leopardus pardalis', ('ocelot',)),
    Clase('zarigueya', 'Zarigüeya', 'muca', 'Didelphidae', ('unknown_possum',)),
    Clase('roedor', 'Roedor pequeño', '', 'Rodentia', ('rodent',)),
    Clase('paujil', 'Paujil', '', 'Mitu salvini', ('salvins_curassow',)),
    Clase('pava_spix', 'Pava de Spix', '', 'Penelope jacquacu', ('spixs_guan',)),
    Clase('ave', 'Otra ave', '', 'Aves', ('unknown_bird', 'amazonian_motmot', 'unknown_nightjar')),
    Clase('ganado', 'Ganado vacuno', '', 'Bos taurus', ('cattle',)),
    # Recortes que el detector marcó como animal en fotos sin animales (hojas, troncos, sombras).
    # Con esta clase el clasificador aprende a descartar las falsas alarmas del detector.
    Clase('vacio', 'Sin animal', 'falsa alarma del detector', '—', ('empty',)),
)

POR_CLAVE = {c.clave: c for c in CLASES}
CLAVES = tuple(c.clave for c in CLASES)
DESDE_ORINOQUIA = {cat: c.clave for c in CLASES for cat in c.origen}
