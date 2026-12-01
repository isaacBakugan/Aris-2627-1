"""SimCity simplificado — Tarea 5 (grupal).

Aris: 
Integrantes:
- Máximo Mujica 30727257
- Verónica Girón 29908725
- Diego Goncalves 30124687

Decisiones de diseño

1. Distancia: se usa la distancia Manhattan entre las celdas más cercanas de las
   dos zonas (de borde a borde). Dos zonas que se tocan están a distancia 1.
   "A 10 celdas o menos" significa distancia <= 10. Una zona nunca se cuenta a
   sí misma.

2. Votos: votos_crecer = suma de los votos de 1; votos_decrecer = 2 × cantidad
   de causas de decrecimiento. Si crecer > decrecer, el nivel sube 1; si
   decrecer > crecer, el nivel baja 1; si empatan, no cambia. Como máximo se
   sube o se baja un solo nivel por tick.

3. Topes: el nivel de una zona siempre queda en [0, 27]. Una zona solo
   "decreció" (decreased_last_tick = True) si su nivel realmente bajó; una zona
   en nivel 0 con más votos de decrecimiento no decrece.

4. Tráfico: el tráfico base de una celda de arteria es la suma de sqrt(nivel)
   de las zonas adyacentes a la celda (arriba/abajo/izquierda/derecha). El
   tráfico final es max(base propia, base de las celdas de arteria adyacentes).
   Es un solo paso, sin propagación en cadena. Se guarda como float.

5. Tráfico >= 10: se dibuja con 2 dígitos dentro de la celda de 3 caracteres;
   si es > 99 se muestra 99. Se dibuja el entero redondeado y solo si el
   tráfico es > 1. (Lo implementa render, pero se documenta aquí.)

6. Primer tick: decreased_last_tick empieza en False y prev_traffic = traffic,
   así que en el primer tick nada "decreció".

7. Arterias: solo se permite el cruce perpendicular (se dibuja :+:). Un solape
   paralelo con otra arteria, una arteria que sale de la cuadrícula o una
   arteria sobre una zona dan Error y no modifican la cuadrícula.
"""

from __future__ import annotations

import json  # noqa: F401  (usar para guardar/cargar la ciudad)
import math
import sys
from dataclasses import dataclass, field


ROWS: int = 15
COLS: int = 29
CELL_WIDTH: int = 3
ZONE_SIZE: int = 3
MAX_LEVEL: int = 27
DISTANCE_LIMIT: int = 10
COLUMN_NAMES: list[str] = [chr(ord("A") + i) for i in range(26)] + ["AA", "AB", "AC"]

ZONE_KINDS: tuple[str, ...] = ("r", "c", "i")
NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

#MODELO
@dataclass
class Zone:
    """A 3x3 zone. (row, col) is the top-left cell, 0-based."""

    kind: str  # "r" | "c" | "i"
    row: int
    col: int
    level: int = 0
    decreased_last_tick: bool = False

@dataclass
class RoadCell:
    """One road cell. A crossing has both horizontal and vertical set."""

    horizontal: bool
    vertical: bool
    traffic: float = 0.0
    prev_traffic: float = 0.0

@dataclass
class City:
    """Whole game state. Roads are keyed by (row, col), 0-based."""

    zones: list[Zone] = field(default_factory=list)
    roads: dict[tuple[int, int], RoadCell] = field(default_factory=dict)

# ===== SIMULACION IMPLEMENTADA =====

def zone_cells(zone: Zone) -> list[tuple[int, int]]:
    """Return the 9 (row, col) cells covered by the zone, in reading order."""
    return [
        (zone.row + dr, zone.col + dc)
        for dr in range(ZONE_SIZE)
        for dc in range(ZONE_SIZE)
    ]

def _axis_gap(start_a: int, start_b: int) -> int:
    """Gap along one axis between two ZONE_SIZE-long segments (0 if they overlap)."""
    end_a = start_a + ZONE_SIZE - 1
    end_b = start_b + ZONE_SIZE - 1
    return max(0, start_b - end_a, start_a - end_b)

def zone_distance(a: Zone, b: Zone) -> int:
    """Manhattan distance between the closest cells of two zones (decision 1)."""
    return _axis_gap(a.row, b.row) + _axis_gap(a.col, b.col)

def _nearby_zones(city: City, zone: Zone) -> list[Zone]:
    """Other zones within DISTANCE_LIMIT of `zone` (never the zone itself)."""
    return [
        other
        for other in city.zones
        if other is not zone and zone_distance(zone, other) <= DISTANCE_LIMIT
    ]

def _perimeter_cells(zone: Zone) -> list[tuple[int, int]]:
    """The 12 cells orthogonally adjacent to the zone's border (no diagonals)."""
    cells: list[tuple[int, int]] = []
    for offset in range(ZONE_SIZE):
        cells.append((zone.row - 1, zone.col + offset))          # above
        cells.append((zone.row + ZONE_SIZE, zone.col + offset))  # below
        cells.append((zone.row + offset, zone.col - 1))          # left
        cells.append((zone.row + offset, zone.col + ZONE_SIZE))  # right
    return cells

def adjacent_road_cells(city: City, zone: Zone) -> list[tuple[int, int]]:
    """Road cells touching the zone's perimeter (max 12 positions, no diagonals)."""
    return [cell for cell in _perimeter_cells(zone) if cell in city.roads]

def _zone_at(city: City) -> dict[tuple[int, int], Zone]:
    """Map every cell covered by a zone to that zone."""
    lookup: dict[tuple[int, int], Zone] = {}
    for zone in city.zones:
        for cell in zone_cells(zone):
            lookup[cell] = zone
    return lookup

def update_traffic(city: City) -> None:
    """Move traffic to prev_traffic and recompute traffic (decision 4).

    base(cell) = sum of sqrt(level) of the zones orthogonally adjacent to the cell.
    traffic(cell) = max(base(cell), base(n) for each adjacent road cell n).
    Single pass: no chained propagation.
    """
    zone_lookup = _zone_at(city)

    base: dict[tuple[int, int], float] = {}
    for (row, col) in city.roads:
        touching: list[Zone] = []
        for dr, dc in NEIGHBOR_OFFSETS:
            zone = zone_lookup.get((row + dr, col + dc))
            # A cell outside a 3x3 zone can touch it on one side only, but guard anyway.
            if zone is not None and all(zone is not z for z in touching):
                touching.append(zone)
        base[(row, col)] = sum(math.sqrt(z.level) for z in touching)

    for (row, col), road in city.roads.items():
        value = base[(row, col)]
        for dr, dc in NEIGHBOR_OFFSETS:
            neighbor = (row + dr, col + dc)
            if neighbor in base:
                value = max(value, base[neighbor])
        road.prev_traffic = road.traffic
        road.traffic = value

def residential_votes(city: City, zone: Zone) -> tuple[int, int]:
    """Return (grow, shrink) votes for a residential zone. Shrink is already x2."""
    grow = 0
    shrink_causes = 0
    root = math.sqrt(zone.level)

    for cell in adjacent_road_cells(city, zone):
        grow += 1
        if city.roads[cell].traffic > 5:
            shrink_causes += 1

    nearby_industrial = 0
    for other in _nearby_zones(city, zone):
        if other.kind == "i":
            nearby_industrial += 1
            if other.level < 18:
                grow += 1
        elif other.kind == "c":
            if other.level > root:
                grow += 1
            if other.decreased_last_tick:
                shrink_causes += 1

    # Every nearby industrial zone from the 11th on is a shrink cause.
    shrink_causes += max(0, nearby_industrial - 10)
    return grow, 2 * shrink_causes

def commercial_votes(city: City, zone: Zone) -> tuple[int, int]:
    """Return (grow, shrink) votes for a commercial zone. Shrink is already x2."""
    grow = 0
    shrink_causes = 0
    root = math.sqrt(zone.level)

    for cell in adjacent_road_cells(city, zone):
        road = city.roads[cell]
        if road.traffic > 5:
            grow += 1
        if road.traffic < road.prev_traffic:
            shrink_causes += 1

    for other in _nearby_zones(city, zone):
        if other.kind == "r":
            grow += 1
            if other.decreased_last_tick:
                shrink_causes += 1
        elif other.kind == "i":
            if other.level > root:
                grow += 1
            if other.decreased_last_tick:
                shrink_causes += 1

    return grow, 2 * shrink_causes

def industrial_votes(city: City, zone: Zone) -> tuple[int, int]:
    """Return (grow, shrink) votes for an industrial zone. Shrink is already x2."""
    grow = len(adjacent_road_cells(city, zone))
    shrink_causes = 0
    root = math.sqrt(zone.level)

    for other in _nearby_zones(city, zone):
        if other.kind == "r":
            grow += 1
        elif other.kind == "c" and other.level > root:
            grow += 1
        if other.decreased_last_tick:
            shrink_causes += 1

    return grow, 2 * shrink_causes

VOTERS = {
    "r": residential_votes,
    "c": commercial_votes,
    "i": industrial_votes,
}

def apply_votes(zone: Zone, grow: int, shrink: int) -> None:
    """Move the level one step toward the winning side, clamped to [0, MAX_LEVEL]."""
    old_level = zone.level
    if grow > shrink:
        zone.level = min(MAX_LEVEL, old_level + 1)
    elif shrink > grow:
        zone.level = max(0, old_level - 1)
    zone.decreased_last_tick = zone.level < old_level

def tick(city: City) -> None:
    """Advance the simulation one tick (synchronous update).

    (a) votes of every zone are computed on the current state,
    (b) then all levels and decreased_last_tick are updated,
    (c) then road traffic is recomputed from the new levels.
    """
    votes = [VOTERS[zone.kind](city, zone) for zone in city.zones]
    for zone, (grow, shrink) in zip(city.zones, votes):
        apply_votes(zone, grow, shrink)
    update_traffic(city)

# ===== COMANDOS =====

def parse_column(text: str) -> int:
    """Convert a column name to a 0-based index.

    - Case-insensitive: "a" and "A" -> 0, "ac" / "AC" -> 28.
    - Valid names are the ones in COLUMN_NAMES (A..Z, AA, AB, AC).
    - Raise ValueError for anything else (e.g. "AD", "1", "").
    """
    cleaned = text.strip().upper()
    if cleaned in COLUMN_NAMES:
        return COLUMN_NAMES.index(cleaned)
    raise ValueError(f"Columna inválida: {text}")

def parse_row(text: str) -> int:
    """Convert a 1-based row label ("1".."15") to a 0-based index (0..14).

    - Raise ValueError if the text is not an integer or is out of 1..ROWS.
    """
    try:
        val = int(text.strip())
    except ValueError:
        raise ValueError(f"Fila inválida: {text}")

    if 1 <= val <= ROWS:
        return val - 1
    raise ValueError(f"Fila fuera de rango: {text}")


def occupied_cells(city: City) -> set[tuple[int, int]]:
    """Return every (row, col) occupied by a zone (all 9 cells) or by a road cell.

    Tip: use zone_cells(zone) for zones and city.roads.keys() for roads.
    """
    occupied = set(city.roads.keys())
    for zone in city.zones:
        occupied.update(zone_cells(zone))
    return occupied


def add_zone(city: City, kind: str, col_text: str, row_text: str) -> str | None:
    """Add a new level-0 zone of `kind` ("r", "c" or "i") with top-left at (col, row).

    Commands: `r <col> <row>`, `c <col> <row>`, `i <col> <row>` (e.g. `r c 4`
    creates a residential zone covering C4:E6).
    """
    try:
        col = parse_column(col_text)
        row = parse_row(row_text)
    except ValueError:
        return "Error: celda inválida"

    # Verify that the zone 3x3 does not go out of the grid
    if col + ZONE_SIZE > COLS or row + ZONE_SIZE > ROWS:
        return "Error: la zona se sale de la cuadrícula"

    new_zone = Zone(kind=kind, row=row, col=col)
    occupied = occupied_cells(city)

    # Verify that none of its 9 cells is occupied by another zone or road
    for cell in zone_cells(new_zone):
        if cell in occupied:
            return "Error: la celda está ocupada"

    city.zones.append(new_zone)
    return None

def add_road(city: City, col_text: str, row_text: str, end_text: str) -> str | None:
    """Add a road starting at (col, row). Command: `a <col> <row> <end>`.

    - If end_text is a column (letter, case-insensitive) the road is horizontal
      along `row`, from col to that column: `a c 7 p` = C7..P7.
    - If end_text is a number the road is vertical along `col`, from row to
      that row: `a F 4 9` = F4..F9.
    """
    try:
        start_col = parse_column(col_text)
        start_row = parse_row(row_text)
    except ValueError:
        return "Error: celda inicial inválida"

    end_clean = end_text.strip()

    # Determine if the road is horizontal or vertical according to the final argument
    if end_clean.isalpha():
        try:
            end_col = parse_column(end_clean)
        except ValueError:
            return "Error: columna final inválida"
        is_horizontal = True
        c_min, c_max = min(start_col, end_col), max(start_col, end_col)
        road_cells = [(start_row, c) for c in range(c_min, c_max + 1)]
    elif end_clean.isdigit():
        try:
            end_row = parse_row(end_clean)
        except ValueError:
            return "Error: fila final inválida"
        is_horizontal = False
        r_min, r_max = min(start_row, end_row), max(start_row, end_row)
        road_cells = [(r, start_col) for r in range(r_min, r_max + 1)]
    else:
        return "Error: fin de arteria inválido"

    # 1. Validation: do not overlap with existing zones
    zone_cells_occupied = {cell for z in city.zones for cell in zone_cells(z)}
    for cell in road_cells:
        if cell in zone_cells_occupied:
            return "Error: la celda está ocupada por una zona"

    # 2. Validation: do not overlap with existing roads (Decision 7)
    for cell in road_cells:
        if cell in city.roads:
            existing = city.roads[cell]
            if is_horizontal and existing.horizontal:
                return "Error: la arteria se solapa con una arteria horizontal existente"
            if not is_horizontal and existing.vertical:
                return "Error: la arteria se solapa con una arteria vertical existente"

    # 3. Apply changes only after validating all cells
    for cell in road_cells:
        if cell in city.roads:
            # Perpendicular intersection: the alternate orientation is activated
            if is_horizontal:
                city.roads[cell].horizontal = True
            else:
                city.roads[cell].vertical = True
        else:
            city.roads[cell] = RoadCell(
                horizontal=is_horizontal,
                vertical=not is_horizontal,
                traffic=0.0,
                prev_traffic=0.0,
            )

    return None

# ===== RENDER & FILES (TODO: Persona 3) =====

def render(city: City) -> str:
    """Return the full grid as text: a column header + 15 rows, cells 3 chars wide.

    Layout (already done in this placeholder): each line starts with a 2-char
    row label (`str(row + 1).ljust(2)`), then 29 cells of CELL_WIDTH chars.

    (Diego o Verónica terminen esto):
    - Zones: each zone fills its 3x3 cells (9 x 3 chars) with its kind letter
      ("r", "c", "i"). The first `level` letters, in reading order (left to
      right, then top to bottom over the 9x3 characters), are UPPERCASE.
      Example: level 16 -> 9 uppercase letters in the first line, 7 in the second.
    - Horizontal road cell: "===".
    - Vertical road cell: "| |".
    - Crossing (horizontal and vertical): ":+:".
    - Traffic (decision 5): if traffic > 1, draw round(traffic) capped at 99.
      Vertical: number in the center ("|4|"; two digits -> "|12" or similar).
      Horizontal: the number replaces the symbol ("=4=" or " 4 "; two digits
      e.g. "=12"/"12="). Keep every cell exactly CELL_WIDTH chars.
    """
    header = " " * 2 + "".join(name.rjust(2).ljust(CELL_WIDTH) for name in COLUMN_NAMES)
    lines = [header.rstrip()]
    for row in range(ROWS):
        cells = [" " * CELL_WIDTH for _ in range(COLS)]
        lines.append((str(row + 1).ljust(2) + "".join(cells)).rstrip())
    return "\n".join(lines)

def save_city(city: City, path: str) -> None:
    """Save the city to `path` (relative path) as JSON using only the stdlib.

    Suggested format:
        {
          "zones": [{"kind": "r", "row": 3, "col": 2, "level": 5,
                     "decreased_last_tick": false}, ...],
          "roads": [{"row": 6, "col": 2, "horizontal": true, "vertical": false,
                     "traffic": 2.0, "prev_traffic": 1.0}, ...]
        }
    (dict keys must be strings in JSON, so roads go in a list with row/col.)
    Raise OSError if the file cannot be written; main() prints the error.
    """
    raise NotImplementedError("Error: comando no implementado")

def load_city(path: str) -> City:
    """Load a city saved by save_city and return a NEW City (it replaces the old one).

    Raise OSError if the file does not exist / cannot be read, and ValueError
    (json.JSONDecodeError is one) or KeyError/TypeError if the content is
    invalid. main() turns those into a message starting with "Error".
    The delivered `ciudad.txt` must be loadable with this function.
    """
    raise NotImplementedError("Error: comando no implementado")

# ===== MAIN =====

HELP_TEXT: str = """\
=== SimCity simplificado ===
Comandos:
  r <columna> <fila>          Crea una zona residencial de 3x3 (ej.: r c 4)
  c <columna> <fila>          Crea una zona comercial de 3x3   (ej.: c h 2)
  i <columna> <fila>          Crea una zona industrial de 3x3  (ej.: i m 10)
  a <columna> <fila> <fin>    Crea una arteria vial:
                                fin = letra  -> horizontal (ej.: a c 7 p)
                                fin = número -> vertical   (ej.: a f 4 9)
  guardar <archivo>           Guarda la ciudad (ej.: guardar ciudad.txt)
  cargar <archivo>            Carga una ciudad y reemplaza la actual
  ayuda                       Muestra estas instrucciones
  salir                       Termina el juego
  (Enter sin escribir nada)   Avanza un tick del reloj
Notas:
  - Columnas A..AC (mayúscula o minúscula), filas 1..15.
  - La celda indicada es la esquina superior izquierda de la zona.
  - Las mayúsculas de una zona muestran su nivel (0 a 27).
  - Los números sobre las arterias muestran el tráfico."""

def _run_command(city: City, line: str) -> City:
    """Execute one non-empty command line and return the (possibly new) city."""
    parts = line.split()
    command = parts[0].lower()
    args = parts[1:]

    try:
        if command in ZONE_KINDS:
            if len(args) != 2:
                print(f"Error: uso: {command} <columna> <fila>")
                return city
            error = add_zone(city, command, args[0], args[1])
            if error is not None:
                print(error)
            else:
                print(render(city))
        elif command == "a":
            if len(args) != 3:
                print("Error: uso: a <columna> <fila> <fin>")
                return city
            error = add_road(city, args[0], args[1], args[2])
            if error is not None:
                print(error)
            else:
                print(render(city))
        elif command == "guardar":
            if not args:
                print("Error: uso: guardar <ruta_archivo>")
                return city
            path = line.split(maxsplit=1)[1].strip()
            save_city(city, path)
            print(f"Ciudad guardada en {path}")
        elif command == "cargar":
            if not args:
                print("Error: uso: cargar <ruta_archivo>")
                return city
            path = line.split(maxsplit=1)[1].strip()
            city = load_city(path)
            print(render(city))
        else:
            print("Error: comando inválido")
    except NotImplementedError:
        print("Error: comando no implementado")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Error: no se pudo completar el comando ({exc})")
    return city

def main() -> int:
    """Read commands from stdin until `salir` or EOF. Returns the exit code."""
    city = City()
    print(HELP_TEXT)
    print()
    print(render(city))
    while True:
        try:
            line = input("> ")
        except EOFError:
            print()
            return 0

        stripped = line.strip()
        if stripped == "":
            tick(city)
            print(render(city))
        elif stripped.lower() == "salir":
            return 0
        elif stripped.lower() == "ayuda":
            print(HELP_TEXT)
        else:
            city = _run_command(city, stripped)

if __name__ == "__main__":
    sys.exit(main())