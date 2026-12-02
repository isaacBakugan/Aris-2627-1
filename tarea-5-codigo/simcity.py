"""Sim SimCity - Assignment 5.

Team: Aris
Members:
- Máximo Mujica 30727257
- Verónica Girón 29908725
- Diego Goncalves 30124687

Design decisions:
1. Distance is Manhattan distance between the closest cells of two zones.
   Nearby means distance <= 10; a zone never counts itself.
2. Growth causes count as one vote and decline causes as two. The winning
   side changes the level by one; ties leave it unchanged.
3. Levels stay within [0, 27]. Only an actual drop sets decreased_last_tick.
4. Road base traffic sums sqrt(level) for orthogonally adjacent zones.
   Final traffic is the maximum of its own base and adjacent road bases,
   in one step without chained propagation.
5. Traffic above one is rounded for display. Horizontal traffic repeats
   a single digit, as in Figure 5. Two digits use '=12', '|12' or ':12';
   displayed values are capped at 99 without changing stored traffic.
6. New zones have no previous decline; new roads start with zero traffic.
   Each tick evaluates all votes before changing levels, then updates
   traffic. Saving and loading preserves the previous-tick history.
7. Only perpendicular road crossings may overlap. Invalid placements
   leave the city unchanged.

The board needs 89 characters: two for row labels and 29 * 3 for cells.
This preserves cell width and alignment despite the stated width of 88.
"""

from __future__ import annotations

import json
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

@dataclass
class Zone:
    """A 3x3 zone. (row, col) is the top-left cell, 0-based."""

    kind: str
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
        cells.append((zone.row - 1, zone.col + offset))
        cells.append((zone.row + ZONE_SIZE, zone.col + offset))
        cells.append((zone.row + offset, zone.col - 1))
        cells.append((zone.row + offset, zone.col + ZONE_SIZE))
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
    """
    Move traffic to prev_traffic and recompute traffic (decision 4).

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

    shrink_causes += max(0, nearby_industrial - 10)
    return grow, 2 * shrink_causes

def commercial_votes(city: City, zone: Zone) -> tuple[int, int]:
    """Return (grow, shrink) votes; decline votes already count twice.
    The traffic-decline rule counts all road cells, without an adjacency limit.
    """
    grow = 0
    shrink_causes = 0
    root = math.sqrt(zone.level)

    for cell in adjacent_road_cells(city, zone):
        road = city.roads[cell]
        if road.traffic > 5:
            grow += 1

    for road in city.roads.values():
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
    """
    Advance the simulation one tick (synchronous update).

    (a) votes of every zone are computed on the current state,
    (b) then all levels and decreased_last_tick are updated,
    (c) then road traffic is recomputed from the new levels.
    """
    votes = [VOTERS[zone.kind](city, zone) for zone in city.zones]
    for zone, (grow, shrink) in zip(city.zones, votes):
        apply_votes(zone, grow, shrink)
    update_traffic(city)


def parse_column(text: str) -> int:
    """
    Convert a column name to a 0-based index.

    - Case-insensitive: "a" and "A" -> 0, "ac" / "AC" -> 28.
    - Valid names are the ones in COLUMN_NAMES (A..Z, AA, AB, AC).
    - Raise ValueError for anything else (e.g. "AD", "1", "").
    """
    cleaned = text.strip().upper()
    if cleaned in COLUMN_NAMES:
        return COLUMN_NAMES.index(cleaned)
    raise ValueError(f"Columna inválida: {text}")

def parse_row(text: str) -> int:
    """
    Convert a 1-based row label ("1".."15") to a 0-based index (0..14).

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
    """
    Return every (row, col) occupied by a zone (all 9 cells) or by a road cell.

    Tip: use zone_cells(zone) for zones and city.roads.keys() for roads.
    """
    occupied = set(city.roads.keys())
    for zone in city.zones:
        occupied.update(zone_cells(zone))
    return occupied


def add_zone(city: City, kind: str, col_text: str, row_text: str) -> str | None:
    """
    Add a new level-0 zone of `kind` ("r", "c" or "i") with top-left at (col, row).

    Commands: `r <col> <row>`, `c <col> <row>`, `i <col> <row>` (e.g. `r c 4`
    creates a residential zone covering C4:E6).
    Reject unknown zone types before changing the city.
    """
    if kind not in ZONE_KINDS:
        return "Error: tipo de zona inválido"

    try:
        col = parse_column(col_text)
        row = parse_row(row_text)
    except ValueError:
        return "Error: celda inválida"

    if col + ZONE_SIZE > COLS or row + ZONE_SIZE > ROWS:
        return "Error: la zona se sale de la cuadrícula"

    new_zone = Zone(kind=kind, row=row, col=col)
    occupied = occupied_cells(city)

    for cell in zone_cells(new_zone):
        if cell in occupied:
            return "Error: la celda está ocupada"

    city.zones.append(new_zone)
    return None

def add_road(city: City, col_text: str, row_text: str, end_text: str) -> str | None:
    """
    Add a road starting at (col, row). Command: `a <col> <row> <end>`.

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

    zone_cells_occupied = {cell for z in city.zones for cell in zone_cells(z)}
    for cell in road_cells:
        if cell in zone_cells_occupied:
            return "Error: la celda está ocupada por una zona"

    for cell in road_cells:
        if cell in city.roads:
            existing = city.roads[cell]
            if is_horizontal and existing.horizontal:
                return "Error: la arteria se solapa con una arteria horizontal existente"
            if not is_horizontal and existing.vertical:
                return "Error: la arteria se solapa con una arteria vertical existente"

    for cell in road_cells:
        if cell in city.roads:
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


def _format_road_cell(road: RoadCell) -> str:
    """Format one road cell as an exact CELL_WIDTH-char string."""
    if road.traffic > 1:
        value = min(99, round(road.traffic))
        text = str(value)
        if road.horizontal and road.vertical:
            return f":{text}:" if len(text) == 1 else f":{text}"
        if road.vertical:
            return f"|{text}|" if len(text) == 1 else f"|{text}"
        return text * CELL_WIDTH if len(text) == 1 else f"={text}"

    if road.horizontal and road.vertical:
        return ":+:"
    if road.vertical:
        return "| |"
    return "==="


def render(city: City) -> str:
    """Draw the header and 15 rows, with three characters per cell.
    Zone levels appear as uppercase letters in reading order.
    """
    header = " " * 2 + "".join(name.rjust(2).ljust(CELL_WIDTH) for name in COLUMN_NAMES)
    lines = [header]
    for row in range(ROWS):
        cells = [" " * CELL_WIDTH for _ in range(COLS)]

        for zone in city.zones:
            zone_row = row - zone.row
            if not 0 <= zone_row < ZONE_SIZE:
                continue
            for offset in range(ZONE_SIZE):
                first_letter = zone_row * ZONE_SIZE * CELL_WIDTH + offset * CELL_WIDTH
                cells[zone.col + offset] = "".join(
                    zone.kind.upper() if first_letter + index < zone.level else zone.kind
                    for index in range(CELL_WIDTH)
                )

        for col in range(COLS):
            road = city.roads.get((row, col))
            if road is not None:
                cells[col] = _format_road_cell(road)

        lines.append(str(row + 1).ljust(2) + "".join(cells))
    return "\n".join(lines)

def save_city(city: City, path: str) -> None:
    """Save zones, roads and their previous-tick history as JSON."""
    data = {
        "zones": [
            {
                "kind": zone.kind,
                "row": zone.row,
                "col": zone.col,
                "level": zone.level,
                "decreased_last_tick": zone.decreased_last_tick,
            }
            for zone in city.zones
        ],
        "roads": [
            {
                "row": row,
                "col": col,
                "horizontal": road.horizontal,
                "vertical": road.vertical,
                "traffic": road.traffic,
                "prev_traffic": road.prev_traffic,
            }
            for (row, col), road in sorted(city.roads.items())
        ],
    }
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def _is_int(value: object) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    """Return True if value is a finite int/float and not a bool."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def load_city(path: str) -> City:
    """Validate the file and return a new city.
    Invalid data leaves the current city unchanged.
    """
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("formato de ciudad inválido")
    raw_zones = data["zones"]
    raw_roads = data["roads"]
    if not isinstance(raw_zones, list) or not isinstance(raw_roads, list):
        raise ValueError("formato de ciudad inválido")

    city = City()
    occupied: set[tuple[int, int]] = set()

    for item in raw_zones:
        if not isinstance(item, dict):
            raise ValueError("zona inválida")
        kind = item["kind"]
        row = item["row"]
        col = item["col"]
        level = item["level"]
        decreased = item.get("decreased_last_tick", False)

        if kind not in ZONE_KINDS:
            raise ValueError("tipo de zona inválido")
        if not (_is_int(row) and _is_int(col) and _is_int(level)):
            raise ValueError("coordenadas o nivel inválidos")
        if not isinstance(decreased, bool):
            raise ValueError("estado de decrecimiento inválido")
        if not (0 <= row <= ROWS - ZONE_SIZE and 0 <= col <= COLS - ZONE_SIZE):
            raise ValueError("zona fuera de la cuadrícula")
        if not (0 <= level <= MAX_LEVEL):
            raise ValueError("nivel de zona fuera de rango")

        zone = Zone(
            kind=kind,
            row=row,
            col=col,
            level=level,
            decreased_last_tick=decreased,
        )
        cells = zone_cells(zone)
        if any(cell in occupied for cell in cells):
            raise ValueError("zonas solapadas en el archivo")
        occupied.update(cells)
        city.zones.append(zone)

    for item in raw_roads:
        if not isinstance(item, dict):
            raise ValueError("arteria inválida")
        row = item["row"]
        col = item["col"]
        horizontal = item["horizontal"]
        vertical = item["vertical"]
        traffic = item.get("traffic", 0.0)
        prev_traffic = item.get("prev_traffic", 0.0)

        if not (_is_int(row) and _is_int(col)):
            raise ValueError("coordenadas de arteria inválidas")
        if not (0 <= row < ROWS and 0 <= col < COLS):
            raise ValueError("arteria fuera de la cuadrícula")
        if not (isinstance(horizontal, bool) and isinstance(vertical, bool)):
            raise ValueError("orientación de arteria inválida")
        if not (horizontal or vertical):
            raise ValueError("arteria sin orientación")
        if not (_is_number(traffic) and _is_number(prev_traffic)):
            raise ValueError("tráfico inválido")
        if traffic < 0 or prev_traffic < 0:
            raise ValueError("tráfico negativo")

        coord = (row, col)
        if coord in occupied or coord in city.roads:
            raise ValueError("arteria solapada en el archivo")

        city.roads[coord] = RoadCell(
            horizontal=horizontal,
            vertical=vertical,
            traffic=float(traffic),
            prev_traffic=float(prev_traffic),
        )

    return city


HELP_TEXT: str = """\
=== SimCity ===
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

def _split_cell_token(token: str) -> tuple[str, str] | None:
    """Split a compact cell token like 'c4' or 'AB12' into ('c', '4') or ('AB', '12')."""
    idx = 0
    while idx < len(token) and token[idx].isalpha():
        idx += 1
    if idx == 0 or idx == len(token):
        return None
    col_part, row_part = token[:idx], token[idx:]
    if not row_part.isdigit():
        return None
    return col_part, row_part


def _run_command(city: City, line: str) -> City:
    """Execute one non-empty command line and return the (possibly new) city."""
    parts = line.split()
    command = parts[0].lower()
    args = parts[1:]

    if ((command in ZONE_KINDS and len(args) == 1)
            or (command == "a" and len(args) == 2)):
        cell = _split_cell_token(args[0])
        if cell is not None:
            args = [cell[0], cell[1]] + args[1:]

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
    except OSError:
        print("Error: no se pudo acceder al archivo; verifica la ruta y los permisos")
    except json.JSONDecodeError:
        print("Error: el archivo no contiene una ciudad JSON válida")
    except UnicodeError:
        print("Error: el archivo debe estar codificado en UTF-8")
    except (KeyError, TypeError):
        print("Error: el archivo de ciudad tiene datos incompletos o inválidos")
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
