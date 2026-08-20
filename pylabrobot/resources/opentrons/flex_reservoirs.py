"""Opentrons reservoir definitions — thin, name-based single-cavity labware.

Same rule as :mod:`flex_plates`: the geometry here is **nominal** and the
authoritative definition lives on the robot, which resolves it from the
Opentrons load name. The local numbers serve two jobs only — the
multi-channel bounds-check that refuses a nozzle array wider than the
labware, and volume tracking.
"""

from pylabrobot.resources.trough import Trough, TroughBottomType


def axygen_1_reservoir_90ml(name: str = "axygen_1_reservoir_90ml") -> Trough:
  """Axygen 1 Well Reservoir 90 mL — Opentrons Labware Library name.

  Nominal geometry from the robot's own definition, revision 3: SBS footprint,
  19.15 mm tall, cavity floor 6.73 mm up, 106.8 x 70.5 mm flat opening.
  """
  cavity_area = 106.8 * 70.5

  reservoir = Trough(
    name=name,
    size_x=127.76,
    size_y=85.48,
    size_z=19.15,
    max_volume=90_000.0,
    material_z_thickness=6.73,
    model="axygen_1_reservoir_90ml",
    bottom_type=TroughBottomType.FLAT,
    compute_height_from_volume=lambda volume: volume / cavity_area,
    compute_volume_from_height=lambda height: height * cavity_area,
  )
  reservoir.ot_load_name = "axygen_1_reservoir_90ml"  # type: ignore[attr-defined]
  reservoir.ot_version = 3  # type: ignore[attr-defined]
  return reservoir
