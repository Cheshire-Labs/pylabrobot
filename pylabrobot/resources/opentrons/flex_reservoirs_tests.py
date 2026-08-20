"""The Axygen reservoir loads the ROBOT's definition, and takes a full column.

Both properties are the reason the entry exists. Before it, a protocol needing
an SBS reservoir had to borrow a trough from another vendor's catalogue, and
the nearest one (a Hamilton carrier trough) is 37 x 118 mm: it passes PLR's
nozzle-span check on its long axis while not fitting an Opentrons slot at all.
"""

import asyncio
import unittest

from pylabrobot.opentrons.flex import OpentronsFlex
from pylabrobot.opentrons.flex_head import FlexHead8
from pylabrobot.opentrons.transport import ChatterboxTransport
from pylabrobot.resources import set_tip_tracking, set_volume_tracking
from pylabrobot.resources.opentrons.flex_deck import FlexDeck
from pylabrobot.resources.opentrons.flex_reservoirs import axygen_1_reservoir_90ml
from pylabrobot.resources.opentrons.flex_tip_racks import flex_96_tiprack_50ul


def _flex_head8():
  transport = ChatterboxTransport(pipettes=[("p50_multi_flex", 8, 1.0, 50.0, "left")])
  flex = OpentronsFlex(deck=FlexDeck(), host="localhost", transport=transport)
  asyncio.run(flex.setup())
  head = flex.left
  assert isinstance(head, FlexHead8)
  return flex, transport, head


class TestAxygenReservoir(unittest.TestCase):
  def setUp(self):
    set_tip_tracking(True)
    set_volume_tracking(True)

  def tearDown(self):
    set_tip_tracking(False)
    set_volume_tracking(False)

  def test_an_eight_channel_aspirate_loads_the_robots_own_definition(self):
    flex, transport, head = _flex_head8()
    try:
      rack = flex_96_tiprack_50ul(name="rack")
      reservoir = axygen_1_reservoir_90ml(name="reservoir")
      flex.deck.assign_child_at_slot(rack, "C1")
      flex.deck.assign_child_at_slot(reservoir, "D2")
      reservoir.tracker.set_volume(90_000.0)

      asyncio.run(head.pick_up_tips(rack, column=0))
      asyncio.run(head.aspirate(reservoir, volume=100))

      (load_cmd,) = [
        c
        for c in transport.commands
        if c["commandType"] == "loadLabware" and c["params"]["displayName"] == "reservoir"
      ]
      self.assertEqual(load_cmd["params"]["loadName"], "axygen_1_reservoir_90ml")
      self.assertEqual(load_cmd["params"]["namespace"], "opentrons")
      self.assertEqual(load_cmd["params"]["version"], 3)

      (aspirate_cmd,) = [c for c in transport.commands if c["commandType"] == "aspirate"]
      self.assertEqual(aspirate_cmd["params"]["wellName"], "A1")
      self.assertAlmostEqual(reservoir.tracker.volume, 90_000.0 - 8 * 100)
    finally:
      asyncio.run(flex.stop())

  def test_volume_and_height_convert_through_the_cavity_opening(self):
    reservoir = axygen_1_reservoir_90ml(name="reservoir")
    # 90 mL over the 106.8 x 70.5 mm opening fills the 12.42 mm cavity nearly
    # to the rim, which is what makes it a 90 mL vessel.
    self.assertAlmostEqual(reservoir.compute_height_from_volume(90_000.0), 11.95, places=2)
    self.assertAlmostEqual(reservoir.compute_volume_from_height(12.42), 93_515.1, places=1)


if __name__ == "__main__":
  unittest.main()
