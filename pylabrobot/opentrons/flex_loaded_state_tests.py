"""A caller that keeps the tip and position record itself can hand it to the Flex before each operation."""

import asyncio
import unittest
from typing import Tuple

from pylabrobot.opentrons import OpentronsFlex
from pylabrobot.opentrons.flex_head import FlexHead8
from pylabrobot.opentrons.transport import ChatterboxTransport
from pylabrobot.resources import set_tip_tracking
from pylabrobot.resources.opentrons.flex_deck import FlexDeck
from pylabrobot.resources.opentrons.flex_tip_racks import flex_96_tiprack_50ul


def _flex_head8() -> Tuple[OpentronsFlex, ChatterboxTransport, FlexHead8]:
  transport = ChatterboxTransport(pipettes=[("p50_multi_flex", 8, 1.0, 50.0, "left")])
  flex = OpentronsFlex(deck=FlexDeck(), host="localhost", transport=transport)
  asyncio.run(flex.setup())
  head = flex.left
  assert isinstance(head, FlexHead8)
  return flex, transport, head


class TestLoadMountedTips(unittest.TestCase):
  def test_loaded_tips_are_what_the_head_reports(self):
    flex, _, head = _flex_head8()
    try:
      rack = flex_96_tiprack_50ul(name="rack")
      tip = rack.get_item("A1").make_tip()
      head.load_mounted_tips([tip] + [None] * 7)
      self.assertIs(head.get_mounted_tips()[0], tip)
      self.assertEqual(head.get_mounted_tips()[1:], [None] * 7)
    finally:
      asyncio.run(flex.disconnect())

  def test_loading_a_bare_head_drops_every_tip(self):
    flex, _, head = _flex_head8()
    try:
      tip = flex_96_tiprack_50ul(name="rack").get_item("A1").make_tip()
      head.load_mounted_tips([tip] * 8)
      head.load_mounted_tips([None] * 8)
      self.assertEqual(head.get_mounted_tips(), [None] * 8)
    finally:
      asyncio.run(flex.disconnect())

  def test_a_record_for_the_wrong_number_of_channels_is_refused(self):
    flex, _, head = _flex_head8()
    try:
      with self.assertRaises(ValueError):
        head.load_mounted_tips([None] * 3)
    finally:
      asyncio.run(flex.disconnect())

  def test_a_pick_after_loading_a_bare_head_is_not_refused_as_a_double_pick(self):
    set_tip_tracking(True)
    flex, _, head = _flex_head8()
    try:
      rack = flex_96_tiprack_50ul(name="rack")
      flex.deck.assign_child_at_slot(rack, "C2")
      asyncio.run(head.pick_up_tips(rack, column=1))
      head.load_mounted_tips([None] * 8)
      asyncio.run(head.pick_up_tips(rack, column=2))
      self.assertTrue(all(tip is not None for tip in head.get_mounted_tips()))
    finally:
      set_tip_tracking(False)
      asyncio.run(flex.disconnect())


class TestSetPipettingPosition(unittest.TestCase):
  def test_unknown_labware_reads_as_no_position(self):
    flex, _, _ = _flex_head8()
    try:
      flex.set_pipetting_position(flex_96_tiprack_50ul(name="never_loaded"))
      self.assertIsNone(flex._current_labware_id)
      flex.set_pipetting_position(None)
      self.assertIsNone(flex._current_labware_id)
    finally:
      asyncio.run(flex.disconnect())

  def test_loaded_labware_reads_as_its_run_id(self):
    flex, _, _ = _flex_head8()
    try:
      rack = flex_96_tiprack_50ul(name="rack")
      flex.deck.assign_child_at_slot(rack, "C2")
      labware_id = asyncio.run(flex._ensure_labware_loaded(rack))
      flex.set_pipetting_position(rack)
      self.assertEqual(flex._current_labware_id, labware_id)
    finally:
      asyncio.run(flex.disconnect())


if __name__ == "__main__":
  unittest.main()
