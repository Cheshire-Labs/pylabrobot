"""A Flex whose controlling process restarted takes back the run it left open, tips and labware included."""

import asyncio
import unittest
from typing import Any, Dict, List, Optional, Tuple

from pylabrobot.opentrons import OpentronsFlex
from pylabrobot.resources.opentrons.flex_deck import FlexDeck
from pylabrobot.resources.opentrons.flex_plates import corning_96_wellplate_360ul_flat

_RUN = "run-1"
_LEFT_PIPETTE = "pip-left"
_PLATE_URI = "pylabrobot/plate_1_abc/1"


class _RobotWithAnOpenRun:
  """Answers the reads a run adoption makes, and records every request."""

  def __init__(self, runs: List[Dict[str, Any]]) -> None:
    self.runs = runs
    self.requests: List[str] = []

  async def setup(self) -> None:
    return None

  async def get(self, path: str) -> Dict[str, Any]:
    self.requests.append(f"GET {path}")
    if "/commands/" in path:
      return {"data": {"id": path.rsplit("/", 1)[-1], "status": "succeeded", "result": {}}}
    if path == "/runs":
      return {"data": self.runs}
    if path == f"/runs/{_RUN}":
      return {"data": {
        "id": _RUN, "current": True, "status": "idle",
        "pipettes": [{"id": _LEFT_PIPETTE, "pipetteName": "p50_multi_flex", "mount": "left"}],
        "labware": [{"id": "lw-plate", "displayName": "plate_1", "definitionUri": _PLATE_URI,
                     "location": {"slotName": "C2"}}],
      }}
    if path == f"/runs/{_RUN}/loaded_labware_definitions":
      return {"data": [{"namespace": "pylabrobot", "version": 1, "parameters": {"loadName": "plate_1_abc"},
                        "wells": {"A1": {"z": 1.0, "depth": 10.0}}, "cornerOffsetFromSlot": {"z": 0.0}}]}
    if path == f"/runs/{_RUN}/currentState":
      return {"data": {"tipStates": {_LEFT_PIPETTE: {"hasTip": True}}}}
    if path == "/instruments":
      return {"data": [{"instrumentType": "pipette", "mount": "left", "instrumentName": "p50_multi_flex",
                        "instrumentModel": "p50_multi_v3.5",
                        "data": {"channels": 8, "min_volume": 1.0, "max_volume": 50.0}}]}
    return {"data": {}}

  async def post(self, path: str, json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    self.requests.append(f"POST {path} {((json or {}).get('data') or {}).get('commandType', '')}")
    return {"data": {"id": "cmd", "status": "succeeded", "result": {}}}

  async def delete(self, path: str) -> Dict[str, Any]:
    self.requests.append(f"DELETE {path}")
    return {"data": {}}

  async def close(self) -> None:
    return None


def _open_run(**overrides: Any) -> Dict[str, Any]:
  return {"id": _RUN, "current": True, "status": "idle", **overrides}


class TestAdoptCurrentRun(unittest.TestCase):
  def _flex(self, runs: List[Dict[str, Any]]) -> Tuple[OpentronsFlex, _RobotWithAnOpenRun]:
    robot = _RobotWithAnOpenRun(runs)
    return OpentronsFlex(deck=FlexDeck(), host="localhost", transport=robot), robot

  def test_an_open_run_is_taken_back_with_its_labware(self):
    flex, _ = self._flex([_open_run()])
    self.assertTrue(asyncio.run(flex.adopt_current_run()))
    self.assertEqual(flex.run_id, _RUN)
    self.assertEqual(flex._loaded_labware, {"plate_1": "lw-plate"})
    self.assertEqual(flex._defined_labware, {"plate_1": ("pylabrobot", "plate_1_abc", 1)})
    self.assertIn("plate_1", flex._loaded_geometry)

  def test_the_heads_reuse_the_runs_pipettes_rather_than_loading_new_ones(self):
    flex, robot = self._flex([_open_run()])
    asyncio.run(flex.adopt_current_run())
    asyncio.run(flex.initialize())
    self.assertEqual(flex.left.pipette_id, _LEFT_PIPETTE)
    self.assertFalse(any("loadPipette" in request for request in robot.requests))

  def test_a_stopped_run_is_not_taken_back(self):
    flex, _ = self._flex([_open_run(status="stopped")])
    self.assertFalse(asyncio.run(flex.adopt_current_run()))
    self.assertIsNone(flex.run_id)

  def test_a_protocol_run_is_not_taken_back(self):
    flex, _ = self._flex([_open_run(protocolId="someone-elses-protocol")])
    self.assertFalse(asyncio.run(flex.adopt_current_run()))

  def test_no_run_means_nothing_is_taken_back_and_nothing_is_sent(self):
    flex, robot = self._flex([])
    self.assertFalse(asyncio.run(flex.adopt_current_run()))
    self.assertEqual(robot.requests, ["GET /runs"])



class TestReleaseLabwareTheDeckDoesNotPlace(unittest.TestCase):
  def _adopted(self) -> Tuple[OpentronsFlex, _RobotWithAnOpenRun]:
    robot = _RobotWithAnOpenRun([_open_run()])
    flex = OpentronsFlex(deck=FlexDeck(), host="localhost", transport=robot)
    asyncio.run(flex.adopt_current_run())
    robot.requests.clear()
    return flex, robot

  def _moved_off_deck(self, robot: _RobotWithAnOpenRun) -> int:
    return sum("moveLabware" in request for request in robot.requests)

  def test_labware_the_deck_still_has_at_the_runs_slot_stays_loaded(self):
    flex, robot = self._adopted()
    flex.deck.assign_child_at_slot(corning_96_wellplate_360ul_flat(name="plate_1"), "C2")
    asyncio.run(flex.release_labware_the_deck_does_not_place())
    self.assertEqual(self._moved_off_deck(robot), 0)
    self.assertIn("plate_1", flex._loaded_labware)

  def test_labware_the_deck_no_longer_has_leaves_the_run(self):
    flex, robot = self._adopted()
    asyncio.run(flex.release_labware_the_deck_does_not_place())
    self.assertEqual(self._moved_off_deck(robot), 1)
    self.assertNotIn("plate_1", flex._loaded_labware)

  def test_labware_the_deck_places_at_another_slot_leaves_the_run_to_reload_there(self):
    flex, robot = self._adopted()
    flex.deck.assign_child_at_slot(corning_96_wellplate_360ul_flat(name="plate_1"), "D2")
    asyncio.run(flex.release_labware_the_deck_does_not_place())
    self.assertEqual(self._moved_off_deck(robot), 1)
    self.assertNotIn("plate_1", flex._loaded_labware)


class TestRunTipStates(unittest.TestCase):
  def test_the_runs_tip_state_is_read_per_pipette(self):
    flex, _ = TestAdoptCurrentRun._flex(TestAdoptCurrentRun(), [_open_run()])
    asyncio.run(flex.adopt_current_run())
    self.assertEqual(asyncio.run(flex.run_tip_states()), {_LEFT_PIPETTE: True})

  def test_no_run_reads_nothing(self):
    flex, robot = TestAdoptCurrentRun._flex(TestAdoptCurrentRun(), [])
    self.assertEqual(asyncio.run(flex.run_tip_states()), {})
    self.assertEqual(robot.requests, [])


if __name__ == "__main__":
  unittest.main()
