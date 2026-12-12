import unittest

from pylabrobot.resources.corning.falcon.plates import (
  Cor_Falcon_96_wellplate_250ul_Rb,
  cor_falcon_96_wellplate_250uL_Rb,
)


class FalconPlateTests(unittest.TestCase):
  def test_the_250ul_round_bottom_plate_holds_250_ul_a_well(self):
    for factory in (cor_falcon_96_wellplate_250uL_Rb, Cor_Falcon_96_wellplate_250ul_Rb):
      plate = factory("plate")
      self.assertEqual({well.max_volume for well in plate.get_all_items()}, {250})
