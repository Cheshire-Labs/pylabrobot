import unittest

from pylabrobot.resources.opentrons.flex_tip_racks import (
  flex_96_filtertiprack_50ul,
  flex_96_tiprack_200ul,
)


class FlexTipRackGeometryTests(unittest.TestCase):
  def test_tip_centres_sit_on_the_standard_96_grid(self):
    for make_rack in (flex_96_tiprack_200ul, flex_96_filtertiprack_50ul):
      rack = make_rack("rack")
      a1 = rack.get_item("A1").get_absolute_location(x="c", y="c")
      h12 = rack.get_item("H12").get_absolute_location(x="c", y="c")
      self.assertAlmostEqual(a1.x, 14.38)
      self.assertAlmostEqual(a1.y, 74.24)
      self.assertAlmostEqual(h12.x, 113.38)
      self.assertAlmostEqual(h12.y, 11.24)
