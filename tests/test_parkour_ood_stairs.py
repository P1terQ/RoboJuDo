import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


class ParkourOodStairsTest(unittest.TestCase):
    def test_ood_stairs_are_14cm_high_and_28cm_deep(self):
        xml_path = Path(__file__).parents[1] / "assets/robots/g1/g1_29dof_torsobase_popsicle_parkour_terrain.xml"
        root = ET.parse(xml_path).getroot()
        geoms = {geom.attrib["name"]: geom.attrib for geom in root.findall(".//geom") if "name" in geom.attrib}

        for direction, expected_indices in (("up", range(10)), ("down", range(10))):
            for index in expected_indices:
                geom = geoms[f"parkour_ood_{direction}_stair_{index}"]
                size_x, _, size_z = (float(value) for value in geom["size"].split())
                self.assertAlmostEqual(size_x, 0.14)
                if direction == "up":
                    self.assertAlmostEqual(size_z, 0.07 * (index + 1))
                elif index < 9:
                    self.assertAlmostEqual(size_z, 0.07 * (9 - index))
                else:
                    self.assertAlmostEqual(size_z, 0.025)

        top = geoms["parkour_ood_stair_top"]
        self.assertAlmostEqual(float(top["size"].split()[0]), 0.28)
        self.assertAlmostEqual(float(top["size"].split()[2]), 0.70)
