"""Generate shoe variants of the local course using training robot foot geoms."""

import argparse
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_robot", type=Path)
    args = parser.parse_args()
    training = ET.parse(args.training_robot).getroot()
    for scene in ("parkour_terrain", "ground_parkour_scene"):
        source = ROOT / f"assets/robots/g1/g1_29dof_torsobase_popsicle_{scene}.xml"
        tree = ET.parse(source)
        for side in ("left", "right"):
            body_name = f"{side}_ankle_roll_link"
            body = tree.find(f".//body[@name='{body_name}']")
            reference = training.find(f".//body[@name='{body_name}']")
            assert body is not None and reference is not None
            for geom in list(body.findall("geom")):
                if geom.get("type") == "capsule":
                    body.remove(geom)
            for geom in reference.findall("geom"):
                if geom.get("name", "").startswith(f"{side}_foot"):
                    body.append(copy.deepcopy(geom))
        ET.indent(tree, space="  ")
        output = source.with_stem(source.stem + "_shoe")
        tree.write(output, encoding="unicode")
        print(output)


if __name__ == "__main__":
    main()
