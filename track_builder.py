import random
import copy
import math
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from gymnasium.envs.mujoco import humanoid_v5
 
import config
BASE_XML = Path(humanoid_v5.__file__).resolve().parent / "assets" / "humanoid.xml"

    
def build_stage1_flat():
    tree = ET.parse(BASE_XML)
    root = tree.getroot()
    world = root.find("worldbody")
    visual = root.find("visual")

    old_map = visual.find('map')
    if old_map is not None:
        visual.remove(old_map)


    ET.SubElement(visual ,"global" , {"offwidth": "1920" ,"offheight": "1080" })
    world.remove(world.find("geom[@name='floor']"))
    default_geom = root.find("default/geom")

    for geom in root.findall(".//geom"):
        if default_geom is not None:
            default_geom.attrib.pop("material", None)
        geom.set("rgba","0.15 0.50 0.95 1")


    ET.SubElement(world ,"geom" , {
        "type": "box" ,
        "name": "track_0" ,
        "pos": "52.5 0.0 -0.1" ,
        "size": "57.5 1.5 0.1",
       
        "condim": "3" ,
        "friction": "1 0.1 0.1" ,
        "rgba": "0.72 0.27 0.21 1" ,
       
    })       
    ET.SubElement(world ,"geom" , { 
        
        "type": "box" ,
        "contype": "0" ,
        "conaffinity": "0" ,
        "name": "finish_line" ,
        "pos": "100.0 0.0 0.003", 
        "size": "0.15 1.5 0.002" ,
        "rgba": "1 0.84 0 1" ,
    })

    tree.write(config.xml_path("stage1_flat"), encoding="unicode")


def save_track_spec(name ,spec):
    return (config.ASSETS_DIR / f"{name}_spec.json").write_text(json.dumps(spec, indent=2))
def load_track_spec(name):
    return json.loads((config.ASSETS_DIR / f"{name}_spec.json").read_text())

def ground_height(spec, x):
    for seg in spec["segments"]:
        if seg["x0"] <= x <= seg["x1"]:
            t = (x - seg["x0"]) / (seg["x1"] - seg["x0"])
            return seg["z0"] + t * (seg["z1"] - seg["z0"])
        if x < spec["segments"][0]["x0"]:
            return spec["segments"][0]["z0"]
    return spec["segments"][-1]["z1"]


def ground_slope(spec, x):
    for seg in spec["segments"]:
        if seg["x0"] <= x <= seg["x1"]:
            return math.atan2(seg["z1"] - seg["z0"] , seg["x1"] - seg["x0"])
    return 0.0

def next_hurdle(spec, x, max_dist=10.0):
    best_h = None
    best_dist = max_dist
    for h in spec["hurdles"]:
        dist = h["x"] - x
        if -0.1 <= dist <= max_dist and dist <= best_dist:
            best_h = h
            best_dist = dist
    if best_h is not None:
        return (max(best_dist, 0.0), best_h["height"], best_h)
    return (max_dist, 0.0, None)

def next_waypoint(spec, x, lookahead=4.0):
    if spec["waypoints"] == []:
        return x + lookahead, 0.0
    else:
        for wp in spec["waypoints"]:
            if wp["x"] > x:
                return wp["x"], wp["y"]
        return x + lookahead, 0.0

def prepare_base_tree(robot_rgba = "0.15 0.50 0.95 1"):
    tree = ET.parse(BASE_XML)
    root = tree.getroot()
    world = root.find("worldbody")
    visual = root.find("visual")


    old_map = visual.find('map')
    if old_map is not None:
        visual.remove(old_map)
    ET.SubElement(visual, "global", {"offwidth": "1920", "offheight": "1080"})
    default_geom = root.find("default/geom")
    
    if default_geom is not None:
        default_geom.set("rgba", robot_rgba)
        default_geom.attrib.pop("material", None)
    floor = world.find("geom[@name='floor']")
    if floor is not None:
        world.remove(floor)

    for geom in world.findall(".//geom"):
        geom.set("rgba",robot_rgba)
    return tree, root, world


def add_box_segment(world, name, x0, x1, z0, z1, half_width, hz=0.1, rgba="0.72 0.27 0.21 1"):
    dx = x1 - x0
    dz = z1 - z0 
    alpha = math.atan2(dz, dx)
    hx = math.hypot(dx, dz) / 2.0
    cx = (x0 + x1) / 2.0 + hz * math.sin(alpha)
    cz = (z0 + z1) / 2.0 - hz * math.cos(alpha)
    ET.SubElement(world, "geom", {
        "type": "box",
        "name": name,
        "pos": f"{cx} 0.0 {cz}",
        "size": f"{hx} {half_width} {hz}",
        "condim": "3" ,
        "friction": "1 0.1 0.1" ,
        "rgba": rgba,
        "euler": f"0 {-math.degrees(alpha):.4f} 0"
    })

def add_hurdle(world, hurdle, half_width, rgba="0.95 0.85 0.15 1"):
    ET.SubElement(world, "geom", {
    "name" : f"hurdle_{hurdle['id']}",
    "type" : "box",
    "pos" : f"{hurdle['x']} 0.0 {hurdle['z_base'] + hurdle['height'] / 2}",
    "size" : f"{hurdle['depth'] / 2} {half_width} {hurdle['height'] / 2}",
    "condim" : "3",
    "friction" : "1 0.1 0.1",
    "rgba" : rgba
    })

def add_paint_markers(world, spec, half_width, lane_ys=(-1.0, 1.0)):
    for i, seg in enumerate(spec["segments"]):
        dx = seg["x1"] - seg["x0"]
        dz = seg["z1"] - seg["z0"]
        alpha = math.atan2(dz, dx)
        hx = math.hypot(dx, dz) / 2.0
        mid_x = (seg["x0"] + seg["x1"]) / 2.0
        mid_z = (seg["z0"] + seg["z1"]) / 2.0
        cx = mid_x - 0.004 * math.sin(alpha)
        cz = mid_z + 0.004 * math.cos(alpha)
        euler = f"0 {-math.degrees(alpha):.4f} 0"

        for j, y in enumerate(lane_ys):
            ET.SubElement(world, "geom", {
                "name": f"lane_{i}_{j}",
                "type": "box",
                "pos": f"{cx} {y} {cz}",
                "size": f"{hx} 0.04 0.002",
                "euler": euler,
                "contype": "0",
                "conaffinity": "0",
                "rgba": "1 1 1 1",

            })
    for x in (40, 50, 60, 70, 80, 90, 100):
        z = ground_height(spec, x)
        alpha = ground_slope(spec, x)
        is_finish = (x == 100)
        hx = 0.15 if is_finish else 0.06
        rgba = "1 0.84 0 1" if is_finish else "1 1 1 1"
        cx = x - 0.003 * math.sin(alpha)
        cz = z + 0.003 * math.cos(alpha)

        ET.SubElement(world, "geom", {
            "name": f"paint_{x}",
            "type": "box",
            "pos": f"{cx} 0 {cz}",
            "size": f"{hx} {half_width} 0.002",
            "euler": f"0 {-math.degrees(alpha):.4f} 0",
            "contype": "0",
            "conaffinity": "0",
            "rgba": rgba
        })
    for k, wp in enumerate(spec["waypoints"]):
        z = ground_height(spec, wp["x"])
        ET.SubElement(world, "geom", {
            "name": f"wp_{k}",
            "type": "cylinder",
            "pos": f"{wp['x']} {wp['y']} {z + 0.01}",
            "size": "0.18 0.01",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "1 1 1 1"
        })


def make_track_spec(stage, seed=0):
    rng = random.Random(seed)

    if stage == "stage1_flat":
        return {
            "stage": stage,
            "seed": seed,
            "lane_half_width": 1.0,
            "segments": [{"x0": -5.0, "x1": 110.0, "z0": 0.0, "z1": 0.0}],
            "hurdles": [],
            "waypoints": [],
        }

    elif stage == "stage2a_slopes_turns":
        segments = [{"x0": -5.0, "x1": 10.0, "z0": 0.0, "z1": 0.0}]
        x0, z0 = 10.0, 0.0
        while x0 < 100.0:
            dx = min(rng.uniform(8.0, 12.0), 100.0 - x0)
            max_dz = dx * math.tan(math.radians(8.0))
            dz = rng.uniform(-max_dz, max_dz)
            z1 = max(-1.5, min(1.5, z0 + dz))
            segments.append({"x0": x0, "x1": x0 + dx, "z0": z0, "z1": z1})
            x0 += dx
            z0 = z1
        segments.append({"x0": x0, "x1": 110.0, "z0": z0, "z1": z0})

        waypoints = [
            {"x": 15.0 + i * 15.0, "y": -0.5 if i % 2 == 0 else 0.5}
            for i in range(6)
        ]
        return {
            "stage": stage,
            "seed": seed,
            "lane_half_width": 1.0,
            "segments": segments,
            "hurdles": [],
            "waypoints": waypoints,
        }

    elif stage == "stage2b_hurdles":
        segments = [{"x0": -5.0, "x1": 110.0, "z0": 0.0, "z1": 0.0}]
        hurdles = []
        for i in range(10):
            hx = 14.0 + i * 8.0
            height = 0.08 if i < 4 else (0.14 if i < 7 else 0.22)
            hurdles.append({
                "id": i,
                "x": hx,
                "z_base": 0.0,
                "height": height,
                "depth": 0.08,
            })
        return {
            "stage": stage,
            "seed": seed,
            "lane_half_width": 1.0,
            "segments": segments,
            "hurdles": hurdles,
            "waypoints": [],
        }

    elif stage == "stage3_gauntlet":
        segments = [{"x0": -5.0, "x1": 10.0, "z0": 0.0, "z1": 0.0}]
        x0, z0 = 10.0, 0.0
        while x0 < 100.0:
            dx = min(rng.uniform(6.0, 10.0), 100.0 - x0)
            max_dz = dx * math.tan(math.radians(8.0))
            dz = rng.uniform(-max_dz, max_dz)
            z1 = max(-1.5, min(1.5, z0 + dz))
            segments.append({"x0": x0, "x1": x0 + dx, "z0": z0, "z1": z1})
            x0 += dx
            z0 = z1
        segments.append({"x0": x0, "x1": 110.0, "z0": z0, "z1": z0})

        hurdles = []
        hx = 14.0
        while hx < 94.0:
            hurdles.append({
                "id": len(hurdles),
                "x": hx,
                "z_base": ground_height({"segments": segments}, hx),
                "height": rng.uniform(0.08, 0.22),
                "depth": 0.08,
            })
            hx += rng.uniform(7.0, 11.0)

        waypoints = []
        wx = 18.0
        while wx < 92.0:
            waypoints.append({
                "x": wx,
                "y": rng.uniform(-0.55, 0.55),
            })
            wx += rng.uniform(12.0, 16.0)

        return {
            "stage": stage,
            "seed": seed,
            "lane_half_width": 1.0,
            "segments": segments,
            "hurdles": hurdles,
            "waypoints": waypoints,
        }
    elif stage in ("stage2b_h08", "stage2b_h14", "stage2b_h22"):
        height_map = {"stage2b_h08": 0.08, "stage2b_h14": 0.14, "stage2b_h22": 0.22}
        h_val = height_map[stage]
        hurdles = [
            {"id": i, "x": 14.0 + i * 8.0, "z_base": 0.0, "height": h_val, "depth": 0.08}
            for i in range(10)
        ]
        return {
            "stage": stage,
            "seed": seed,
            "lane_half_width": 1.0,
            "segments": [{"x0": -5.0, "x1": 110.0, "z0": 0.0, "z1": 0.0}],
            "hurdles": hurdles,
            "waypoints": [],
        }
    else:
        raise ValueError(f"Unknown stage: {stage}")

LANE_CONFIG = (
    ("m1_", -3.0, "0.15 0.50 0.95 1"),  # Blue   (MY MODEL)
    ("m2_", -1.0, "0.95 0.55 0.10 1"),  # Orange (LLM 1)
    ("m3_",  1.0, "0.18 0.80 0.35 1"),  # Green  (LLM 2)
    ("m4_",  3.0, "0.92 0.22 0.22 1"),  # Red    (LLM 3)
)


def build_training_xml(stage, seed=0, output_name=None):
    name = output_name or stage
    spec = make_track_spec(stage, seed=seed)
    tree, root, world = prepare_base_tree()

    for i, seg in enumerate(spec["segments"]):
        add_box_segment(world, f"seg_{i}", seg["x0"], seg["x1"], seg["z0"], seg["z1"], 1.5)
    for h in spec["hurdles"]:
        add_hurdle(world, h, 1.5)
    add_paint_markers(world, spec, 1.5)

    out_xml = config.xml_path(name)
    tree.write(out_xml, encoding="unicode")
    save_track_spec(name, spec)
    return out_xml, spec


def build_race_arena(seed=999):
    spec = make_track_spec("stage3_gauntlet", seed=seed)
    tree, root, world = prepare_base_tree()

    orig_torso = copy.deepcopy(world.find("body[@name='torso']"))
    world.remove(world.find("body[@name='torso']"))

    tendon_el = root.find("tendon")
    orig_tendons = [copy.deepcopy(el) for el in list(tendon_el)]
    tendon_el.clear()

    actuator_el = root.find("actuator")
    orig_actuators = [copy.deepcopy(el) for el in list(actuator_el)]
    actuator_el.clear()

    for prefix, lane_y, rgba in LANE_CONFIG:
        body = copy.deepcopy(orig_torso)
        body.set("pos", f"0 {lane_y} 1.4")

        for el in body.iter():
            if "name" in el.attrib:
                el.set("name", f"{prefix}{el.attrib['name']}")
            if el.tag == "geom":
                el.set("rgba", rgba)
        # Drop nested cameras inside cloned limbs
        for parent in body.iter():
            for cam in list(parent.findall("camera")):
                parent.remove(cam)
        world.append(body)

        for t in orig_tendons:
            tc = copy.deepcopy(t)
            if "name" in tc.attrib:
                tc.set("name", f"{prefix}{tc.attrib['name']}")
            for j in tc.findall("joint"):
                j.set("joint", f"{prefix}{j.attrib['joint']}")
            tendon_el.append(tc)

        for a in orig_actuators:
            ac = copy.deepcopy(a)
            if "name" in ac.attrib:
                ac.set("name", f"{prefix}{ac.attrib['name']}")
            if "joint" in ac.attrib:
                ac.set("joint", f"{prefix}{ac.attrib['joint']}")
            actuator_el.append(ac)

    half_width = 4.5
    for i, seg in enumerate(spec["segments"]):
        add_box_segment(world, f"seg_{i}", seg["x0"], seg["x1"], seg["z0"], seg["z1"], half_width)
    for h in spec["hurdles"]:
        add_hurdle(world, h, half_width)

    # Paint lane lines and distance strips across all 4 lanes, then copy slalom dots into each lane
    base_spec = {**spec, "waypoints": []}
    add_paint_markers(world, base_spec, half_width, lane_ys=(-4.0, -2.0, 0.0, 2.0, 4.0))
    for prefix, lane_y, _ in LANE_CONFIG:
        for k, wp in enumerate(spec["waypoints"]):
            z = ground_height(spec, wp["x"])
            ET.SubElement(world, "geom", {
                "name": f"{prefix}wp_{k}",
                "type": "cylinder",
                "pos": f"{wp['x']} {lane_y + wp['y']} {z + 0.01}",
                "size": "0.18 0.01",
                "contype": "0",
                "conaffinity": "0",
                "rgba": "0.1 0.95 0.95 1",
            })

    out_xml = config.xml_path("race_arena")
    tree.write(out_xml, encoding="unicode")
    save_track_spec("race_arena", spec)
    return out_xml, spec


STAGE2B_SUBTRACKS = ("stage2b_h08", "stage2b_h14", "stage2b_h22")
STAGE3_POOL_SIZE = 8

if __name__ == "__main__":
    config.ensure_dirs()
    for stage in ("stage1_flat", "stage2a_slopes_turns", "stage2b_hurdles", *STAGE2B_SUBTRACKS, "stage3_gauntlet"):
        xml_file, spec = build_training_xml(stage, seed=42)
        print(f"Built {xml_file.name}: segs={len(spec['segments'])}, hurdles={len(spec['hurdles'])}, wps={len(spec['waypoints'])}")
    for i in range(STAGE3_POOL_SIZE):
        xml_file, spec = build_training_xml("stage3_gauntlet", seed=100 + i, output_name=f"stage3_pool_{i}")
        print(f"Built {xml_file.name}: seed={100 + i}")
    arena_xml, arena_spec = build_race_arena(seed=999)
    print(f"Built {arena_xml.name}: segs={len(arena_spec['segments'])}, hurdles={len(arena_spec['hurdles'])}, wps={len(arena_spec['waypoints'])}")