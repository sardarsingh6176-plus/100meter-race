import argparse
import copy
import time
import xml.etree.ElementTree as ET

import mujoco
from mujoco.studio import launch_web, viewer_protocol
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import config
import track_builder as tb
from creata_env import make_env

MODELS = (
    ("mine", "m1_", -3.0),
    ("llm1", "m2_", -1.0),
    ("llm2", "m3_",  1.0),
    ("llm3", "m4_",  3.0),
)


def _build_4lane_xml(stage: str):
    spec = tb.load_track_spec(stage)
    tree, root, world = tb.prepare_base_tree()
    orig_torso = copy.deepcopy(world.find("body[@name='torso']"))
    world.remove(world.find("body[@name='torso']"))
    t_el, a_el = root.find("tendon"), root.find("actuator")
    ot, oa = [copy.deepcopy(x) for x in list(t_el)], [copy.deepcopy(x) for x in list(a_el)]
    t_el.clear()
    a_el.clear()

    for prefix, lane_y, rgba in tb.LANE_CONFIG:
        body = copy.deepcopy(orig_torso)
        body.set("pos", f"0 {lane_y} 1.4")
        for el in body.iter():
            if "name" in el.attrib:
                el.set("name", f"{prefix}{el.attrib['name']}")
            if el.tag == "geom":
                el.set("rgba", rgba)
        for parent in body.iter():
            for cam in list(parent.findall("camera")):
                parent.remove(cam)
        world.append(body)
        for t in ot:
            tc = copy.deepcopy(t)
            tc.set("name", f"{prefix}{tc.attrib['name']}")
            for j in tc.findall("joint"):
                j.set("joint", f"{prefix}{j.attrib['joint']}")
            t_el.append(tc)
        for a in oa:
            ac = copy.deepcopy(a)
            ac.set("name", f"{prefix}{ac.attrib['name']}")
            ac.set("joint", f"{prefix}{ac.attrib['joint']}")
            a_el.append(ac)

    for i, seg in enumerate(spec["segments"]):
        tb.add_box_segment(world, f"seg_{i}", seg["x0"], seg["x1"], seg["z0"], seg["z1"], 4.5)
    for h in spec["hurdles"]:
        tb.add_hurdle(world, h, 4.5)
    tb.add_paint_markers(world, {**spec, "waypoints": []}, 4.5, lane_ys=(-4.0, -2.0, 0.0, 2.0, 4.0))
    for prefix, lane_y, _ in tb.LANE_CONFIG:
        for k, wp in enumerate(spec["waypoints"]):
            z = tb.ground_height(spec, wp["x"])
            ET.SubElement(world, "geom", {
                "name": f"{prefix}wp_{k}",
                "type": "cylinder",
                "pos": f"{wp['x']} {lane_y + wp['y']} {z + 0.01}",
                "size": "0.18 0.01",
                "contype": "0",
                "conaffinity": "0",
                "rgba": "0.1 0.95 0.95 1",
            })

    out = config.xml_path("_live_arena")
    tree.write(out, encoding="unicode")
    return out


def _load(run_name: str, stage: str, ckpt_stage: str):
    raw = DummyVecEnv([lambda: make_env(stage=stage)])
    venv = VecNormalize.load(
        str(config.require_file(config.vecnorm_path(run_name, ckpt_stage), f"{run_name} vecnorm")),
        raw,
    )
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(
        str(config.require_file(config.model_path(run_name, ckpt_stage), f"{run_name} model")),
        device="cpu",
    )
    return model, venv, venv.reset()


def main():
    parser = argparse.ArgumentParser(description="Watch trained robots LIVE in your browser.")
    parser.add_argument("--stage", default="stage2a_slopes_turns")
    parser.add_argument("--ckpt", default=None, help="Checkpoint stage tag (defaults to --stage)")
    parser.add_argument("--model", default="mine", help="mine | llm1 | llm2 | llm3 | all")
    args = parser.parse_args()
    ckpt_stage = args.ckpt or args.stage

    cfg = viewer_protocol.ViewerConfig(
        title=f"Creata Live ({args.model} @ {args.stage})",
        gfx="web",
        http_port=8080,
        private=True,
        open_browser=False,
    )

    if args.model == "all":
        arena_xml = _build_4lane_xml(args.stage)
        arena_m = mujoco.MjModel.from_xml_path(str(arena_xml))
        arena_d = mujoco.MjData(arena_m)
        loaded, slices = {}, {}
        for name, prefix, lane_y in MODELS:
            loaded[name] = _load(name, args.stage, ckpt_stage)
            j = mujoco.mj_name2id(arena_m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root")
            adr = int(arena_m.jnt_qposadr[j])
            slices[name] = (slice(adr, adr + 24), lane_y)

        with launch_web.launch(cfg) as handle:
            handle.set_model(arena_m, data=arena_d)
            print("Open the http://localhost:... link above! Drag/scroll with touchpad. Ctrl+C to quit.")
            try:
                while handle.is_running():
                    for name, (sl, lane_y) in slices.items():
                        model, venv, obs = loaded[name]
                        act, _ = model.predict(obs, deterministic=True)
                        obs, _, _, infos = venv.step(act)
                        loaded[name] = (model, venv, obs)
                        qp = infos[0]["qpos"].copy()
                        qp[1] += lane_y
                        arena_d.qpos[sl] = qp
                    mujoco.mj_forward(arena_m, arena_d)
                    handle.sync()
                    time.sleep(0.015)
            except KeyboardInterrupt:
                pass
            finally:
                for _, venv, _ in loaded.values():
                    venv.close()
                if arena_xml.exists():
                    arena_xml.unlink()
    else:
        model, venv, obs = _load(args.model, args.stage, ckpt_stage)
        base = venv.venv.envs[0].base
        with launch_web.launch(cfg) as handle:
            handle.set_model(base.model, data=base.data)
            print("Open the http://localhost:... link above! Drag/scroll with touchpad. Ctrl+C to quit.")
            try:
                while handle.is_running():
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, _, _ = venv.step(act)
                    handle.sync()
                    time.sleep(0.015)
            except KeyboardInterrupt:
                pass
            finally:
                venv.close()


if __name__ == "__main__":
    main()