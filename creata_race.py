import argparse
import os
import platform

# Set headless OpenGL backend strictly inside the render script
if platform.system() == "Darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
else:
    os.environ.setdefault("MUJOCO_GL", "osmesa")  # set MUJOCO_GL=egl on GPU servers

import cv2
import imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import config
import track_builder as tb
from creata_env import make_env

RUNNERS = (
    ("mine", "m1_", -3.0, "MY MODEL", (242, 128, 38)),    # BGR Blue
    ("llm1", "m2_", -1.0, "SONNET",   (26, 140, 242)),    # BGR Orange
    ("llm2", "m3_",  1.0, "GEMINI",   (89, 204, 46)),     # BGR Green
    ("llm3", "m4_",  3.0, "CHATGPT",  (56, 56, 235)),     # BGR Red
)
STAGE_FINAL = "stage3_gauntlet"
WIDTH, HEIGHT = 1280, 720


def _build_eval_xml_from_spec(spec: dict, name: str = "_eval_gauntlet"):
    tree, _, world = tb.prepare_base_tree()
    for i, seg in enumerate(spec["segments"]):
        tb.add_box_segment(world, f"seg_{i}", seg["x0"], seg["x1"], seg["z0"], seg["z1"], 1.5)
    for h in spec["hurdles"]:
        tb.add_hurdle(world, h, 1.5)
    tb.add_paint_markers(world, spec, 1.5)
    out = config.xml_path(name)
    tree.write(out, encoding="unicode")
    return out


def _load_runner(model_name: str, eval_xml, spec: dict, device: str):
    m_path = config.require_file(config.model_path(model_name, STAGE_FINAL), f"{model_name} model")
    v_path = config.require_file(config.vecnorm_path(model_name, STAGE_FINAL), f"{model_name} vecnorm")

    raw = DummyVecEnv([lambda: make_env(stage=STAGE_FINAL, xml_path=eval_xml, spec=spec)])
    venv = VecNormalize.load(str(v_path), raw)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(str(m_path), device=device)
    return model, venv


def record_rollout(
    save_name: str,
    model_name: str,
    eval_xml,
    spec: dict,
    device: str,
    max_steps: int | None = None,
):
    model, venv = _load_runner(model_name, eval_xml, spec, device)
    obs = venv.reset()
    base_env = venv.venv.envs[0]

    qpos_list = [base_env.base.data.qpos.copy()]
    dist_list = [float(base_env.base.data.qpos[0])]
    speed_list = [0.0]
    fell_list = [False]
    fin_list = [False]
    time_list = [0.0]
    h_cleared = 0
    h_total = len(spec["hurdles"])

    limit = max_steps or config.MAX_EPISODE_STEPS
    for _ in range(limit):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = venv.step(action)
        info = infos[0]
        qpos_list.append(info["qpos"].copy())
        dist_list.append(float(info["distance"]))
        speed_list.append(float(info["speed"]))
        fell_list.append(bool(info["fell"]))
        fin_list.append(bool(info["finished"]))
        time_list.append(float(info["time"]))
        h_cleared = int(info.get("hurdles_cleared", h_cleared))
        h_total = int(info.get("hurdles_total", h_total))
        if dones[0]:
            break

    venv.close()
    replay = {
        "qpos": np.asarray(qpos_list, dtype=np.float64),
        "distance": np.asarray(dist_list, dtype=np.float32),
        "speed": np.asarray(speed_list, dtype=np.float32),
        "fell": np.asarray(fell_list, dtype=bool),
        "finished": np.asarray(fin_list, dtype=bool),
        "time": np.asarray(time_list, dtype=np.float32),
        "hurdles_cleared": np.asarray([h_cleared], dtype=np.int32),
        "hurdles_total": np.asarray([h_total], dtype=np.int32),
    }
    np.savez_compressed(config.replay_path(save_name), **replay)
    return replay


def run_benchmark(n_seeds: int, base_seed: int, device: str) -> None:
    print(f"\n=== Benchmarking {n_seeds} unseen gauntlet seeds ===")
    print(f"{'RUNNER':<10} {'AVG DIST':>9} {'H-CLEAR %':>10} {'FALL %':>8} {'AVG TIME':>9}")
    for run_name, _, _, label, _ in RUNNERS:
        dists, h_rates, falls, times = [], [], [], []
        for s in range(n_seeds):
            spec = tb.make_track_spec(STAGE_FINAL, seed=base_seed + s)
            eval_xml = _build_eval_xml_from_spec(spec, name="_bench_tmp")
            rep = record_rollout(run_name, run_name, eval_xml, spec, device)
            dists.append(float(rep["distance"][-1]))
            falls.append(bool(rep["fell"][-1]))
            ht = max(int(rep["hurdles_total"][0]), 1)
            h_rates.append(100.0 * int(rep["hurdles_cleared"][0]) / ht)
            if rep["finished"][-1]:
                times.append(float(rep["time"][-1]))
        avg_t = f"{np.mean(times):.2f}s" if times else "N/A"
        print(f"{label:<10} {np.mean(dists):>8.2f}m {np.mean(h_rates):>9.1f}% {100.0*np.mean(falls):>7.1f}% {avg_t:>9}")
    tmp_xml = config.xml_path("_bench_tmp")
    if tmp_xml.exists():
        tmp_xml.unlink()


def _project_3d_to_2d(point_3d: np.ndarray, gl_cam: mujoco.MjvGLCamera, fovy_deg: float, width: int, height: int):
    cam_pos = np.asarray(gl_cam.pos, dtype=np.float64)
    fwd = np.asarray(gl_cam.forward, dtype=np.float64)
    up = np.asarray(gl_cam.up, dtype=np.float64)
    fwd /= max(np.linalg.norm(fwd), 1e-8)
    right = np.cross(fwd, up)
    right /= max(np.linalg.norm(right), 1e-8)
    true_up = np.cross(right, fwd)

    rel = point_3d - cam_pos
    zc = float(np.dot(rel, fwd))
    if zc <= max(float(gl_cam.frustum_near), 1e-3):
        return None
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, true_up))

    half_h = float(np.tan(np.radians(fovy_deg) * 0.5))
    half_w = half_h * (width / height)

    px = int(round((0.5 + 0.5 * (xc / (zc * half_w))) * width))
    py = int(round((0.5 - 0.5 * (yc / (zc * half_h))) * height))
    if 0 <= px < width and 0 <= py < height:
        return px, py
    return None


def _clean_dist(dist: float) -> float:
    return 0.0 if abs(dist) < 0.05 else dist


def _draw_hud(frame_bgr: np.ndarray, stand_rows: list[dict], race_time: float, total_dist: float = 100.0):
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (WIDTH, 54), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.80, frame_bgr, 0.20, 0, frame_bgr)
    cv2.putText(
        frame_bgr, "CREATA 100M OLYMPICS  |  HUMANOID-V5 + 5 SENSORS",
        (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr, f"TIME {race_time:05.2f}s",
        (WIDTH - 205, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 215, 255), 2, cv2.LINE_AA,
    )

    panel_h = 34 + 34 * len(stand_rows)
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (18, 70), (355, 70 + panel_h), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.78, frame_bgr, 0.22, 0, frame_bgr)
    cv2.putText(
        frame_bgr, "LIVE LEADERBOARD", (32, 95),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 200, 215), 1, cv2.LINE_AA,
    )

    for rank, row in enumerate(stand_rows, start=1):
        y = 128 + (rank - 1) * 34
        cv2.circle(frame_bgr, (38, y - 6), 7, row["color"], -1, cv2.LINE_AA)
        status = "FIN" if row["finished"] else ("FELL" if row["fell"] else f"{row['speed']:.1f}m/s")
        dist = _clean_dist(min(row["distance"], total_dist))
        cv2.putText(
            frame_bgr, f"{rank}. {row['label']:<8} {dist:5.1f}m  {status}",
            (54, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA,
        )


def _draw_badge(frame_bgr: np.ndarray, px: int, py: int, label: str, dist: float, color):
    text = f"{label} | {_clean_dist(dist):.1f}m"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x1 = max(4, min(WIDTH - tw - 16, px - tw // 2 - 6))
    y2 = max(th + 10, py - 14)
    y1 = y2 - th - 10
    x2 = x1 + tw + 12

    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.80, frame_bgr, 0.20, 0, frame_bgr)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cv2.putText(
        frame_bgr, text, (x1 + 6, y2 - 6),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
    )


def render_race(
    replays: dict[str, dict],
    output_mp4,
    fps: int = 30,
    step_stride: int = 2,
    fixed_frames: int | None = None,
) -> None:
    arena_xml = config.require_file(config.xml_path("race_arena"), "race_arena XML")
    model = mujoco.MjModel.from_xml_path(str(arena_xml))
    data = mujoco.MjData(model)

    qpos_slices, head_geom_ids = {}, {}
    for run_name, prefix, _, _, _ in RUNNERS:
        root_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root")
        adr = int(model.jnt_qposadr[root_jnt])
        qpos_slices[run_name] = slice(adr, adr + 24)
        head_geom_ids[run_name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}head")

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.distance = 17.5
    cam.elevation = -20.0
    cam.azimuth = 18.0

    total_steps = max(len(r["qpos"]) for r in replays.values())
    if fixed_frames is not None:
        indices = [i * step_stride for i in range(fixed_frames)]
    else:
        indices = list(range(0, total_steps, step_stride))

    writer = imageio.get_writer(str(output_mp4), fps=fps)
    fovy_deg = float(model.vis.global_.fovy)
    for t in indices:
        rows = []
        leader_x = 0.0
        race_time = 0.0

        for run_name, _, lane_y, label, color in RUNNERS:
            rep = replays[run_name]
            idx = min(t, len(rep["qpos"]) - 1)
            qp = rep["qpos"][idx].copy()
            qp[1] += lane_y
            data.qpos[qpos_slices[run_name]] = qp

            dist = float(rep["distance"][idx])
            leader_x = max(leader_x, dist)
            race_time = max(race_time, float(rep["time"][idx]))
            rows.append({
                "run_name": run_name,
                "label": label,
                "color": color,
                "distance": dist,
                "speed": float(rep["speed"][idx]),
                "fell": bool(rep["fell"][idx]),
                "finished": bool(rep["finished"][idx]),
            })

        mujoco.mj_forward(model, data)
        cam.lookat[:] = [leader_x + 4.0, 0.0, 0.8]
        renderer.update_scene(data, camera=cam)
        bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

        gl_cam = renderer.scene.camera[0]
        for row in rows:
            head_pos = data.geom_xpos[head_geom_ids[row["run_name"]]].copy()
            head_pos[2] += 0.25
            proj = _project_3d_to_2d(head_pos, gl_cam, fovy_deg, WIDTH, HEIGHT)
            if proj is not None:
                _draw_badge(bgr, proj[0], proj[1], row["label"], row["distance"], row["color"])

        rows.sort(key=lambda r: r["distance"], reverse=True)
        _draw_hud(bgr, rows, race_time)
        writer.append_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    writer.close()
    renderer.close()
    print(f"Saved broadcast video: {output_mp4}")


def render_winner_showcase(winner_name: str, replay: dict, output_mp4, fps: int = 30, seconds: int = 10) -> None:
    arena_xml = config.require_file(config.xml_path("race_arena"), "race_arena XML")
    model = mujoco.MjModel.from_xml_path(str(arena_xml))
    data = mujoco.MjData(model)

    meta = next(r for r in RUNNERS if r[0] == winner_name)
    _, prefix, lane_y, label, _ = meta
    root_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root")
    adr = int(model.jnt_qposadr[root_jnt])
    q_slice = slice(adr, adr + 24)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.distance = 4.5
    cam.elevation = -12.0
    cam.azimuth = 115.0

    for other_name, other_prefix, other_y, _, _ in RUNNERS:
        if other_name == winner_name:
            continue
        oj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{other_prefix}root")
        oa = int(model.jnt_qposadr[oj])
        data.qpos[oa:oa + 3] = [-50.0, other_y, 1.4]

    max_frames = min(len(replay["qpos"]), fps * seconds * 2)
    writer = imageio.get_writer(str(output_mp4), fps=fps)
    for t in range(0, max_frames, 2):
        qp = replay["qpos"][t].copy()
        qp[1] += lane_y
        data.qpos[q_slice] = qp
        mujoco.mj_forward(model, data)

        cam.lookat[:] = [float(qp[0]), float(qp[1]), float(qp[2]) - 0.1]
        renderer.update_scene(data, camera=cam)
        bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(
            bgr, f"CHAMPION SHOWCASE: {label}  |  {_clean_dist(float(replay['distance'][t])):.1f}m",
            (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA,
        )
        writer.append_data(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    writer.close()
    renderer.close()
    print(f"Saved showcase video: {output_mp4}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record & render the 4-lane Creata 100m Race.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--record-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Export 5-second test MP4")
    parser.add_argument("--smoke-model", default="_smoke")
    parser.add_argument("--benchmark", type=int, default=0)
    parser.add_argument("--bench-seed", type=int, default=1000)
    args = parser.parse_args()

    config.ensure_dirs()
    device = config.get_device(args.device)
    config.require_file(config.xml_path("race_arena"), "race_arena XML")
    spec = tb.load_track_spec("race_arena")

    if args.benchmark > 0:
        run_benchmark(args.benchmark, args.bench_seed, device)
        return

    if args.smoke_test:
        eval_xml = _build_eval_xml_from_spec(spec)
        replays = {
            run_name: record_rollout(f"_smoke_{run_name}", args.smoke_model, eval_xml, spec, device, max_steps=300)
            for run_name, _, _, _, _ in RUNNERS
        }
        if eval_xml.exists():
            eval_xml.unlink()
        render_race(replays, config.VIDEOS_DIR / "smoke_test.mp4", fps=30, step_stride=2, fixed_frames=150)
        return

    replays = {}
    if not args.render_only:
        eval_xml = _build_eval_xml_from_spec(spec)
        for run_name, _, _, _, _ in RUNNERS:
            print(f"Recording deterministic rollout: {run_name}")
            replays[run_name] = record_rollout(run_name, run_name, eval_xml, spec, device)
        if eval_xml.exists():
            eval_xml.unlink()
        if args.record_only:
            return
    else:
        for run_name, _, _, _, _ in RUNNERS:
            rp = config.require_file(config.replay_path(run_name), f"{run_name} replay")
            d = np.load(rp)
            replays[run_name] = {k: d[k] for k in d.files}

    render_race(replays, config.VIDEOS_DIR / "creata_final_race.mp4")
    winner = max(
        replays.keys(),
        key=lambda k: (bool(replays[k]["finished"][-1]), float(replays[k]["distance"][-1]), -float(replays[k]["time"][-1])),
    )
    render_winner_showcase(winner, replays[winner], config.VIDEOS_DIR / "winner_showcase.mp4")


if __name__ == "__main__":
    main()