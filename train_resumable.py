from contextlib import nullcontext
from mujoco.studio import launch_web, viewer_protocol
import argparse
import json
import os
import platform
import signal
import time
from functools import partial
from pathlib import Path

# Headless GL strictly for snapshot video rendering
if platform.system() == "Darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
else:
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import cv2
import imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

import config
from creata_env import make_env
import train_llms
import train_mine

STAGE_NAMES = list(config.STAGES.keys())
STAGE2B_SUBTRACKS = ("stage2b_h08", "stage2b_h14", "stage2b_h22")
STAGE3_POOL_SIZE = 8
RESUME_DIR = config.MODELS_DIR / "resume"
CLIPS_DIR = config.VIDEOS_DIR / "clips"


def _atomic_replace(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dst)


def _save_atomic_checkpoint(model: PPO, env: VecNormalize, base_dir: Path, name: str, state: dict) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    model_final = base_dir / f"{name}_latest.zip"
    vec_final = base_dir / f"{name}_latest_vecnorm.pkl"
    state_final = base_dir / f"{name}_state.json"

    model_tmp = base_dir / f"{name}_latest_tmp.zip"
    vec_tmp = base_dir / f"{name}_latest_tmp_vecnorm.pkl"
    state_tmp = base_dir / f"{name}_state_tmp.json"

    model.save(str(model_tmp))
    env.save(str(vec_tmp))
    state_tmp.write_text(json.dumps(state, indent=2))

    _atomic_replace(model_tmp, model_final)
    _atomic_replace(vec_tmp, vec_final)
    _atomic_replace(state_tmp, state_final)


def _get_spec(model_name: str, fix_mine_kl: bool = True):
    if model_name == "mine":
        ppo_params = dict(train_mine.MY_PPO_PARAMS)
        if fix_mine_kl and "target_kl" not in ppo_params:
            ppo_params["target_kl"] = 0.03
        return train_mine.MY_REWARD, dict(train_mine.MY_POLICY_KWARGS), ppo_params
    sub = train_llms.LLM_SUBMISSIONS[model_name]
    ppo_params = dict(sub["ppo_params"])
    if fix_mine_kl and "target_kl" not in ppo_params:
        ppo_params["target_kl"] = 0.03
    return sub["reward_fn"], dict(sub["policy_kwargs"]), ppo_params


def _build_plan(steps_scale: float):
    plan = []
    for stage in STAGE_NAMES:
        cfg = config.STAGES[stage]
        if stage == "stage2b_hurdles":
            sub_steps = int(cfg["timesteps"] * steps_scale // len(STAGE2B_SUBTRACKS))
            for sub_i, sub_name in enumerate(STAGE2B_SUBTRACKS):
                plan.append((stage, [sub_name], max(sub_steps, 1), float(cfg["lr"]), sub_i == len(STAGE2B_SUBTRACKS) - 1))
        else:
            pool = [f"stage3_pool_{i}" for i in range(STAGE3_POOL_SIZE)]
            tracks = pool if (stage == "stage3_gauntlet" and all(config.xml_path(p).is_file() for p in pool)) else [stage]
            plan.append((stage, tracks, max(int(cfg["timesteps"] * steps_scale), 1), float(cfg["lr"]), True))
    return plan


def _env_thunk(stage: str, seed: int, reward_fn):
    return make_env(stage=stage, seed=seed, reward_fn=reward_fn)


def _build_vec_env(tracks: list[str], n_envs: int, seed: int, reward_fn):
    thunks = [partial(_env_thunk, tracks[i % len(tracks)], seed + i, reward_fn) for i in range(n_envs)]
    base = DummyVecEnv(thunks) if n_envs == 1 else SubprocVecEnv(thunks)
    return VecMonitor(base)


def _reset_sensor_stats(vec_env: VecNormalize) -> None:
    vec_env.obs_rms.mean[-5:] = 0.0
    vec_env.obs_rms.var[-5:] = 1.0


def _set_stage_lr(model: PPO, lr: float) -> None:
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr
    for group in model.policy.optimizer.param_groups:
        group["lr"] = lr


def render_snapshot_clip(
    model_name: str,
    model_zip: Path,
    vecnorm_pkl: Path,
    track_name: str,
    global_step: int,
    stage_label: str,
    max_steps: int = 240,
    fps: int = 30,
) -> float:
    """Render a 1280x720 clip of the CURRENT trained policy (never untrained)."""
    raw = DummyVecEnv([lambda: make_env(stage=track_name)])
    venv = VecNormalize.load(str(vecnorm_pkl), raw)
    venv.training = False
    venv.norm_reward = False
    eval_model = PPO.load(str(model_zip), device="cpu")

    obs = venv.reset()
    base = venv.venv.envs[0].base
    renderer = mujoco.Renderer(base.model, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.distance = 6.0
    cam.elevation = -16.0
    cam.azimuth = 125.0

    clip_dir = CLIPS_DIR / model_name
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_path = clip_dir / f"step_{global_step:09d}.mp4"
    latest_path = config.VIDEOS_DIR / f"{model_name}_latest.mp4"
    tmp_path = clip_dir / f"step_{global_step:09d}_tmp.mp4"

    frames = []
    max_dist = 0.0
    for step_i in range(max_steps):
        act, _ = eval_model.predict(obs, deterministic=True)
        obs, _, dones, infos = venv.step(act)
        dist = float(infos[0]["distance"])
        max_dist = max(max_dist, dist)
        if step_i % 2 == 0:
            d = base.data
            cam.lookat[:] = [float(d.qpos[0]) + 1.0, float(d.qpos[1]), max(float(d.qpos[2]) - 0.1, 0.5)]
            renderer.update_scene(d, camera=cam)
            bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr, (0, 0), (1280, 50), (18, 22, 30), -1)
            cv2.putText(
                bgr,
                f"{model_name.upper()}  |  {stage_label}  |  STEP {global_step:,}  |  DIST {max_dist:.1f}m",
                (22, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA,
            )
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if dones[0]:
            break

    renderer.close()
    venv.close()

    if frames:
        w = imageio.get_writer(str(tmp_path), fps=fps)
        for f in frames:
            w.append_data(f)
        w.close()
        _atomic_replace(tmp_path, clip_path)
        tmp_latest = Path(str(latest_path) + ".tmp.mp4")
        w2 = imageio.get_writer(str(tmp_latest), fps=fps)
        for f in frames:
            w2.append_data(f)
        w2.close()
        _atomic_replace(tmp_latest, latest_path)
        print(f"[{model_name}] Saved snapshot clip: {clip_path.name} (dist={max_dist:.2f}m)")
    return max_dist


def stitch_evolution_video(model_name: str, fps: int = 30) -> Path | None:
    clip_dir = CLIPS_DIR / model_name
    clips = sorted(clip_dir.glob("step_*.mp4"))
    if not clips:
        print(f"[{model_name}] No clips found in {clip_dir}")
        return None
    out = config.VIDEOS_DIR / f"{model_name}_evolution.mp4"
    tmp = config.VIDEOS_DIR / f"{model_name}_evolution_tmp.mp4"
    w = imageio.get_writer(str(tmp), fps=fps)
    for c in clips:
        reader = imageio.get_reader(str(c))
        for frame in reader:
            w.append_data(frame)
        reader.close()
    w.close()
    _atomic_replace(tmp, out)
    print(f"[{model_name}] Stitched {len(clips)} clips -> {out}")
    return out


class ResumableCallback(BaseCallback):
    def __init__(
        self,
        model_name: str,
        vec_env: VecNormalize,
        plan_idx: int,
        stage_key: str,
        track_name: str,
        stage_steps_before: int,
        global_steps_before: int,
        total_plan_steps: int,
        save_every: int,
        video_every: int,
        steps_scale: float,
        seed: int,
        stop_flag: dict,
        best_dist_ref: dict,
        viewer=None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.model_name = model_name
        self.vec_env = vec_env
        self.plan_idx = plan_idx
        self.stage_key = stage_key
        self.track_name = track_name
        self.stage_steps_before = stage_steps_before
        self.global_steps_before = global_steps_before
        self.total_plan_steps = total_plan_steps
        self.save_every = save_every
        self.video_every = video_every
        self.steps_scale = steps_scale
        self.seed = seed
        self.stop_flag = stop_flag
        self.best_dist_ref = best_dist_ref
        self.last_save_step = 0
        self.viewer = viewer
        self._last_sync = 0.0
        self.last_video_step = 0
        self.start_num_timesteps = 0

    def _on_training_start(self) -> None:
        self.start_num_timesteps = int(self.num_timesteps)

    def _delta_steps(self) -> int:
        return max(int(self.num_timesteps) - self.start_num_timesteps, 0)

    def _current_state(self) -> dict:
        delta = self._delta_steps()
        stage_done = self.stage_steps_before + delta
        global_done = self.global_steps_before + delta
        return {
            "model_name": self.model_name,
            "plan_idx": self.plan_idx,
            "stage_key": self.stage_key,
            "track_name": self.track_name,
            "stage_steps_done": int(stage_done),
            "global_steps_done": int(global_done),
            "total_plan_steps": int(self.total_plan_steps),
            "percent": round(100.0 * global_done / max(self.total_plan_steps, 1), 2),
            "best_dist": round(float(self.best_dist_ref["val"]), 2),
            "steps_scale": self.steps_scale,
            "seed": self.seed,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def _save_now(self, render_video: bool = False) -> None:
        state = self._current_state()
        _save_atomic_checkpoint(self.model, self.vec_env, RESUME_DIR, self.model_name, state)
        (config.LOGS_DIR / f"{self.model_name}_progress.json").write_text(json.dumps(state, indent=2))
        if render_video:
            mz = RESUME_DIR / f"{self.model_name}_latest.zip"
            vp = RESUME_DIR / f"{self.model_name}_latest_vecnorm.pkl"
            dist = render_snapshot_clip(
                self.model_name, mz, vp, self.track_name, state["global_steps_done"], self.stage_key
            )
            self.best_dist_ref["val"] = max(self.best_dist_ref["val"], dist)
            stitch_evolution_video(self.model_name)

    def _on_step(self) -> bool:
        if self.stop_flag["stop"]:

            print(f"[{self.model_name}] Stop signal received — saving checkpoint before exit...")
            self._save_now(render_video=False)
            return False
        if self.viewer is not None:
            now = time.monotonic()
            if now - self._last_sync >= 1.0 / 30.0:
                infos = self.locals.get("infos")
                if infos and "qpos" in infos[0]:
                    h, vm, vd = self.viewer
                    vd.qpos[:] = infos[0]["qpos"]
                    mujoco.mj_forward(vm, vd)
                    h.sync()
                    self._last_sync = now

    
        delta = self._delta_steps()
        if delta - self.last_save_step >= self.save_every:
            self.last_save_step = delta
            do_vid = (self.video_every > 0) and (delta - self.last_video_step >= self.video_every)
            if do_vid:
                self.last_video_step = delta
            self._save_now(render_video=do_vid)
            print(f"[{self.model_name}] Checkpoint saved @ {self.global_steps_before + delta:,} steps")
        return True

    def _on_training_end(self) -> None:
        if not self.stop_flag["stop"]:
            self._save_now(render_video=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable trainer with periodic evolution videos.")
    parser.add_argument("--model", default="mine", choices=["mine", "llm1", "llm2", "llm3"])
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=100_000, help="Checkpoint every N steps")
    parser.add_argument("--video-every", type=int, default=500_000, help="Evolution clip every N steps")
    parser.add_argument("--resume", action="store_true", help="Resume from models/resume/<model>_state.json")
    parser.add_argument("--init-stage", default=None, help="Start from saved previous stage (e.g. stage2a_slopes_turns)")
    parser.add_argument("--stitch-only", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--live-view", action="store_true")
    args = parser.parse_args()

    config.ensure_dirs()
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    if args.stitch_only:
        stitch_evolution_video(args.model)
        return

    reward_fn, policy_kwargs, ppo_params = _get_spec(args.model)
    resolved_device = config.get_device(args.device)
    plan = _build_plan(args.steps_scale)
    total_plan_steps = sum(p[2] for p in plan)

    start_idx = 0
    stage_steps_done = 0
    global_steps_done = 0
    best_dist_ref = {"val": 0.0}
    init_model = None
    init_vec = None

    state_file = RESUME_DIR / f"{args.model}_state.json"
    if args.resume and state_file.is_file():
        saved = json.loads(state_file.read_text())
        start_idx = int(saved["plan_idx"])
        stage_steps_done = int(saved["stage_steps_done"])
        global_steps_done = int(saved["global_steps_done"])
        best_dist_ref["val"] = float(saved.get("best_dist", 0.0))
        init_model = RESUME_DIR / f"{args.model}_latest.zip"
        init_vec = RESUME_DIR / f"{args.model}_latest_vecnorm.pkl"
        if start_idx >= len(plan):
            print(f"[{args.model}] Training already finished ({global_steps_done:,} steps)!")
            return
        print(f"[{args.model}] RESUMING at plan[{start_idx}] ({saved['stage_key']}), step {global_steps_done:,} / {total_plan_steps:,}")
    elif args.init_stage:
        if args.init_stage not in STAGE_NAMES:
            raise ValueError(f"Unknown --init-stage {args.init_stage}")
        start_idx = next(i for i, p in enumerate(plan) if p[0] == args.init_stage)
        prev_stage = STAGE_NAMES[STAGE_NAMES.index(args.init_stage) - 1]
        init_model = config.require_file(config.model_path(args.model, prev_stage), f"{args.model} {prev_stage} model")
        init_vec = config.require_file(config.vecnorm_path(args.model, prev_stage), f"{args.model} {prev_stage} vecnorm")
        global_steps_done = sum(p[2] for p in plan[:start_idx])
        print(f"[{args.model}] Starting from saved {prev_stage} -> {args.init_stage} ({global_steps_done:,} prior steps)")

    stop_flag = {"stop": False}

    def _handle_stop(signum, frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    log_dir = config.LOGS_DIR / args.model
    log_dir.mkdir(parents=True, exist_ok=True)

    viewer_ctx = (
        launch_web.launch(viewer_protocol.ViewerConfig(
            title=f"Creata LIVE ({args.model})",
            gfx="web", http_port=8080, private=True, open_browser=False,
        ))
        if args.live_view else nullcontext(None)
    )
    with viewer_ctx as live_handle:
        for idx in range(start_idx, len(plan)):    
            stage_key, tracks, stage_target, stage_lr, is_stage_end = plan[idx]
            already = stage_steps_done if idx == start_idx else 0
            remaining = stage_target - already
            if remaining <= 0:
                stage_steps_done = 0
                continue

            venv = _build_vec_env(tracks, args.n_envs, args.seed + idx * 100, reward_fn)
            if init_model is None:
                env = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
                _reset_sensor_stats(env)
                model = PPO(
                    "MlpPolicy", env, learning_rate=stage_lr, policy_kwargs=policy_kwargs,
                    tensorboard_log=str(log_dir), device=resolved_device, seed=args.seed, verbose=1, **ppo_params,
                )
                reset_ts = True
            else:
                env = VecNormalize.load(str(init_vec), venv)
                env.training = True
                env.norm_reward = True
                if already == 0:
                    _reset_sensor_stats(env)
                model = PPO.load(str(init_model), env=env, device=resolved_device, custom_objects={"learning_rate": stage_lr})
                model.tensorboard_log = str(log_dir)
                _set_stage_lr(model, stage_lr)
                reset_ts = False
            viewer_tuple = None
            if live_handle is not None:
                vm = mujoco.MjModel.from_xml_path(str(config.xml_path(tracks[0])))
                vd = mujoco.MjData(vm)
                live_handle.set_model(vm, data=vd)
                viewer_tuple = (live_handle, vm, vd)
            cb = ResumableCallback(
                model_name=args.model, vec_env=env, plan_idx=idx,
                stage_key=stage_key, track_name=tracks[0],
                stage_steps_before=already, global_steps_before=global_steps_done,
                total_plan_steps=total_plan_steps, save_every=args.save_every,
                video_every=args.video_every, steps_scale=args.steps_scale,
                seed=args.seed, stop_flag=stop_flag, best_dist_ref=best_dist_ref,
                viewer=viewer_tuple,
            )

            print(f"[{args.model}] Stage {stage_key} ({tracks[0]}): {remaining:,} remaining steps @ lr={stage_lr}")
            model.learn(total_timesteps=remaining, reset_num_timesteps=reset_ts, tb_log_name=args.model, callback=cb)

            if stop_flag["stop"]:
                env.close()
                print(f"[{args.model}] Safely paused & saved! Run again with --resume to continue from exact step.")
                return

            global_steps_done += remaining
            stage_steps_done = 0

            save_tag = stage_key if is_stage_end else f"{stage_key}_{tracks[0]}"
            out_m = config.model_path(args.model, save_tag)
            out_v = config.vecnorm_path(args.model, save_tag)
            model.save(str(out_m))
            env.save(str(out_v))

            next_state = {
                "model_name": args.model,
                "plan_idx": idx + 1,
                "stage_key": plan[idx + 1][0] if idx + 1 < len(plan) else "DONE",
                "track_name": plan[idx + 1][1][0] if idx + 1 < len(plan) else tracks[0],
                "stage_steps_done": 0,
                "global_steps_done": int(global_steps_done),
                "total_plan_steps": int(total_plan_steps),
                "percent": round(100.0 * global_steps_done / max(total_plan_steps, 1), 2),
                "best_dist": round(float(best_dist_ref["val"]), 2),
                "steps_scale": args.steps_scale,
                "seed": args.seed,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            _save_atomic_checkpoint(model, env, RESUME_DIR, args.model, next_state)
            env.close()
            (config.LOGS_DIR / f"{args.model}_progress.json").write_text(json.dumps(next_state, indent=2))
            dist = render_snapshot_clip(args.model, out_m, out_v, tracks[0], global_steps_done, stage_key)
            best_dist_ref["val"] = max(best_dist_ref["val"], dist)
            stitch_evolution_video(args.model)

            init_model, init_vec = out_m, out_v
            print(f"[{args.model}] Completed {save_tag} ({global_steps_done:,} / {total_plan_steps:,})")

    print(f"[{args.model}] ALL STAGES COMPLETE! Evolution video: videos/{args.model}_evolution.mp4")


if __name__ == "__main__":
    main()