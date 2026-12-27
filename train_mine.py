import argparse
from functools import partial

import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

import config
from creata_env import default_reward, make_env

# ==============================================================================
# FUN PART: EDIT YOUR CHAMPION REWARD, NETWORK & PPO SETTINGS HERE
# ==============================================================================
MY_REWARD = default_reward

MY_POLICY_KWARGS = {
    "log_std_init": -1.0,
    "net_arch": {"pi": [256, 256], "vf": [256, 256]},
    "activation_fn": nn.Tanh,
}

MY_PPO_PARAMS = {
    "n_steps": 2048,        # 512 * 8 envs = 4,096 transitions per update
    "batch_size": 256,
    "n_epochs": 10,
    "gamma": 0.99,
    "target_kl": 0.03,
    "gae_lambda": 0.95,
    "ent_coef": 0.0,
    "clip_range": 0.2,
}
# ==============================================================================

STAGE_NAMES = list(config.STAGES.keys())
STAGE2B_SUBTRACKS = ("stage2b_h08", "stage2b_h14", "stage2b_h22")
STAGE3_POOL_SIZE = 8


def _env_thunk(stage: str, seed: int, reward_fn):
    return make_env(stage=stage, seed=seed, reward_fn=reward_fn)


def _build_vec_env(stages: list[str], n_envs: int, seed: int, reward_fn):
    thunks = [
        partial(_env_thunk, stages[i % len(stages)], seed + i, reward_fn)
        for i in range(n_envs)
    ]
    base_env = DummyVecEnv(thunks) if n_envs == 1 else SubprocVecEnv(thunks)
    return VecMonitor(base_env)


def _stage_pool_names(stage: str) -> list[str]:
    if stage == "stage3_gauntlet":
        pool = [f"stage3_pool_{i}" for i in range(STAGE3_POOL_SIZE)]
        if all(config.xml_path(p).is_file() for p in pool):
            return pool
    return [stage]


def _reset_sensor_stats(vec_env: VecNormalize) -> None:
    """Prevent zero-variance explosion on the 5 obstacle/steering sensors across stages."""
    vec_env.obs_rms.mean[-5:] = 0.0
    vec_env.obs_rms.var[-5:] = 1.0


def _set_stage_lr(model: PPO, lr: float) -> None:
    """Force explicit per-stage LR so reset_num_timesteps=False never freezes it."""
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr
    for group in model.policy.optimizer.param_groups:
        group["lr"] = lr


def _check_stage_assets() -> None:
    items = []
    for name in (*STAGE_NAMES, *STAGE2B_SUBTRACKS):
        items.append((config.xml_path(name), f"{name} XML"))
        items.append((config.ASSETS_DIR / f"{name}_spec.json", f"{name} spec JSON"))
    config.require_artifacts(items)


def _evaluate_gate(model_path, vecnorm_path, stage: str, device: str) -> tuple[float, bool, bool]:
    raw = DummyVecEnv([lambda: make_env(stage=stage)])
    venv = VecNormalize.load(str(vecnorm_path), raw)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(str(model_path), device=device)

    obs = venv.reset()
    last_info = {"distance": 0.0, "finished": False, "fell": False}
    for _ in range(config.MAX_EPISODE_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = venv.step(action)
        last_info = infos[0]
        if dones[0]:
            break
    venv.close()
    return float(last_info["distance"]), bool(last_info["finished"]), bool(last_info["fell"])


def train_curriculum(
    run_name: str,
    reward_fn,
    policy_kwargs: dict,
    ppo_params: dict,
    device: str | None = None,
    n_envs: int = config.N_ENVS,
    seed: int = 42,
    smoke_test: bool = False,
    smoke_steps: int = 100_000,
    steps_scale: float = 1.0,
    start_stage: str = "stage1_flat",
    skip_gate: bool = False,
) -> None:
    config.ensure_dirs()
    _check_stage_assets()
    resolved_device = config.get_device(device)

    if start_stage not in STAGE_NAMES:
        raise ValueError(f"Unknown start_stage '{start_stage}'. Choose from: {STAGE_NAMES}")
    start_idx = STAGE_NAMES.index(start_stage)

    log_dir = config.LOGS_DIR / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    run_ppo = dict(ppo_params)

    prev_model_path = None
    prev_vecnorm_path = None
    if start_idx > 0:
        prev_stage = STAGE_NAMES[start_idx - 1]
        prev_model_path = config.require_file(
            config.model_path(run_name, prev_stage), f"{run_name} {prev_stage} model"
        )
        prev_vecnorm_path = config.require_file(
            config.vecnorm_path(run_name, prev_stage), f"{run_name} {prev_stage} vecnorm"
        )

    # Expand stage plan: Stage 2B splits evenly into 0.08 -> 0.14 -> 0.22 (500k each)
    plan = []
    for stage in STAGE_NAMES[start_idx:]:
        cfg = config.STAGES[stage]
        if stage == "stage2b_hurdles":
            sub_steps = int(cfg["timesteps"] // len(STAGE2B_SUBTRACKS))
            for sub_i, sub_name in enumerate(STAGE2B_SUBTRACKS):
                plan.append((stage, [sub_name], sub_steps, float(cfg["lr"]), sub_i == len(STAGE2B_SUBTRACKS) - 1))
        else:
            plan.append((stage, _stage_pool_names(stage), int(cfg["timesteps"]), float(cfg["lr"]), True))

    per_sub_smoke = max(int(smoke_steps // len(plan)), n_envs * run_ppo["n_steps"])

    print(
        f"[{run_name}] device={resolved_device} n_envs={n_envs} "
        f"smoke_test={smoke_test} steps_scale={steps_scale} start={start_stage}"
    )

    for step_i, (stage_key, track_names, base_steps, stage_lr, is_stage_end) in enumerate(plan):
        total_steps = per_sub_smoke if smoke_test else max(int(base_steps * steps_scale), 1)
        venv = _build_vec_env(track_names, n_envs, seed + step_i * 100, reward_fn)

        if prev_model_path is None:
            env = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
            _reset_sensor_stats(env)
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=stage_lr,
                policy_kwargs=policy_kwargs,
                tensorboard_log=str(log_dir),
                device=resolved_device,
                seed=seed,
                verbose=1,
                **run_ppo,
            )
            reset_ts = True
        else:
            env = VecNormalize.load(str(prev_vecnorm_path), venv)
            env.training = True
            env.norm_reward = True
            _reset_sensor_stats(env)
            model = PPO.load(
                str(prev_model_path),
                env=env,
                device=resolved_device,
                custom_objects={"learning_rate": stage_lr},
            )
            model.tensorboard_log = str(log_dir)
            _set_stage_lr(model, stage_lr)
            reset_ts = False

        label = track_names[0] if len(track_names) == 1 else f"{stage_key} ({len(track_names)} seeds)"
        print(f"[{run_name}] Run {label}: {total_steps:,} steps @ lr={stage_lr}")
        model.learn(total_timesteps=total_steps, reset_num_timesteps=reset_ts, tb_log_name=run_name)

        save_tag = stage_key if is_stage_end else f"{stage_key}_{track_names[0]}"
        out_model = config.model_path(run_name, save_tag)
        out_vecnorm = config.vecnorm_path(run_name, save_tag)
        model.save(str(out_model))
        env.save(str(out_vecnorm))
        env.close()

        prev_model_path = out_model
        prev_vecnorm_path = out_vecnorm
        print(f"[{run_name}] Saved {out_model.name} + {out_vecnorm.name}")

        # Stage 1 >50m gate check before advancing (skipped in smoke test or --skip-gate)
        if stage_key == "stage1_flat" and not smoke_test and not skip_gate:
            dist, fin, fell = _evaluate_gate(out_model, out_vecnorm, "stage1_flat", resolved_device)
            print(f"[{run_name}] Stage 1 gate check: dist={dist:.2f}m finished={fin} fell={fell}")
            if dist < 50.0:
                print(
                    f"[{run_name}] GATE FAILED (< 50m). Tune reward/LR and re-run "
                    f"(or pass --skip-gate to continue anyway)."
                )
                return


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOUR champion Creata humanoid.")
    parser.add_argument("--run-name", default="mine")
    parser.add_argument("--device", default=None, help="cpu | cuda | mps")
    parser.add_argument("--n-envs", type=int, default=config.N_ENVS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="100k-step end-to-end gate test")
    parser.add_argument("--smoke-steps", type=int, default=100_000)
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--start-stage", default="stage1_flat", choices=STAGE_NAMES)
    parser.add_argument("--skip-gate", action="store_true")
    args = parser.parse_args()

    train_curriculum(
        run_name=args.run_name,
        reward_fn=MY_REWARD,
        policy_kwargs=MY_POLICY_KWARGS,
        ppo_params=MY_PPO_PARAMS,
        device=args.device,
        n_envs=args.n_envs,
        seed=args.seed,
        smoke_test=args.smoke_test,
        smoke_steps=args.smoke_steps,
        steps_scale=args.steps_scale,
        start_stage=args.start_stage,
        skip_gate=args.skip_gate,
    )


if __name__ == "__main__":
    main()