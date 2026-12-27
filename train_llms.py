import argparse
import math

import numpy as np
import torch.nn as nn

import config
from train_mine import train_curriculum


# --- llm1 (Orange): Anthropic Sonnet 5.6 ---
def sonnet_reward(
    vel_along_track, heading_error, roll, pitch, lane_offset,
    action, prev_action, cleared_hurdle, fell, finished,
) -> float:
    def safe(x):
        x = float(x)
        return x if math.isfinite(x) else 0.0

    v = min(max(safe(vel_along_track), -2.0), 6.0)
    h = safe(heading_error)
    r = safe(roll)
    p = safe(pitch)
    y = safe(lane_offset)
    a = np.nan_to_num(np.asarray(action, dtype=np.float64))
    pa = np.nan_to_num(np.asarray(prev_action, dtype=np.float64))

    alive = 2.0
    progress = 2.5 * v
    if v > 0.0:
        progress *= 0.6 + 0.4 * max(0.0, math.cos(h))

    heading_cost = 0.5 * min(h * h, 2.0)
    lane_cost = 0.3 * min(y * y, 4.0)
    roll_cost = 1.0 * min(r * r, 1.0)
    pitch_cost = 0.8 * min(max(0.0, abs(p) - 0.2) ** 2, 1.0)
    energy_cost = 0.2 * float(np.sum(np.square(a)))
    smooth_cost = 0.05 * float(np.sum(np.square(a - pa)))

    reward = alive + progress - heading_cost - lane_cost - roll_cost - pitch_cost - energy_cost - smooth_cost
    if cleared_hurdle:
        reward += 40.0
    if fell:
        reward -= 30.0
    if finished:
        reward += 800.0

    return float(reward) if math.isfinite(reward) else 0.0


# --- llm2 (Green): Gemini Neon ---
def gemini_reward(
    vel_along_track, heading_error, roll, pitch, lane_offset,
    action, prev_action, cleared_hurdle, fell, finished,
) -> float:
    vel = float(vel_along_track)
    if not math.isfinite(vel):
        vel = 0.0
    heading = float(heading_error)
    if not math.isfinite(heading):
        heading = 0.0
    r = float(roll)
    if not math.isfinite(r):
        r = 0.0
    p = float(pitch)
    if not math.isfinite(p):
        p = 0.0
    lane = float(lane_offset)
    if not math.isfinite(lane):
        lane = 0.0

    act = np.asarray(action, dtype=np.float64).ravel()
    if not np.all(np.isfinite(act)):
        act = np.nan_to_num(act, copy=True, nan=0.0, posinf=0.4, neginf=-0.4)
    ctrl_cost = 0.10 * float(np.dot(act, act))

    if prev_action is not None:
        prev_act = np.asarray(prev_action, dtype=np.float64).ravel()
        if not np.all(np.isfinite(prev_act)):
            prev_act = np.nan_to_num(prev_act, copy=True, nan=0.0, posinf=0.4, neginf=-0.4)
        if prev_act.shape == act.shape:
            diff = act - prev_act
            smooth_cost = 0.05 * float(np.dot(diff, diff))
        else:
            smooth_cost = 0.0
    else:
        smooth_cost = 0.0

    v = max(-5.0, min(12.0, vel))
    heading_cos = math.cos(heading)
    align = 0.5 * (1.0 + heading_cos)
    roll_sq = min(r * r, 4.0)
    pitch_sq = min(p * p, 4.0)
    lane_sq = min(lane * lane, 9.0)
    upright = math.exp(-2.0 * (roll_sq + 0.5 * pitch_sq))

    if fell:
        reward = -10.0 + 0.5 * min(0.0, v) - ctrl_cost - smooth_cost
    else:
        alive_bonus = 1.0
        vel_reward = 1.25 * v + 0.40 * max(0.0, v) * upright * align
        posture_reward = 0.25 * upright - 0.30 * roll_sq - 0.15 * pitch_sq
        track_reward = 0.30 * heading_cos + 0.25 * math.exp(-1.5 * lane_sq) - 0.25 * lane_sq
        hurdle_val = float(cleared_hurdle) if cleared_hurdle else 0.0
        if not math.isfinite(hurdle_val):
            hurdle_val = 0.0
        hurdle_bonus = 15.0 * max(0.0, hurdle_val)
        finish_bonus = 750.0 if finished else 0.0
        reward = (
            alive_bonus + vel_reward + posture_reward + track_reward
            + hurdle_bonus + finish_bonus - ctrl_cost - smooth_cost
        )

    reward = float(reward)
    return reward if math.isfinite(reward) else 0.0


# --- llm3 (Red): ChatGPT ---
def chatgpt_reward(
    vel_along_track, heading_error, roll, pitch, lane_offset,
    action, prev_action, cleared_hurdle, fell, finished,
) -> float:
    def finite_scalar(value, default=0.0):
        try:
            value = float(value)
            return value if math.isfinite(value) else default
        except (TypeError, ValueError, OverflowError):
            return default

    def finite_vector(values):
        try:
            vector = np.asarray(values, dtype=np.float64).reshape(-1)
            return np.clip(
                np.nan_to_num(vector, copy=True, nan=0.0, posinf=0.4, neginf=-0.4),
                -0.4, 0.4,
            )
        except (TypeError, ValueError, OverflowError):
            return np.zeros(0, dtype=np.float64)

    velocity = float(np.clip(finite_scalar(vel_along_track), -1.0, 3.0))
    heading = float(np.clip(finite_scalar(heading_error), -math.pi, math.pi))
    roll_value = float(np.clip(finite_scalar(roll), -math.pi, math.pi))
    pitch_value = float(np.clip(finite_scalar(pitch), -math.pi, math.pi))
    lane = float(np.clip(finite_scalar(lane_offset), -1.0, 1.0))

    current_action = finite_vector(action)
    previous_action = finite_vector(prev_action)

    action_cost = float(np.mean(np.square(current_action))) if current_action.size else 0.0
    common_size = min(current_action.size, previous_action.size)
    smoothness_cost = (
        float(np.mean(np.square(current_action[:common_size] - previous_action[:common_size])))
        if common_size else 0.0
    )

    reward = 0.0 if bool(fell) else 1.5
    reward += 1.25 * velocity
    reward -= 0.65 * abs(heading)
    reward -= 0.45 * (abs(roll_value) + abs(pitch_value))
    reward -= 0.90 * abs(lane)
    reward -= 0.30 * lane * lane
    reward -= 0.10 * action_cost
    reward -= 0.20 * smoothness_cost
    if bool(cleared_hurdle):
        reward += 2.5
    if bool(fell):
        reward -= 12.0
    if bool(finished):
        reward += 20.0
    if not math.isfinite(reward):
        return -12.0
    return float(reward)


LLM_SUBMISSIONS = {
    "llm1": {
        "reward_fn": sonnet_reward,
        "policy_kwargs": {"net_arch": dict(pi=[256, 256], vf=[512, 256]), "activation_fn": nn.ELU},
        "ppo_params": {"n_steps": 2048, "batch_size": 512, "n_epochs": 8, "gamma": 0.995, "gae_lambda": 0.95, "ent_coef": 0.0, "clip_range": 0.2},
    },
    "llm2": {
        "reward_fn": gemini_reward,
        "policy_kwargs": {"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "activation_fn": nn.Tanh, "ortho_init": True, "log_std_init": -1.0},
        "ppo_params": {"n_steps": 1024, "batch_size": 256, "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95, "ent_coef": 0.0005, "clip_range": 0.2},
    },
    "llm3": {
        "reward_fn": chatgpt_reward,
        "policy_kwargs": {"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "activation_fn": nn.Tanh},
        "ppo_params": {"n_steps": 2048, "batch_size": 256, "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95, "ent_coef": 0.005, "clip_range": 0.2},
    },
}

ALLOWED_PPO_KEYS = {"n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "ent_coef", "clip_range"}


def validate_submission(name: str, sub: dict, n_envs: int) -> None:
    fn = sub["reward_fn"]
    zero_a = np.zeros(17, dtype=np.float32)
    max_a = np.full(17, 0.4, dtype=np.float32)
    neg_a = np.full(17, -0.4, dtype=np.float32)
    for arr in (zero_a, max_a, neg_a):
        arr.setflags(write=False)

    test_cases = [
        (2.0, 0.05, 0.05, 0.05, 0.1, zero_a, zero_a, False, False, False),
        (0.0, 0.0, 0.8, 0.8, 0.5, max_a, neg_a, False, True, False),
        (3.5, 0.0, 0.0, 0.0, 0.0, max_a, zero_a, True, False, True),
        (-1.0, math.pi, -0.5, 0.5, -1.0, neg_a, max_a, False, False, False),
    ]
    for tc in test_cases:
        out = fn(*tc)
        if not isinstance(out, (int, float, np.floating)) or not math.isfinite(float(out)):
            raise ValueError(f"{name}: reward_fn returned invalid value {out!r}")

    pk = sub["policy_kwargs"]
    pp = sub["ppo_params"]
    if not isinstance(pk, dict) or not isinstance(pp, dict):
        raise ValueError(f"{name}: policy_kwargs and ppo_params must be dicts")
    extra_keys = set(pp) - ALLOWED_PPO_KEYS
    if extra_keys:
        raise ValueError(f"{name}: unexpected ppo_params keys {extra_keys}")

    rollout_size = int(pp["n_steps"]) * int(n_envs)
    batch_size = int(pp["batch_size"])
    if batch_size <= 0 or rollout_size % batch_size != 0:
        raise ValueError(f"{name}: (n_steps * n_envs)={rollout_size} not divisible by batch_size={batch_size}")
    if not (0.0 < float(pp["gamma"]) <= 1.0 and 0.0 < float(pp["gae_lambda"]) <= 1.0):
        raise ValueError(f"{name}: gamma and gae_lambda must be in (0, 1]")
    if float(pp["ent_coef"]) < 0.0 or float(pp["clip_range"]) <= 0.0 or int(pp["n_epochs"]) < 1:
        raise ValueError(f"{name}: invalid ent_coef / clip_range / n_epochs")
    print(f"[VALIDATOR OK] {name}: reward finite & immutable, batch_size={batch_size} divides {rollout_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train competing LLM models fairly.")
    parser.add_argument("--models", default="llm1,llm2,llm3")
    parser.add_argument("--device", default=None, help="cpu | cuda | mps")
    parser.add_argument("--n-envs", type=int, default=config.N_ENVS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=100_000)
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--skip-gate", action="store_true")
    args = parser.parse_args()

    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    for name in selected:
        if name not in LLM_SUBMISSIONS:
            raise ValueError(f"Unknown model '{name}'. Choose from: {list(LLM_SUBMISSIONS)}")
        validate_submission(name, LLM_SUBMISSIONS[name], args.n_envs)

    for name in selected:
        sub = LLM_SUBMISSIONS[name]
        train_curriculum(
            run_name=name,
            reward_fn=sub["reward_fn"],
            policy_kwargs=sub["policy_kwargs"],
            ppo_params=sub["ppo_params"],
            device=args.device,
            n_envs=args.n_envs,
            seed=args.seed,
            smoke_test=args.smoke_test,
            smoke_steps=args.smoke_steps,
            steps_scale=args.steps_scale,
            skip_gate=args.skip_gate,
        )


if __name__ == "__main__":
    main()