import argparse
import os
import signal
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from mujoco.studio import launch_web, viewer_protocol
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import config
import train_resumable as tr
import watch_live
from creata_env import make_env

RUNNERS = (
    ("mine", "m1_", -3.0, "MY MODEL"),
    ("llm1", "m2_", -1.0, "SONNET"),
    ("llm2", "m3_",  1.0, "GEMINI"),
    ("llm3", "m4_",  3.0, "CHATGPT"),
)


def _save_runner(name: str, model: PPO, venv: VecNormalize, ckpt: str) -> None:
    mp = config.model_path(name, ckpt)
    vp = config.vecnorm_path(name, ckpt)
    m_tmp = Path(str(mp) + ".tmp.zip")
    v_tmp = Path(str(vp) + ".tmp.pkl")
    model.save(str(m_tmp))
    venv.save(str(v_tmp))
    os.replace(m_tmp, mp)
    os.replace(v_tmp, vp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 4-lane race that keeps learning forever.")
    parser.add_argument("--stage", default="stage3_gauntlet")
    parser.add_argument("--ckpt", default="stage3_gauntlet")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--rollout", type=int, default=512, help="Steps between PPO updates")
    parser.add_argument("--save-every", type=int, default=5000, help="Auto-save every N steps")
    parser.add_argument("--no-sleep", action="store_true", help="Run faster than real time")
    args = parser.parse_args()

    arena_xml = watch_live._build_4lane_xml(args.stage)
    am = mujoco.MjModel.from_xml_path(str(arena_xml))
    ad = mujoco.MjData(am)

    agents = []
    for name, prefix, lane_y, label in RUNNERS:
        rfn, _, _ = tr._get_spec(name)
        raw = DummyVecEnv([lambda s=args.stage, r=rfn: make_env(stage=s, reward_fn=r)])
        vp = config.require_file(config.vecnorm_path(name, args.ckpt), f"{name} vecnorm")
        mp = config.require_file(config.model_path(name, args.ckpt), f"{name} model")
        venv = VecNormalize.load(str(vp), raw)
        venv.training = True
        venv.norm_reward = True
        model = PPO.load(str(mp), env=venv, device="cpu")
        model.n_steps = args.rollout
        model.rollout_buffer.buffer_size = args.rollout
        model.rollout_buffer.reset()
        model.batch_size = min(model.batch_size, args.rollout)
        model.set_logger(configure(None, []))
        model.target_kl = 0.03
        tr._set_stage_lr(model, args.lr)

        obs = venv.reset()
        j = mujoco.mj_name2id(am, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root")
        adr = int(am.jnt_qposadr[j])
        agents.append({
            "name": name, "label": label, "model": model, "venv": venv,
            "obs": obs, "ep_start": np.ones((1,), dtype=bool),
            "slice": slice(adr, adr + 24), "lane_y": lane_y,
            "best": 0.0,
        })

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda s, f: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda s, f: stop.__setitem__("flag", True))

    cfg = viewer_protocol.ViewerConfig(
        title="Creata Lifelong 4-Lane Race (Learning Live!)",
        gfx="web", http_port=8080, private=True, open_browser=False,
    )
    step = 0
    with launch_web.launch(cfg) as handle:
        handle.set_model(am, data=ad)
        print("All 4 robots racing & learning live! Ctrl+C saves all 4 improved brains.")
        try:
            while handle.is_running() and not stop["flag"]:
                for ag in agents:
                    m = ag["model"]
                    with torch.no_grad():
                        act, val, lp = m.policy(torch.as_tensor(ag["obs"], device=m.device))
                    act_np = act.cpu().numpy()
                    clipped = np.clip(act_np, m.action_space.low, m.action_space.high)
                    new_obs, rew, done, infos = ag["venv"].step(clipped)
                    m.rollout_buffer.add(ag["obs"], act_np, rew, ag["ep_start"], val, lp)
                    ag["obs"], ag["ep_start"] = new_obs, done
                    ag["best"] = max(ag["best"], float(infos[0]["distance"]))

                    qp = infos[0]["qpos"].copy()
                    qp[1] += ag["lane_y"]
                    ad.qpos[ag["slice"]] = qp

                mujoco.mj_forward(am, ad)
                handle.sync()
                step += 1

                if step % args.rollout == 0:
                    summary = []
                    for ag in agents:
                        m = ag["model"]
                        with torch.no_grad():
                            lv = m.policy.predict_values(torch.as_tensor(ag["obs"], device=m.device))
                        m.rollout_buffer.compute_returns_and_advantage(last_values=lv, dones=ag["ep_start"])
                        m.train()
                        m.rollout_buffer.reset()
                        std = float(m.policy.log_std.detach().exp().mean().item())
                        summary.append(f"{ag['label']}: best={ag['best']:.1f}m std={std:.2f}")
                    print(f"[step {step:,}] " + " | ".join(summary))

                if step % args.save_every == 0:
                    for ag in agents:
                        _save_runner(ag["name"], ag["model"], ag["venv"], args.ckpt)
                    print(f"[step {step:,}] Saved all 4 upgraded brains!")

                if not args.no_sleep:
                    time.sleep(0.015)
        finally:
            print("Saving all 4 improved brains permanently...")
            for ag in agents:
                _save_runner(ag["name"], ag["model"], ag["venv"], args.ckpt)
                ag["venv"].close()
            if arena_xml.exists():
                arena_xml.unlink()
            print("All 4 brains saved! Next time you run this, they start even stronger.")


if __name__ == "__main__":
    main()