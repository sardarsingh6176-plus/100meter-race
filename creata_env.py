import inspect
import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.envs.mujoco.humanoid_v5 import HumanoidEnv

import config
import track_builder as tb

NON_FOOT_GEOMS = {
    "torso1", "head", "uwaist", "lwaist", "butt",
    "right_thigh1", "right_shin1",
    "left_thigh1", "left_shin1",
    "right_uarm1", "right_larm", "right_hand",
    "left_uarm1", "left_larm", "left_hand",
}


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def quat_to_euler(q) -> tuple[float, float, float]:
    """Convert MuJoCo quaternion (w, x, y, z) to (roll, pitch, yaw) radians."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def compute_sensors(spec: dict, x: float, y: float, yaw: float) -> np.ndarray:
    """Return 5 obstacle/steering sensors pre-scaled to [-1, 1]."""
    wx, wy = tb.next_waypoint(spec, x)
    dist, height, _ = tb.next_hurdle(spec, x)
    slope = tb.ground_slope(spec, x)

    desired_heading = math.atan2(wy - y, max(wx - x, 1.5))
    target_angle = wrap_angle(desired_heading - yaw) / math.pi
    lane_offset = float(np.clip(y - wy, -1.0, 1.0))
    dist_norm = float(np.clip(dist / 10.0, 0.0, 1.0) * 2.0 - 1.0)
    height_norm = float(np.clip(height / 0.35, 0.0, 1.0))
    slope_norm = float(np.clip(slope / math.radians(15.0), -1.0, 1.0))
    return np.array(
        [target_angle, lane_offset, dist_norm, height_norm, slope_norm],
        dtype=np.float32,
    )


def default_reward(
    vel_along_track: float,
    heading_error: float,
    roll: float,
    pitch: float,
    lane_offset: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    cleared_hurdle: bool,
    fell: bool,
    finished: bool,
    dist_to_hurdle: float = 10.0,
    hurdle_height: float = 0.0,
    max_foot_clearance: float = 0.0,
) -> float:
    reward = 0.0
    if not fell:
        reward += 5  # alive bonus prevents suicidal early falling
    reward += 1.5 * vel_along_track
    if vel_along_track > 0.5:
        reward += 0.4 * math.cos(heading_error)
    reward -= 0.5 * (roll * roll + pitch * pitch)
    reward -= 0.08 * float(np.sum((action - prev_action) ** 2))
    reward -= 0.1 * float(np.sum(action ** 2))
    reward -= 0.15 * abs(lane_offset)
    if cleared_hurdle:
        reward += 5.0
    # Localized knee-lift shaping within 1.2m of a hurdle
    if 0.0 <= dist_to_hurdle <= 1.2 and hurdle_height > 0.0 and vel_along_track > 0.3:
        target_clearance = hurdle_height + 0.05
        ratio = min(max_foot_clearance / max(target_clearance, 1e-6), 1.0)
        reward += 0.3 * max(ratio, 0.0)
    if fell:
        reward -= 10.0
    if finished:
        reward += 20.0
    return float(reward)


class CreataHumanoidEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(
        self,
        stage: str = "stage1_flat",
        seed: int = 0,
        reward_fn=None,
        xml_path=None,
        spec: dict | None = None,
        render_mode: str | None = None,
        max_episode_steps: int = config.MAX_EPISODE_STEPS,
    ):
        super().__init__()
        self.stage = stage
        self.seed_value = seed
        self.reward_fn = reward_fn or default_reward
        self.max_episode_steps = int(max_episode_steps)
        self.render_mode = render_mode

        if spec is not None:
            self.spec_data = spec
        else:
            spec_file = config.ASSETS_DIR / f"{stage}_spec.json"
            config.require_file(spec_file, f"{stage} spec JSON")
            self.spec_data = tb.load_track_spec(stage)

        target_xml = config.require_file(
            xml_path if xml_path is not None else config.xml_path(stage),
            f"{stage} XML",
        )

        self.base = HumanoidEnv(
            xml_file=str(target_xml),
            terminate_when_unhealthy=False,
            forward_reward_weight=0.0,
            ctrl_cost_weight=0.0,
            contact_cost_weight=0.0,
            healthy_reward=0.0,
            render_mode=render_mode,
        )

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(353,), dtype=np.float32
        )
        self.action_space = self.base.action_space

        model = self.base.model
        self.left_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
        self.right_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")
        self.non_foot_ids = set()
        for name in NON_FOOT_GEOMS:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0:
                self.non_foot_ids.add(gid)

        self.hurdle_geom_to_id: dict[int, int] = {}
        for h in self.spec_data["hurdles"]:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"hurdle_{h['id']}")
            if gid >= 0:
                self.hurdle_geom_to_id[gid] = int(h["id"])

        self.step_count = 0
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.prev_pos_xy = np.zeros(2, dtype=np.float64)
        self.cleared_hurdles: set[int] = set()
        self.hit_hurdles: set[int] = set()

        self._reward_sig = inspect.signature(self.reward_fn)
        self._accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in self._reward_sig.parameters.values()
        )

    def _build_obs(self, base_obs: np.ndarray) -> np.ndarray:
        x, y = float(self.base.data.qpos[0]), float(self.base.data.qpos[1])
        _, _, yaw = quat_to_euler(self.base.data.qpos[3:7])
        sensors = compute_sensors(self.spec_data, x, y, yaw)
        return np.concatenate([np.asarray(base_obs, dtype=np.float32), sensors]).astype(np.float32)

    def _foot_clearance(self, x: float) -> float:
        ground_z = tb.ground_height(self.spec_data, x)
        left_z = float(self.base.data.geom_xpos[self.left_foot_id, 2]) - 0.075
        right_z = float(self.base.data.geom_xpos[self.right_foot_id, 2]) - 0.075
        return max(left_z - ground_z, right_z - ground_z, 0.0)

    def _make_info(
        self,
        speed: float = 0.0,
        rel_height: float = 0.0,
        fell: bool = False,
        finished: bool = False,
        cleared_hurdle: bool = False,
    ) -> dict:
        return {
            "qpos": self.base.data.qpos.copy(),
            "distance": float(self.base.data.qpos[0]),
            "speed": float(speed),
            "rel_height": float(rel_height),
            "fell": bool(fell),
            "finished": bool(finished),
            "cleared_hurdle": bool(cleared_hurdle),
            "stage": self.stage,
            "time": float(self.step_count * self.base.dt),
            "hurdles_cleared": int(len(self.cleared_hurdles)),
            "hurdles_total": int(len(self.spec_data["hurdles"])),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        base_obs, _ = self.base.reset(seed=seed, options=options)
        self.step_count = 0
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.prev_pos_xy = self.base.data.qpos[:2].copy()
        self.cleared_hurdles.clear()
        self.hit_hurdles.clear()

        x = float(self.base.data.qpos[0])
        rel_height = float(self.base.data.qpos[2]) - tb.ground_height(self.spec_data, x)
        return self._build_obs(base_obs), self._make_info(rel_height=rel_height)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        base_obs, _, _, _, _ = self.base.step(action)
        self.step_count += 1

        data = self.base.data
        x, y, z = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
        roll, pitch, yaw = quat_to_euler(data.qpos[3:7])

        ground_z = tb.ground_height(self.spec_data, x)
        rel_height = z - ground_z

        dt = float(self.base.dt)
        vel_xy = (data.qpos[:2] - self.prev_pos_xy) / dt
        wx, wy = tb.next_waypoint(self.spec_data, x)
        dir_vec = np.array([max(wx - x, 1.5), wy - y], dtype=np.float64)
        unit_dir = dir_vec / max(float(np.linalg.norm(dir_vec)), 1e-6)
        vel_along_track = float(np.dot(vel_xy, unit_dir))

        desired_heading = math.atan2(wy - y, max(wx - x, 1.5))
        heading_error = wrap_angle(desired_heading - yaw)
        lane_offset = float(y - wy)

        if self.hurdle_geom_to_id:
            for i in range(int(data.ncon)):
                c = data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in self.hurdle_geom_to_id and g2 in self.non_foot_ids:
                    self.hit_hurdles.add(self.hurdle_geom_to_id[g1])
                elif g2 in self.hurdle_geom_to_id and g1 in self.non_foot_ids:
                    self.hit_hurdles.add(self.hurdle_geom_to_id[g2])

        cleared_hurdle = False
        for h in self.spec_data["hurdles"]:
            hid = int(h["id"])
            if (
                hid not in self.cleared_hurdles
                and hid not in self.hit_hurdles
                and x > h["x"] + h["depth"] / 2.0
            ):
                self.cleared_hurdles.add(hid)
                cleared_hurdle = True

        dist_to_hurdle, hurdle_height, _ = tb.next_hurdle(self.spec_data, x)
        max_foot_clearance = self._foot_clearance(x)

        finite = bool(np.all(np.isfinite(base_obs)) and np.all(np.isfinite(data.qpos)))
        fell = (rel_height < 0.90) or (not finite)
        finished = (not fell) and (x >= 100.0)
        terminated = fell or finished
        truncated = (self.step_count >= self.max_episode_steps) and not terminated

        reward_kwargs = {
            "vel_along_track": vel_along_track,
            "heading_error": heading_error,
            "roll": roll,
            "pitch": pitch,
            "lane_offset": lane_offset,
            "action": action,
            "prev_action": self.prev_action,
            "cleared_hurdle": cleared_hurdle,
            "fell": fell,
            "finished": finished,
            "dist_to_hurdle": dist_to_hurdle,
            "hurdle_height": hurdle_height,
            "max_foot_clearance": max_foot_clearance,
        }
        if not self._accepts_var_kw:
            reward_kwargs = {
                k: v for k, v in reward_kwargs.items() if k in self._reward_sig.parameters
            }
        reward = float(self.reward_fn(**reward_kwargs))
        if not math.isfinite(reward):
            reward = -10.0

        self.prev_action = action.copy()
        self.prev_pos_xy = data.qpos[:2].copy()

        obs = self._build_obs(base_obs) if finite else np.zeros(353, dtype=np.float32)
        info = self._make_info(
            speed=vel_along_track,
            rel_height=rel_height,
            fell=fell,
            finished=finished,
            cleared_hurdle=cleared_hurdle,
        )
        return obs, reward, bool(terminated), bool(truncated), info

    def render(self):
        return self.base.render()

    def close(self):
        self.base.close()


def make_env(
    stage: str = "stage1_flat",
    seed: int = 0,
    reward_fn=None,
    xml_path=None,
    spec: dict | None = None,
    render_mode: str | None = None,
    max_episode_steps: int = config.MAX_EPISODE_STEPS,
) -> CreataHumanoidEnv:
    return CreataHumanoidEnv(
        stage=stage,
        seed=seed,
        reward_fn=reward_fn,
        xml_path=xml_path,
        spec=spec,
        render_mode=render_mode,
        max_episode_steps=max_episode_steps,
    )