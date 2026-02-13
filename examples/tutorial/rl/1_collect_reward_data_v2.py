"""
脚本作用：同时连接双臂机器人和双臂遥操作手柄，以30Hz的频率记录数据（图像、状态、动作），
并允许用户按键标注奖励（Reward），最后保存为 LeRobot 数据集格式。

python /home/ysy/hj/lerobot/examples/tutorial/rl/1_collect_reward_data_v2.py   --config_path=/home/ysy/hj/lerobot/examples/tutorial/rl/config/env_config_bi_so101_rl_ee_ik.json

T：切换跟随/暂停
S：成功标注
R：重采
ESC：停止


1. 自动校准
- 如果检测到主臂或从臂未校准，会自动触发校准流程
- 这一步仍会提示你手动配合（校准流程本身是交互式）
2. 自动边界估计（EE bounds）
- 自动读取主臂遥操姿态
- 用 URDF + FK 计算 EE 坐标范围
- 分别得到左右臂边界，并输出日志
- 默认取 左右臂交集 （更安全）
- 若交集为空，则退回并集并警告
3. 将新边界写回配置
- cfg.env.processor.inverse_kinematics.end_effector_bounds 会被自动更新
- 后续动作会基于新边界执行，减少“回弹”
=====================================================

终端输出样例（你会看到）

```
检测到从臂未校准，开始校准
检测到主臂 left_arm 未校准，开始校准
自动边界估计开始（请自由遥操 20 秒）
左臂 EE 边界: min=[...], max=[...]
右臂 EE 边界: min=[...], max=[...]
自动估计最终 EE 边界: min=[...], max=

```
为什么这会改善“回弹”

你当前的回弹是 从臂回到 EE bounds 限制范围内 的行为。
 如果 bounds 太小或偏移，系统会强制把位置拉回边界内，所以看起来“自己动回去”。
 自动估计能确保 bounds 基于真实遥操范围，因此避免错误拉回。
 ===============================================================
"""

import time
import logging
import json
import numpy as np
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from pynput import keyboard
    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False
    import sys
    import select
    import termios
    import tty
    import threading


if PYNPUT_AVAILABLE:
    class KeyboardListener:
        def __init__(self, success_key: str = "s", stop_key: str = "esc") -> None:
            self.success_key = success_key
            self.stop_key = stop_key
            self.is_success_pressed = False
            self.stop_requested = False
            self.is_intervention = True
            self.rerecord_requested = False
            self._toggle_down = False
            self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
            self.listener.start()

        def on_press(self, key) -> None:
            try:
                if hasattr(key, "char") and key.char == self.success_key:
                    self.is_success_pressed = True
                elif hasattr(key, "char") and key.char == "r":
                    self.rerecord_requested = True
                elif hasattr(key, "char") and key.char == "t" and not self._toggle_down:
                    self.is_intervention = not self.is_intervention
                    self._toggle_down = True
                elif key == keyboard.Key.esc:
                    self.stop_requested = True
            except AttributeError:
                pass

        def on_release(self, key) -> None:
            try:
                if hasattr(key, "char") and key.char == self.success_key:
                    self.is_success_pressed = False
                elif hasattr(key, "char") and key.char == "t":
                    self._toggle_down = False
            except AttributeError:
                pass
else:
    class KeyboardListener:
        def __init__(self, success_key: str = "s", stop_key: str = "esc") -> None:
            self.success_key = success_key
            self.stop_key = stop_key
            self.is_success_pressed = False
            self.stop_requested = False
            self.is_intervention = True
            self.rerecord_requested = False
            self._toggle_down = False
            self.running = True
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

        def _run(self) -> None:
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                while self.running:
                    if select.select([sys.stdin], [], [], 0.1)[0]:
                        ch = sys.stdin.read(1)
                        if ch == self.success_key:
                            self.is_success_pressed = True
                        elif ch == "r":
                            self.rerecord_requested = True
                        elif ch == "t" and not self._toggle_down:
                            self.is_intervention = not self.is_intervention
                            self._toggle_down = True
                        elif ch == "\x1b":
                            self.stop_requested = True
                    else:
                        self.is_success_pressed = False
                        self._toggle_down = False
            except Exception:
                pass
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

# LeRobot Imports
from lerobot.robots import bi_so_follower
from lerobot.teleoperators import bi_so_leader
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.configs import parser
from lerobot.utils.utils import init_logging
from lerobot.utils.robot_utils import precise_sleep
import lerobot.cameras.opencv.configuration_opencv 

from lerobot.processor import DataProcessorPipeline, TransitionKey, create_transition
from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.processor import InfoProcessorStep
from lerobot.rl.gym_manipulator import GymManipulatorConfig, make_robot_env, make_processors
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.constants import ACTION, DONE, HF_LEROBOT_HOME, REWARD
from lerobot.motors.feetech.feetech import FeetechMotorsBus, NameOrID, Value

def _get_half_turn_homings_patched(self, positions: dict[NameOrID, Value]) -> dict[NameOrID, Value]:
    """Patched version to clamp offsets to 11-bit signed range."""
    half_turn_homings = {}
    for motor, pos in positions.items():
        model = self._get_motor_model(motor)
        max_res = self.model_resolution_table[model] - 1
        offset = pos - int(max_res / 2)
        if abs(offset) > 2047:
            logging.warning(f"[PATCH] Offset {offset} for motor {motor} exceeds limit 2047. Clamping.")
            offset = max(-2047, min(2047, offset))
        half_turn_homings[motor] = offset
    return half_turn_homings

FeetechMotorsBus._get_half_turn_homings = _get_half_turn_homings_patched
print("[INFO] Applied hotfix for FeetechMotorsBus._get_half_turn_homings")

# Monkeypatch record_ranges_of_motion
def _record_ranges_of_motion_patched(self, motors: NameOrID | list[NameOrID] | None = None, display_values: bool = True):
    from lerobot.utils.utils import enter_pressed, move_cursor_up
    import time
    
    if motors is None: motors = list(self.motors)
    elif isinstance(motors, (str, int)): motors = [motors]
    
    range_mins = {motor: float("inf") for motor in motors}
    range_maxes = {motor: float("-inf") for motor in motors}

    def print_table():
        if not display_values: return
        print(f"{'NAME':<15} | {'MIN':>6} | {'POS':>6} | {'MAX':>6}")
        for motor in motors:
            curr = current_pos.get(motor, 0)
            mn, mx = range_mins.get(motor, 0), range_maxes.get(motor, 0)
            mn_str = f"{mn:6d}" if mn != float("inf") else "  ----"
            mx_str = f"{mx:6d}" if mx != float("-inf") else "  ----"
            print(f"{motor:<15} | {mn_str} | {curr:6d} | {mx_str}")

    current_pos = self.sync_read("Present_Position", motors, normalize=False)
    lines_printed = 0
    while not enter_pressed():
        current_pos = self.sync_read("Present_Position", motors, normalize=False)
        for motor, pos in current_pos.items():
            if pos < range_mins[motor]: range_mins[motor] = pos
            if pos > range_maxes[motor]: range_maxes[motor] = pos
            
        if display_values:
            if lines_printed > 0: move_cursor_up(lines_printed)
            print_table()
            lines_printed = len(motors) + 1
        time.sleep(0.02)

    for motor in motors:
        if range_mins[motor] == range_maxes[motor]:
            logging.warning(f"[PATCH] Motor {motor} static. Expanding range +/- 1.")
            range_mins[motor] -= 1
            range_maxes[motor] += 1
            
    return range_mins, range_maxes

try:
    from lerobot.motors.motors_bus import SerialMotorsBus as _AnyMotorsBus
except ImportError:
    from lerobot.motors.motors_bus import MotorsBus as _AnyMotorsBus
_AnyMotorsBus.record_ranges_of_motion = _record_ranges_of_motion_patched
print("[INFO] Applied hotfix for MotorsBus.record_ranges_of_motion")

import os
import shutil

init_logging()
logger = logging.getLogger(__name__)


class TeleopJointSignWrapper:
    def __init__(self, teleop_device, sign_overrides: dict[str, float]) -> None:
        self._teleop = teleop_device
        self._sign_overrides = sign_overrides

    def __getattr__(self, name: str):
        return getattr(self._teleop, name)

    def get_action(self):
        action = self._teleop.get_action()
        if not isinstance(action, dict):
            return action
        for key, sign in self._sign_overrides.items():
            if key not in action:
                continue
            try:
                action[key] = float(action[key]) * float(sign)
            except Exception:
                continue
        return action

@dataclass
class KeyboardRewardEventsAsInfoStep(InfoProcessorStep):
    listener: Any

    def info(self, info: dict) -> dict:
        new_info = dict(info)
        new_info[TeleopEvents.IS_INTERVENTION] = bool(getattr(self.listener, "is_intervention", True))
        if getattr(self.listener, "is_success_pressed", False):
            new_info[TeleopEvents.SUCCESS] = True
        if getattr(self.listener, "rerecord_requested", False):
            new_info[TeleopEvents.RERECORD_EPISODE] = True
            new_info[TeleopEvents.TERMINATE_EPISODE] = True
            self.listener.rerecord_requested = False
        if getattr(self.listener, "stop_requested", False):
            new_info[TeleopEvents.TERMINATE_EPISODE] = True
        return new_info

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def step_env_and_process_transition_with_raw_joints(
    env,
    transition,
    action: torch.Tensor,
    env_processor: DataProcessorPipeline,
    action_processor: DataProcessorPipeline,
) -> Any:
    transition[TransitionKey.ACTION] = action
    raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else {}
    transition[TransitionKey.OBSERVATION] = raw_joints
    processed_action_transition = action_processor(transition)
    processed_action = processed_action_transition[TransitionKey.ACTION]

    obs, reward, terminated, truncated, info = env.step(processed_action)

    reward = reward + processed_action_transition[TransitionKey.REWARD]
    terminated = terminated or processed_action_transition[TransitionKey.DONE]
    truncated = truncated or processed_action_transition[TransitionKey.TRUNCATED]
    complementary_data = processed_action_transition[TransitionKey.COMPLEMENTARY_DATA].copy()
    complementary_data.setdefault("raw_joint_positions", raw_joints)
    new_info = processed_action_transition[TransitionKey.INFO].copy()
    new_info.update(info)

    new_transition = create_transition(
        observation=obs,
        action=processed_action,
        reward=reward,
        done=terminated,
        truncated=truncated,
        info=new_info,
        complementary_data=complementary_data,
    )
    new_transition = env_processor(new_transition)
    return new_transition


def collect_reward_dataset_hilserl(cfg: GymManipulatorConfig) -> None:
    env, teleop_device = make_robot_env(cfg.env)
    joint_sign_overrides = {
        "left_wrist_roll.pos": -1.0,
        "right_wrist_flex.pos": -1.0,
    }
    if teleop_device is not None and joint_sign_overrides:
        teleop_device = TeleopJointSignWrapper(teleop_device, joint_sign_overrides)

    auto_calibrate = True
    auto_bounds = True
    auto_bounds_time_s = 20.0
    auto_bounds_margin = 0.005
    auto_bounds_use_intersection = False
    bounds_file = (Path(cfg.dataset.root).resolve() if cfg.dataset.root is not None else Path.cwd()) / "ee_bounds.json"

    def _prompt_calibration() -> bool:
        if not auto_calibrate:
            return False
        try:
            user_input = input("是否进行主从臂校准？回车=开始，输入 n 跳过：").strip().lower()
            return user_input != "n"
        except Exception:
            return True

    def _log_calibration_paths() -> None:
        try:
            if hasattr(env, "robot"):
                la = getattr(env.robot, "left_arm", None)
                ra = getattr(env.robot, "right_arm", None)
                if la is not None and hasattr(la, "calibration_fpath"):
                    logger.info(f"从臂 左校准文件: {la.calibration_fpath}")
                if ra is not None and hasattr(ra, "calibration_fpath"):
                    logger.info(f"从臂 右校准文件: {ra.calibration_fpath}")
        except Exception:
            pass
        try:
            if teleop_device is not None:
                la = getattr(teleop_device, "left_arm", None)
                ra = getattr(teleop_device, "right_arm", None)
                if la is not None and hasattr(la, "calibration_fpath"):
                    logger.info(f"主臂 左校准文件: {la.calibration_fpath}")
                if ra is not None and hasattr(ra, "calibration_fpath"):
                    logger.info(f"主臂 右校准文件: {ra.calibration_fpath}")
        except Exception:
            pass

    def _calibrate_bimanual() -> None:
        _log_calibration_paths()
        try:
            if hasattr(env, "robot"):
                la = getattr(env.robot, "left_arm", None)
                ra = getattr(env.robot, "right_arm", None)
                if la is not None:
                    logger.info("开始从臂 左校准（有文件则回车直接加载，无则进入校准）")
                    la.calibrate()
                if ra is not None:
                    logger.info("开始从臂 右校准（有文件则回车直接加载，无则进入校准）")
                    ra.calibrate()
        except Exception as e:
            logger.warning(f"从臂校准异常: {e}")
        try:
            if teleop_device is not None:
                la = getattr(teleop_device, "left_arm", None)
                ra = getattr(teleop_device, "right_arm", None)
                if la is not None:
                    logger.info("开始主臂 左校准（有文件则回车直接加载，无则进入校准）")
                    la.calibrate()
                if ra is not None:
                    logger.info("开始主臂 右校准（有文件则回车直接加载，无则进入校准）")
                    ra.calibrate()
        except Exception as e:
            logger.warning(f"主臂校准异常: {e}")

    def _estimate_bounds_separate(duration_left_s: float = 200.0, duration_right_s: float = 100.0) -> dict[str, list[float]] | None:
        try:
            if teleop_device is None or cfg.env.processor.inverse_kinematics is None:
                return None
            motor_names = env.get_motor_names() if hasattr(env, "get_motor_names") else []
            left_joint_names = [n.removeprefix("left_") for n in motor_names if n.startswith("left_")]
            right_joint_names = [n.removeprefix("right_") for n in motor_names if n.startswith("right_")]
            if not left_joint_names or not right_joint_names:
                return None
            from lerobot.model.kinematics import RobotKinematics
            urdf_path = cfg.env.processor.inverse_kinematics.urdf_path
            target_frame = cfg.env.processor.inverse_kinematics.target_frame_name
            left_solver = RobotKinematics(urdf_path=urdf_path, target_frame_name=target_frame, joint_names=left_joint_names)
            right_solver = RobotKinematics(urdf_path=urdf_path, target_frame_name=target_frame, joint_names=right_joint_names)
            left_min = np.array([np.inf, np.inf, np.inf], dtype=float)
            left_max = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
            right_min = np.array([np.inf, np.inf, np.inf], dtype=float)
            right_max = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
            joint_min = {j: np.inf for j in left_joint_names + right_joint_names}
            joint_max = {j: -np.inf for j in left_joint_names + right_joint_names}
            logger.info(f"左臂边界测算开始（请自由遥操 {int(duration_left_s)} 秒），从臂将跟随主臂")
            last_left_follow_warn = 0.0
            t_end = time.perf_counter() + float(duration_left_s)
            while time.perf_counter() < t_end:
                act = teleop_device.get_action()
                if not isinstance(act, dict):
                    precise_sleep(1.0 / float(cfg.env.fps))
                    continue
                if all(f"left_{n}.pos" in act for n in left_joint_names):
                    left_q = np.array([float(act[f"left_{n}.pos"]) for n in left_joint_names], dtype=float)
                    lt = left_solver.forward_kinematics(left_q)
                    lp = lt[:3, 3]
                    left_min = np.minimum(left_min, lp)
                    left_max = np.maximum(left_max, lp)
                    for j in left_joint_names:
                        v = float(act[f"left_{j}.pos"])
                        joint_min[j] = min(joint_min[j], v)
                        joint_max[j] = max(joint_max[j], v)
                    # 让从臂左臂跟随主臂左臂
                    try:
                        if hasattr(env, "robot"):
                            left_arm = getattr(env.robot, "left_arm", None)
                            if left_arm is None or not getattr(left_arm, "is_connected", True):
                                raise RuntimeError("left_arm not connected")
                            left_arm.send_action({f"{n}.pos": float(act[f"left_{n}.pos"]) for n in left_joint_names})
                    except Exception as e:
                        now = time.perf_counter()
                        if now - last_left_follow_warn > 1.0:
                            logger.warning(f"左臂跟随失败: {type(e).__name__}: {e!r}")
                            last_left_follow_warn = now
                precise_sleep(1.0 / float(cfg.env.fps))
            logger.info(f"右臂边界测算开始（请自由遥操 {int(duration_right_s)} 秒），从臂将跟随主臂")
            last_right_follow_warn = 0.0
            t_end = time.perf_counter() + float(duration_right_s)
            while time.perf_counter() < t_end:
                act = teleop_device.get_action()
                if not isinstance(act, dict):
                    precise_sleep(1.0 / float(cfg.env.fps))
                    continue
                if all(f"right_{n}.pos" in act for n in right_joint_names):
                    right_q = np.array([float(act[f"right_{n}.pos"]) for n in right_joint_names], dtype=float)
                    rt = right_solver.forward_kinematics(right_q)
                    rp = rt[:3, 3]
                    right_min = np.minimum(right_min, rp)
                    right_max = np.maximum(right_max, rp)
                    for j in right_joint_names:
                        v = float(act[f"right_{j}.pos"])
                        joint_min[j] = min(joint_min[j], v)
                        joint_max[j] = max(joint_max[j], v)
                    # 让从臂右臂跟随主臂右臂
                    try:
                        if hasattr(env, "robot"):
                            right_arm = getattr(env.robot, "right_arm", None)
                            if right_arm is None or not getattr(right_arm, "is_connected", True):
                                raise RuntimeError("right_arm not connected")
                            right_arm.send_action({f"{n}.pos": float(act[f"right_{n}.pos"]) for n in right_joint_names})
                    except Exception as e:
                        now = time.perf_counter()
                        if now - last_right_follow_warn > 1.0:
                            logger.warning(f"右臂跟随失败: {type(e).__name__}: {e!r}")
                            last_right_follow_warn = now
                precise_sleep(1.0 / float(cfg.env.fps))
            if not np.isfinite(left_min).all() or not np.isfinite(right_min).all():
                return None
            if auto_bounds_use_intersection:
                ee_min = np.maximum(left_min, right_min)
                ee_max = np.minimum(left_max, right_max)
                if (ee_min > ee_max).any():
                    ee_min = np.minimum(left_min, right_min)
                    ee_max = np.maximum(left_max, right_max)
                    logger.warning("左右臂边界无交集，已退回使用并集")
            else:
                ee_min = np.minimum(left_min, right_min)
                ee_max = np.maximum(left_max, right_max)
            # Apply safety margin to per-arm and union bounds
            left_bounds = {"min": (left_min + auto_bounds_margin).tolist(), "max": (left_max - auto_bounds_margin).tolist()}
            right_bounds = {"min": (right_min + auto_bounds_margin).tolist(), "max": (right_max - auto_bounds_margin).tolist()}
            ee_min = (ee_min + auto_bounds_margin).tolist()
            ee_max = (ee_max - auto_bounds_margin).tolist()
            logger.info(f"左臂 EE 边界: min={left_bounds['min']}, max={left_bounds['max']}")
            logger.info(f"右臂 EE 边界: min={right_bounds['min']}, max={right_bounds['max']}")
            logger.info(f"自动估计最终 EE 边界(并集/交集): min={ee_min}, max={ee_max}")
            # Persist per-arm bounds to config so下游使用各自的边界
            try:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_left = left_bounds
                cfg.env.processor.inverse_kinematics.end_effector_bounds_right = right_bounds
            except Exception as e:
                logger.warning(f"写入左右臂边界到配置失败: {e}")
            return {"min": ee_min, "max": ee_max}
        except Exception as e:
            logger.warning(f"自动边界估计失败: {e}")
            return None

    def _save_bounds(bounds: dict[str, Any]) -> None:
        try:
            bounds_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "left": getattr(cfg.env.processor.inverse_kinematics, "end_effector_bounds_left", None),
                "right": getattr(cfg.env.processor.inverse_kinematics, "end_effector_bounds_right", None),
                "union": bounds,
            }
            with open(bounds_file, "w") as f:
                json.dump(payload, f, indent=2)
            logger.info(f"已保存边界到 {bounds_file}")
        except Exception as e:
            logger.warning(f"保存边界失败: {e}")

    def _load_bounds() -> dict[str, Any] | None:
        try:
            if not bounds_file.is_file():
                return None
            with open(bounds_file) as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"加载边界失败: {e}")
            return None

    def _prompt_bounds_mode() -> str:
        if not auto_bounds:
            return "skip"
        cached = _load_bounds()
        if cached is None:
            return "measure"
        try:
            user_input = input(f"检测到已有边界文件 {bounds_file}，回车加载，输入 r 重新测算：").strip().lower()
            return "measure" if user_input == "r" else "load"
        except Exception:
            return "load"

    if _prompt_calibration():
        _calibrate_bimanual()
    bounds_mode = _prompt_bounds_mode()
    if bounds_mode == "load":
        cached = _load_bounds()
        if cached is not None and cfg.env.processor.inverse_kinematics is not None:
            cfg.env.processor.inverse_kinematics.end_effector_bounds = cached.get("union", cached)
            if cached.get("left") is not None:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_left = cached.get("left")
            if cached.get("right") is not None:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_right = cached.get("right")
            logger.info("已加载边界文件")
        else:
            bounds_mode = "measure"
    if bounds_mode == "measure":
        logger.info("准备进行 EE 边界测算（先左臂后右臂）")
        bounds = _estimate_bounds_separate(200.0, 100.0)
        if bounds is not None and cfg.env.processor.inverse_kinematics is not None:
            cfg.env.processor.inverse_kinematics.end_effector_bounds = bounds
            _save_bounds(bounds)

    env_processor, action_processor = make_processors(env, teleop_device, cfg.env, cfg.device)

    listener = KeyboardListener("s", "esc")
    try:
        intervention_idx = next(
            i for i, s in enumerate(action_processor.steps) if s.__class__.__name__ == "InterventionActionProcessorStep"
        )
        action_processor.steps = list(action_processor.steps)
        action_processor.steps.insert(intervention_idx, KeyboardRewardEventsAsInfoStep(listener=listener))
    except StopIteration:
        action_processor.steps = list(action_processor.steps) + [KeyboardRewardEventsAsInfoStep(listener=listener)]

    obs, info = env.reset()
    env_processor.reset()
    action_processor.reset()
    if teleop_device is not None and hasattr(env, "robot"):
        try:
            teleop_action = teleop_device.get_action()
            if isinstance(teleop_action, dict) and any(
                k.startswith("left_") or k.startswith("right_") for k in teleop_action
            ):
                logger.info("初始化同步: 从臂跟随主臂到同一初始位置")
                sync_deadline = time.perf_counter() + 2.5
                max_err = None
                while time.perf_counter() < sync_deadline:
                    env.robot.send_action(teleop_action)
                    precise_sleep(1.0 / float(cfg.env.fps))
                    obs_sync = env.robot.get_observation()
                    diffs = []
                    for k, v in teleop_action.items():
                        if not k.endswith(".pos") or k not in obs_sync:
                            continue
                        lv = float(v.item() if hasattr(v, "item") else v)
                        ov = float(obs_sync[k].item() if hasattr(obs_sync[k], "item") else obs_sync[k])
                        diffs.append(abs(lv - ov))
                    if diffs:
                        max_err = max(diffs)
                        if max_err < 2.0:
                            break
                if max_err is not None:
                    logger.info(f"初始化同步完成, 最大关节差值: {max_err:.2f}")
                else:
                    logger.info("初始化同步完成")
                if hasattr(env, "_get_observation"):
                    obs = env._get_observation()
                else:
                    obs = env.robot.get_observation()
                info = {}
                env_processor.reset()
                action_processor.reset()
                if hasattr(listener, "is_intervention"):
                    listener.is_intervention = True
                logger.info("初始化后已进入跟随模式，按 T 键切换暂停/继续")
        except Exception as e:
            logger.warning(f"初始化同步失败: {e}")

    complementary_data = {}
    if hasattr(env, "get_raw_joint_positions"):
        complementary_data["raw_joint_positions"] = env.get_raw_joint_positions()
    transition = create_transition(observation=obs, info=info, complementary_data=complementary_data)
    transition = env_processor(transition)

    use_gripper = cfg.env.processor.gripper.use_gripper if cfg.env.processor.gripper is not None else True
    motor_names = env.get_motor_names() if hasattr(env, "get_motor_names") else None
    is_bimanual = bool(motor_names) and any(n.startswith("left_") for n in (motor_names or []))
    if cfg.env.processor.inverse_kinematics is not None:
        if is_bimanual:
            if use_gripper:
                action_features = {
                    "dtype": "float32",
                    "shape": (14,),
                    "names": [
                        "left_delta_x",
                        "left_delta_y",
                        "left_delta_z",
                        "left_delta_rx",
                        "left_delta_ry",
                        "left_delta_rz",
                        "left_gripper",
                        "right_delta_x",
                        "right_delta_y",
                        "right_delta_z",
                        "right_delta_rx",
                        "right_delta_ry",
                        "right_delta_rz",
                        "right_gripper",
                    ],
                }
            else:
                action_features = {
                    "dtype": "float32",
                    "shape": (12,),
                    "names": [
                        "left_delta_x",
                        "left_delta_y",
                        "left_delta_z",
                        "left_delta_rx",
                        "left_delta_ry",
                        "left_delta_rz",
                        "right_delta_x",
                        "right_delta_y",
                        "right_delta_z",
                        "right_delta_rx",
                        "right_delta_ry",
                        "right_delta_rz",
                    ],
                }
        else:
            action_features = {
                "dtype": "float32",
                "shape": (4,) if use_gripper else (3,),
                "names": ["delta_x", "delta_y", "delta_z", "gripper"] if use_gripper else ["delta_x", "delta_y", "delta_z"],
            }
    else:
        action_features_raw = teleop_device.action_features if teleop_device is not None else None
        if (
            motor_names is not None
            and action_features_raw is not None
            and isinstance(action_features_raw, dict)
            and len(action_features_raw) > 0
            and isinstance(next(iter(action_features_raw.values())), type)
        ):
            action_features = {
                "dtype": "float32",
                "shape": (len(motor_names),),
                "names": [f"{n}.pos" for n in motor_names],
            }
        else:
            action_features = action_features_raw if action_features_raw is not None else {"dtype": "float32", "shape": (3,)}
    action_dim = int(action_features.get("shape", (3,))[0])

    features: dict[str, Any] = {
        ACTION: action_features,
        REWARD: {"dtype": "float32", "shape": (1,), "names": None},
        DONE: {"dtype": "bool", "shape": (1,), "names": None},
    }
    if use_gripper:
        features["complementary_info.discrete_penalty"] = {
            "dtype": "float32",
            "shape": (1,),
            "names": ["discrete_penalty"],
        }

    for key, value in transition[TransitionKey.OBSERVATION].items():
        if not isinstance(value, torch.Tensor):
            continue
        if "image" in key:
            features[key] = {
                "dtype": "video",
                "shape": value.squeeze(0).shape,
                "names": ["channels", "height", "width"],
            }
        else:
            features[key] = {
                "dtype": "float32",
                "shape": value.squeeze(0).shape,
                "names": None,
            }

    base_root = Path(cfg.dataset.root) if cfg.dataset.root is not None else HF_LEROBOT_HOME
    safe_repo_dir = cfg.dataset.repo_id.replace("/", "__")
    dataset_root = (base_root / safe_repo_dir).resolve()
    if dataset_root.exists():
        dataset_root = (base_root / f"{safe_repo_dir}_{time.strftime('%Y%m%d_%H%M%S')}").resolve()

    robot_type = None
    if cfg.env.robot is not None and hasattr(cfg.env.robot, "type"):
        robot_type = cfg.env.robot.type

    dataset = LeRobotDataset.create(
        repo_id=cfg.dataset.repo_id,
        fps=cfg.env.fps,
        root=str(dataset_root),
        robot_type=robot_type,
        features=features,
        use_videos=True,
    )

    logger.info(f"Dataset root: {dataset_root}")
    logger.info(f"Recording: episodes={cfg.dataset.num_episodes_to_record}, fps={cfg.env.fps}, action_dim={action_dim}")
    logger.info("Keys: T toggle intervention | S hold success | R rerecord | ESC stop")

    dt = 1.0 / cfg.env.fps
    stop_all = False

    try:
        with VideoEncodingManager(dataset):
            episode_idx = 0
            while episode_idx < cfg.dataset.num_episodes_to_record and not stop_all:
                logger.info(f"=== Episode {episode_idx + 1}/{cfg.dataset.num_episodes_to_record} START ===")
                terminated = False
                truncated = False
                last_intervention = bool(getattr(listener, "is_intervention", True))
                last_success = bool(getattr(listener, "is_success_pressed", False))
                last_warn_time = 0.0
                last_gripper_log_time = 0.0
                while not (terminated or truncated):
                    step_start_time = time.perf_counter()

                    if cfg.env.processor.inverse_kinematics is not None:
                        neutral_action = torch.zeros((action_dim,), dtype=torch.float32)
                    else:
                        if motor_names is not None and hasattr(env, "get_raw_joint_positions"):
                            raw_joints = env.get_raw_joint_positions() or {}
                            neutral_action = torch.tensor(
                                [raw_joints.get(f"{n}.pos", 0.0) for n in motor_names], dtype=torch.float32
                            )
                        else:
                            neutral_action = torch.zeros((action_dim,), dtype=torch.float32)
                    transition = step_env_and_process_transition_with_raw_joints(
                        env=env,
                        transition=transition,
                        action=neutral_action,
                        env_processor=env_processor,
                        action_processor=action_processor,
                    )

                    terminated = bool(transition.get(TransitionKey.DONE, False))
                    truncated = bool(transition.get(TransitionKey.TRUNCATED, False))
                    now_intervention = bool(getattr(listener, "is_intervention", True))
                    if now_intervention != last_intervention:
                        logger.info(f"人工介入状态切换: {now_intervention}")
                        last_intervention = now_intervention
                    now_success = bool(getattr(listener, "is_success_pressed", False))
                    if now_success and not last_success:
                        logger.info("成功标注触发")
                    last_success = now_success

                    comp = transition.get(TransitionKey.COMPLEMENTARY_DATA, {})
                    if comp.get("teleop_delta_clipped", False):
                        now = time.perf_counter()
                        if now - last_warn_time > 2.0:
                            logger.warning(
                                f"遥操位移/旋转被裁剪 (max_abs={comp.get('teleop_delta_max_abs', None)}). "
                                "如从臂跟不上，请增大 end_effector_step_sizes 或放慢动作。"
                            )
                            last_warn_time = now

                    now = time.perf_counter()
                    if now - last_gripper_log_time > 0.5:
                        obs = transition.get(TransitionKey.OBSERVATION, {})
                        raw_teleop = comp.get("teleop_action_raw", {})
                        left_leader = raw_teleop.get("left_gripper.pos")
                        right_leader = raw_teleop.get("right_gripper.pos")
                        left_follower = obs.get("left_gripper.pos")
                        right_follower = obs.get("right_gripper.pos")
                        teleop_tensor = comp.get("teleop_action")
                        if left_leader is not None and right_leader is not None:
                            l_lead = float(left_leader.item() if hasattr(left_leader, "item") else left_leader)
                            r_lead = float(right_leader.item() if hasattr(right_leader, "item") else right_leader)
                            l_fol = float(left_follower.item() if hasattr(left_follower, "item") else left_follower) if left_follower is not None else None
                            r_fol = float(right_follower.item() if hasattr(right_follower, "item") else right_follower) if right_follower is not None else None
                            if l_fol is not None and r_fol is not None:
                                logger.info(
                                    f"夹爪 左/右 主臂/从臂: L {l_lead:.2f}/{l_fol:.2f} | "
                                    f"R {r_lead:.2f}/{r_fol:.2f}"
                                )
                                logger.info("说明: 主臂=遥操读数, 从臂=机器人观测(单位为夹爪位置标定值)")
                                l_cmd = comp.get("left_gripper_cmd")
                                r_cmd = comp.get("right_gripper_cmd")
                                l_d = comp.get("left_gripper_delta")
                                r_d = comp.get("right_gripper_delta")
                                if l_cmd is not None and r_cmd is not None:
                                    logger.info(
                                        f"夹爪变化量/指令: L Δ{float(l_d):.2f} cmd {float(l_cmd):.3f} | "
                                        f"R Δ{float(r_d):.2f} cmd {float(r_cmd):.3f}"
                                    )
                            if isinstance(teleop_tensor, torch.Tensor) and teleop_tensor.numel() >= 14:
                                logger.info(
                                    f"夹爪指令(归一化) L:{float(teleop_tensor[6]):.3f} "
                                    f"R:{float(teleop_tensor[13]):.3f}"
                                )
                                logger.info("说明: 夹爪指令为主臂夹爪变化量/步长后的归一化速度, 正开负合")
                                logger.info(
                                    f"旋转指令(归一化) L[{float(teleop_tensor[3]):.3f}, {float(teleop_tensor[4]):.3f}, {float(teleop_tensor[5]):.3f}] "
                                    f"R[{float(teleop_tensor[10]):.3f}, {float(teleop_tensor[11]):.3f}, {float(teleop_tensor[12]):.3f}]"
                                )
                                logger.info("说明: 旋转指令为主臂姿态变化(rotvec)/步长后的归一化值, 对应 rx/ry/rz")
                                try:
                                    obs_now = env.robot.get_observation()
                                    l_wr_fol = obs_now.get("left_wrist_roll.pos", None)
                                    r_wr_fol = obs_now.get("right_wrist_roll.pos", None)
                                    teleop_raw = comp.get("teleop_action_raw", {})
                                    l_wr_lead = teleop_raw.get("left_wrist_roll.pos", None)
                                    r_wr_lead = teleop_raw.get("right_wrist_roll.pos", None)
                                    if l_wr_lead is not None and l_wr_fol is not None and r_wr_lead is not None and r_wr_fol is not None:
                                        logger.info(
                                            f"腕旋关节 左/右 主臂/从臂: L {float(l_wr_lead):.2f}/{float(l_wr_fol):.2f} | "
                                            f"R {float(r_wr_lead):.2f}/{float(r_wr_fol):.2f}"
                                        )
                                        logger.info("说明: wrist_roll 为夹爪旋转关节的读数（主臂遥操 vs 从臂观测）")
                                except Exception as e:
                                    logger.debug(f"腕旋关节日志失败: {e}")
                        last_gripper_log_time = now

                    observations = {
                        k: v.squeeze(0).cpu()
                        for k, v in transition[TransitionKey.OBSERVATION].items()
                        if isinstance(v, torch.Tensor)
                    }
                    action_to_record = transition[TransitionKey.COMPLEMENTARY_DATA].get(
                        "teleop_action", transition[TransitionKey.ACTION]
                    )
                    frame = {
                        **observations,
                        ACTION: action_to_record.cpu() if isinstance(action_to_record, torch.Tensor) else action_to_record,
                        REWARD: np.array([transition[TransitionKey.REWARD]], dtype=np.float32),
                        DONE: np.array([terminated or truncated], dtype=bool),
                    }
                    if cfg.dataset.task:
                        frame["task"] = cfg.dataset.task
                    if use_gripper:
                        discrete_penalty = transition[TransitionKey.COMPLEMENTARY_DATA].get("discrete_penalty", 0.0)
                        frame["complementary_info.discrete_penalty"] = np.array([discrete_penalty], dtype=np.float32)

                    dataset.add_frame(frame)

                    if getattr(listener, "stop_requested", False):
                        stop_all = True
                        terminated = True
                        break

                    precise_sleep(max(dt - (time.perf_counter() - step_start_time), 0.0))

                if transition[TransitionKey.INFO].get(TeleopEvents.RERECORD_EPISODE, False):
                    dataset.clear_episode_buffer()
                    logger.info("当前回合重采：缓存已清空（未保存）。")
                    if hasattr(listener, "rerecord_requested"):
                        listener.rerecord_requested = False
                else:
                    dataset.save_episode()
                    episode_idx += 1
                    logger.info("当前回合已保存。")
                    if hasattr(listener, "rerecord_requested"):
                        listener.rerecord_requested = False

                if stop_all:
                    break

                obs, info = env.reset()
                env_processor.reset()
                action_processor.reset()
                complementary_data = {}
                if hasattr(env, "get_raw_joint_positions"):
                    complementary_data["raw_joint_positions"] = env.get_raw_joint_positions()
                transition = create_transition(observation=obs, info=info, complementary_data=complementary_data)
                transition = env_processor(transition)

    finally:
        try:
            dataset.finalize()
        except Exception:
            pass
        try:
            if cfg.dataset.push_to_hub:
                dataset.push_to_hub()
        except Exception as e:
            logger.warning(f"Dataset push_to_hub failed: {e}")
        try:
            if hasattr(env, "close"):
                env.close()
        except Exception:
            pass
        try:
            if teleop_device is not None and getattr(teleop_device, "is_connected", False):
                teleop_device.disconnect()
        except Exception:
            pass


@parser.wrap()
def hilserl_main(cfg: GymManipulatorConfig) -> None:
    if cfg.mode == "replay":
        from lerobot.rl.gym_manipulator import replay_trajectory

        env, teleop_device = make_robot_env(cfg.env)
        _, action_processor = make_processors(env, teleop_device, cfg.env, cfg.device)
        replay_trajectory(env, action_processor, cfg)
        return
    if cfg.env.processor.reset is not None:
        cfg.env.processor.reset.terminate_on_success = False
    collect_reward_dataset_hilserl(cfg) #这个cfg实际上不是当前脚本里写的，而是在单独的配置json里面


if __name__ == "__main__":
    hilserl_main()
