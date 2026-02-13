import logging
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from queue import Queue

import numpy as np
import torch

try:
    from pynput import keyboard
    PYNPUT_AVAILABLE = True
except Exception:
    keyboard = None
    PYNPUT_AVAILABLE = False

import lerobot.cameras.opencv.configuration_opencv
from lerobot.configs import parser
from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.motors.feetech.feetech import FeetechMotorsBus, NameOrID, Value
from lerobot.motors.motors_bus import MotorsBus as _AnyMotorsBus
from lerobot.processor import (
    DataProcessorPipeline,
    TransitionKey,
    create_transition,
)
from lerobot.processor.converters import identity_transition
from lerobot.processor.hil_processor import TeleopEvents
from lerobot.rl.gym_manipulator import GymManipulatorConfig, make_robot_env, make_processors
from lerobot.utils.constants import ACTION, DONE, HF_LEROBOT_HOME, REWARD
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEReferenceAndDelta,
    EEBoundsAndSafety,
    GripperVelocityToJoint,
    InverseKinematicsRLStep,
)
from lerobot.processor.bimanual_ee_ik_processor import (
    MapBimanualDeltaActionToRobotActionStep,
    PrefixedEEReferenceAndDelta,
    PrefixedEEBoundsAndSafety,
    PrefixedGripperVelocityToJoint,
    PrefixedInverseKinematicsRLStep,
)
from lerobot.processor.delta_action_processor import MapDeltaActionToRobotActionStep
from lerobot.processor.policy_robot_bridge import RobotActionToPolicyActionProcessorStep
from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import InfoProcessorStep

logger = logging.getLogger(__name__)


class _ArmSwitchListenerBase(Protocol):
    control_arm: str


class _KeyboardListenerBase(Protocol):
    is_success_pressed: bool
    stop_requested: bool
    is_intervention: bool
    rerecord_requested: bool
    quit_episode_requested: bool
    def __init__(self, success_key: str = "s", stop_key: str = "esc") -> None: ...


import sys
import select
import termios
import tty
import threading


class ArmSwitchListenerPynput(_ArmSwitchListenerBase):
    def __init__(self) -> None:
        self.control_arm = "left"
        self.listener = keyboard.Listener(on_press=self.on_press)
        self.listener.start()

    def on_press(self, key) -> None:
        try:
            if hasattr(key, "char") and key.char == "1":
                self.control_arm = "left"
            elif hasattr(key, "char") and key.char == "2":
                self.control_arm = "right"
            elif hasattr(key, "char") and key.char == "3":
                self.control_arm = "both"
        except AttributeError:
            pass


class KeyboardListenerPynput(_KeyboardListenerBase):
    def __init__(self, success_key: str = "s", stop_key: str = "esc") -> None:
        self.success_key = success_key
        self.stop_key = stop_key
        self.is_success_pressed = False
        self.stop_requested = False
        self.is_intervention = False
        self.rerecord_requested = False
        self.quit_episode_requested = False
        self.current_pressed: dict[Any, bool] = {}
        self._movement_keys = [
            keyboard.Key.up,
            keyboard.Key.down,
            keyboard.Key.left,
            keyboard.Key.right,
            keyboard.Key.shift,
            keyboard.Key.shift_r,
            keyboard.Key.ctrl_r,
            keyboard.Key.ctrl_l,
        ]
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.start()

    def _update_intervention(self) -> None:
        self.is_intervention = any(self.current_pressed.get(k, False) for k in self._movement_keys)

    def on_press(self, key) -> None:
        try:
            if key in self._movement_keys:
                self.current_pressed[key] = True
                self._update_intervention()
                return
            if key == keyboard.Key.esc:
                self.stop_requested = True
                return
            if hasattr(key, "char") and key.char is not None:
                if key.char == self.success_key:
                    self.is_success_pressed = True
                elif key.char == "r":
                    self.rerecord_requested = True
                elif key.char == "q":
                    self.quit_episode_requested = True
        except AttributeError:
            pass

    def on_release(self, key) -> None:
        try:
            if key in self._movement_keys:
                self.current_pressed[key] = False
                self._update_intervention()
                return
            if hasattr(key, "char") and key.char == self.success_key:
                self.is_success_pressed = False
        except AttributeError:
            pass


class ArmSwitchListenerStdin(_ArmSwitchListenerBase):
    def __init__(self) -> None:
        self.control_arm = "left"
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
                    if ch == "1":
                        self.control_arm = "left"
                    elif ch == "2":
                        self.control_arm = "right"
                    elif ch == "3":
                        self.control_arm = "both"
        except Exception:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


class KeyboardListenerStdin(_KeyboardListenerBase):
    def __init__(self, success_key: str = "s", stop_key: str = "esc") -> None:
        self.success_key = success_key
        self.stop_key = stop_key
        self.is_success_pressed = False
        self.stop_requested = False
        self.is_intervention = False
        self.rerecord_requested = False
        self.quit_episode_requested = False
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
                        self.is_intervention = True
                    elif ch == "r":
                        self.rerecord_requested = True
                        self.is_intervention = True
                    elif ch == "q":
                        self.quit_episode_requested = True
                        self.is_intervention = True
                    elif ch == "\x1b":
                        self.stop_requested = True
                else:
                    self.is_success_pressed = False
                    self.is_intervention = False
        except Exception:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


ArmSwitchListener: type[Any] = (
    ArmSwitchListenerPynput if PYNPUT_AVAILABLE else ArmSwitchListenerStdin
)
KeyboardListener: type[Any] = (
    KeyboardListenerPynput if PYNPUT_AVAILABLE else KeyboardListenerStdin
)


def _get_teleop_events(teleop_device) -> dict[str, Any]:
    try:
        return teleop_device.get_teleop_events()
    except Exception:
        return {
            TeleopEvents.IS_INTERVENTION: False,
            TeleopEvents.TERMINATE_EPISODE: False,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }


def _get_half_turn_homings_patched(self, positions: dict[NameOrID, Value]) -> dict[NameOrID, Value]:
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


def _record_ranges_of_motion_patched(self, motors: NameOrID | list[NameOrID] | None = None, display_values: bool = True):
    from lerobot.utils.utils import enter_pressed, move_cursor_up
    if motors is None:
        motors = list(self.motors)
    elif isinstance(motors, (str, int)):
        motors = [motors]
    range_mins = {m: 1e9 for m in motors}
    range_maxes = {m: -1e9 for m in motors}

    def print_table():
        print(f"{'NAME':<15} | {'MIN':>6} | {'POS':>6} | {'MAX':>6}")
        for motor in motors:
            curr = current_pos[motor]
            mn = range_mins[motor]
            mx = range_maxes[motor]
            mn_str = f"{mn:6d}" if mn != 1e9 else "  None"
            mx_str = f"{mx:6d}" if mx != -1e9 else "  None"
            print(f"{motor:<15} | {mn_str} | {curr:6d} | {mx_str}")

    current_pos = self.sync_read("Present_Position", motors, normalize=False)
    lines_printed = 0
    while not enter_pressed():
        current_pos = self.sync_read("Present_Position", motors, normalize=False)
        for motor, pos in current_pos.items():
            if pos < range_mins[motor]:
                range_mins[motor] = pos
            if pos > range_maxes[motor]:
                range_maxes[motor] = pos
        if display_values:
            if lines_printed > 0:
                move_cursor_up(lines_printed)
            print_table()
            lines_printed = len(motors) + 1
        time.sleep(0.02)

    for motor in motors:
        if range_mins[motor] == range_maxes[motor]:
            logging.warning(f"[PATCH] Motor {motor} static. Expanding range +/- 1.")
            range_mins[motor] -= 1
            range_maxes[motor] += 1
    return range_mins, range_maxes


FeetechMotorsBus._get_half_turn_homings = _get_half_turn_homings_patched
_AnyMotorsBus.record_ranges_of_motion = _record_ranges_of_motion_patched


def step_env_and_process_transition_with_raw_joints(
    env,
    transition,
    action,
    env_processor: DataProcessorPipeline,
    action_processor: DataProcessorPipeline,
):
    transition[TransitionKey.ACTION] = action
    raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else {}
    transition[TransitionKey.OBSERVATION] = raw_joints
    processed_action_transition = action_processor(transition)
    processed_action = processed_action_transition[TransitionKey.ACTION]

    obs, reward, terminated, truncated, info = env.step(processed_action)

    reward = reward + processed_action_transition.get(TransitionKey.REWARD, 0.0)
    terminated = terminated or bool(processed_action_transition.get(TransitionKey.DONE, False))
    truncated = truncated or bool(processed_action_transition.get(TransitionKey.TRUNCATED, False))
    complementary_data = processed_action_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}).copy()
    complementary_data.setdefault("raw_joint_positions", raw_joints)
    new_info = processed_action_transition.get(TransitionKey.INFO, {}).copy()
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


def _build_keyboard_action_processor(env, cfg: GymManipulatorConfig) -> DataProcessorPipeline:
    motor_names = env.get_motor_names() if hasattr(env, "get_motor_names") else []
    is_bimanual = bool(motor_names) and any(n.startswith("left_") for n in motor_names)
    use_gripper = cfg.env.processor.gripper.use_gripper if cfg.env.processor.gripper is not None else True

    if cfg.env.processor.inverse_kinematics is None:
        steps = [RobotActionToPolicyActionProcessorStep(motor_names=motor_names)]
        return DataProcessorPipeline(steps=steps, to_transition=identity_transition, to_output=identity_transition)

    if not is_bimanual:
        kinematics_solver = RobotKinematics(
            urdf_path=cfg.env.processor.inverse_kinematics.urdf_path,
            target_frame_name=cfg.env.processor.inverse_kinematics.target_frame_name,
            joint_names=motor_names,
        )
        steps = [
            MapDeltaActionToRobotActionStep(),
            EEReferenceAndDelta(
                kinematics=kinematics_solver,
                end_effector_step_sizes=cfg.env.processor.inverse_kinematics.end_effector_step_sizes,
                motor_names=motor_names,
                use_latched_reference=False,
                use_ik_solution=True,
            ),
            EEBoundsAndSafety(end_effector_bounds=cfg.env.processor.inverse_kinematics.end_effector_bounds),
            GripperVelocityToJoint(
                clip_max=cfg.env.processor.max_gripper_pos,
                speed_factor=1.0,
                discrete_gripper=True,
            ),
            InverseKinematicsRLStep(
                kinematics=kinematics_solver, motor_names=motor_names, initial_guess_current_joints=False
            ),
            RobotActionToPolicyActionProcessorStep(motor_names=motor_names),
        ]
        return DataProcessorPipeline(steps=steps, to_transition=identity_transition, to_output=identity_transition)

    left_motors = [n.removeprefix("left_") for n in motor_names if n.startswith("left_")]
    right_motors = [n.removeprefix("right_") for n in motor_names if n.startswith("right_")]
    left_solver = RobotKinematics(
        urdf_path=cfg.env.processor.inverse_kinematics.urdf_path,
        target_frame_name=cfg.env.processor.inverse_kinematics.target_frame_name,
        joint_names=left_motors,
    )
    right_solver = RobotKinematics(
        urdf_path=cfg.env.processor.inverse_kinematics.urdf_path,
        target_frame_name=cfg.env.processor.inverse_kinematics.target_frame_name,
        joint_names=right_motors,
    )
    left_bounds = (
        getattr(cfg.env.processor.inverse_kinematics, "end_effector_bounds_left", None)
        or cfg.env.processor.inverse_kinematics.end_effector_bounds
    )
    right_bounds = (
        getattr(cfg.env.processor.inverse_kinematics, "end_effector_bounds_right", None)
        or cfg.env.processor.inverse_kinematics.end_effector_bounds
    )
    steps = [
        MapBimanualDeltaActionToRobotActionStep(),
        PrefixedEEReferenceAndDelta(
            kinematics=left_solver,
            end_effector_step_sizes=cfg.env.processor.inverse_kinematics.end_effector_step_sizes,
            joint_names=left_motors,
            prefix="left_",
            use_latched_reference=False,
            use_ik_solution=True,
        ),
        PrefixedEEBoundsAndSafety(end_effector_bounds=left_bounds, prefix="left_"),
        PrefixedGripperVelocityToJoint(
            prefix="left_",
            clip_max=cfg.env.processor.max_gripper_pos,
            speed_factor=8.0,
            discrete_gripper=True,
        ),
        PrefixedInverseKinematicsRLStep(
            kinematics=left_solver,
            joint_names=left_motors,
            prefix="left_",
            initial_guess_current_joints=False,
        ),
        PrefixedEEReferenceAndDelta(
            kinematics=right_solver,
            end_effector_step_sizes=cfg.env.processor.inverse_kinematics.end_effector_step_sizes,
            joint_names=right_motors,
            prefix="right_",
            use_latched_reference=False,
            use_ik_solution=True,
        ),
        PrefixedEEBoundsAndSafety(end_effector_bounds=right_bounds, prefix="right_"),
        PrefixedGripperVelocityToJoint(
            prefix="right_",
            clip_max=cfg.env.processor.max_gripper_pos,
            speed_factor=8.0,
            discrete_gripper=True,
        ),
        PrefixedInverseKinematicsRLStep(
            kinematics=right_solver,
            joint_names=right_motors,
            prefix="right_",
            initial_guess_current_joints=False,
        ),
        RobotActionToPolicyActionProcessorStep(motor_names=motor_names),
    ]
    return DataProcessorPipeline(steps=steps, to_transition=identity_transition, to_output=identity_transition)


def _expand_keyboard_action(raw_action: dict[str, float], control_arm: str) -> dict[str, float]:
    delta_x = float(raw_action.get("delta_x", 0.0))
    delta_y = float(raw_action.get("delta_y", 0.0))
    delta_z = float(raw_action.get("delta_z", 0.0))
    delta_rx = float(raw_action.get("delta_rx", 0.0))
    delta_ry = float(raw_action.get("delta_ry", 0.0))
    delta_rz = float(raw_action.get("delta_rz", 0.0))
    gripper = float(raw_action.get("gripper", 1.0))
    left = control_arm == "left"
    both = control_arm == "both"
    return {
        "left_delta_x": delta_x if (left or both) else 0.0,
        "left_delta_y": delta_y if (left or both) else 0.0,
        "left_delta_z": delta_z if (left or both) else 0.0,
        "left_delta_rx": delta_rx if (left or both) else 0.0,
        "left_delta_ry": delta_ry if (left or both) else 0.0,
        "left_delta_rz": delta_rz if (left or both) else 0.0,
        "left_gripper": gripper if (left or both) else 1.0,
        "right_delta_x": delta_x if (not left or both) else 0.0,
        "right_delta_y": delta_y if (not left or both) else 0.0,
        "right_delta_z": delta_z if (not left or both) else 0.0,
        "right_delta_rx": delta_rx if (not left or both) else 0.0,
        "right_delta_ry": delta_ry if (not left or both) else 0.0,
        "right_delta_rz": delta_rz if (not left or both) else 0.0,
        "right_gripper": gripper if (not left or both) else 1.0,
    }


def collect_reward_dataset_keyboard(cfg: GymManipulatorConfig) -> None:
    config_hint = Path(__file__).resolve().parent / "config" / "env_config_bi_so101_rl_ee_ik_keyboard.json"
    if getattr(cfg.env, "teleop", None) is not None and getattr(cfg.env.teleop, "type", None) != "keyboard_ee":
        logger.warning(f"当前 teleop.type={getattr(cfg.env.teleop, 'type', None)}，建议使用 {config_hint}")
    env, teleop_device = make_robot_env(cfg.env)
    if teleop_device is not None and hasattr(teleop_device, "connect"):
        try:
            teleop_device.connect()
        except Exception as e:
            logger.warning(f"键盘遥操连接失败: {e}")

    use_fallback_teleop = False
    if teleop_device is None or not getattr(teleop_device, "is_connected", True):
        use_fallback_teleop = True

        class _NoopListener:
            is_success_pressed = False
            stop_requested = False
            is_intervention = False
            rerecord_requested = False
            quit_episode_requested = False

        class _FallbackKeyboardTeleop:
            def __init__(self) -> None:
                self._queue: Queue[tuple[str, Any]] = Queue()
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
                self._success = False
                self._rerecord = False
                self._quit = False
                self._stop = False
                self.control_arm = "left"

            def connect(self) -> None:
                return None

            @property
            def is_connected(self) -> bool:
                return True

            def _run(self) -> None:
                fd = sys.stdin.fileno()
                old_settings = termios.tcgetattr(fd)
                try:
                    tty.setcbreak(fd)
                    while True:
                        if select.select([sys.stdin], [], [], 0.1)[0]:
                            ch = sys.stdin.read(1)
                            if ch == "\x1b":
                                if select.select([sys.stdin], [], [], 0.01)[0]:
                                    nxt = sys.stdin.read(1)
                                    if nxt == "[" and select.select([sys.stdin], [], [], 0.01)[0]:
                                        code = sys.stdin.read(1)
                                        self._queue.put(("arrow", code))
                                        continue
                                self._queue.put(("esc", None))
                                continue
                            self._queue.put(("char", ch))
                finally:
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

            def get_action(self) -> dict[str, float]:
                delta_x = 0.0
                delta_y = 0.0
                delta_z = 0.0
                delta_rx = 0.0
                delta_ry = 0.0
                delta_rz = 0.0
                gripper = 1.0
                self._success = False
                self._rerecord = False
                self._quit = False
                self._stop = False
                while not self._queue.empty():
                    kind, value = self._queue.get_nowait()
                    if kind == "arrow":
                        if value == "A":
                            delta_y = -1.0
                        elif value == "B":
                            delta_y = 1.0
                        elif value == "D":
                            delta_x = 1.0
                        elif value == "C":
                            delta_x = -1.0
                        continue
                    if kind == "esc":
                        self._stop = True
                        continue
                    if kind == "char":
                        key = str(value).lower()
                        if key == "e":
                            delta_z = 1.0
                        elif key == "c":
                            delta_z = -1.0
                        elif key == "u":
                            delta_rx = 1.0
                        elif key == "o":
                            delta_rx = -1.0
                        elif key == "i":
                            delta_ry = 1.0
                        elif key == "k":
                            delta_ry = -1.0
                        elif key == "j":
                            delta_rz = 1.0
                        elif key == "l":
                            delta_rz = -1.0
                        elif key == "f":
                            gripper = 0.0
                        elif key == "g":
                            gripper = 2.0
                        elif key == "1":
                            self.control_arm = "left"
                        elif key == "2":
                            self.control_arm = "right"
                        elif key == "3":
                            self.control_arm = "both"
                        elif key == "s":
                            self._success = True
                        elif key == "r":
                            self._rerecord = True
                        elif key == "q":
                            self._quit = True
                return {
                    "delta_x": delta_x,
                    "delta_y": delta_y,
                    "delta_z": delta_z,
                    "delta_rx": delta_rx,
                    "delta_ry": delta_ry,
                    "delta_rz": delta_rz,
                    "gripper": gripper,
                }

            def get_teleop_events(self) -> dict[str, Any]:
                is_intervention = False
                return {
                    TeleopEvents.IS_INTERVENTION: is_intervention,
                    TeleopEvents.TERMINATE_EPISODE: self._stop or self._rerecord or self._quit,
                    TeleopEvents.SUCCESS: self._success,
                    TeleopEvents.RERECORD_EPISODE: self._rerecord,
                }

        teleop_device = _FallbackKeyboardTeleop()
        logger.warning(
            "键盘监听进入终端模式: ↑↓←→ 移动 | E/C Z+/Z- | U/O RX+/RX- | I/K RY+/RY- | J/L RZ+/RZ- | "
            "F 夹爪关 | G 夹爪开 | 1/2/3 切臂 | S 成功 | R 重采 | Q 结束回合 | ESC 停止"
        )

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
            user_input = input("是否进行从臂校准？回车=开始，输入 n 跳过：").strip().lower()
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

    def _estimate_bounds_keyboard(duration_left_s: float, duration_right_s: float) -> dict[str, list[float]] | None:
        try:
            if teleop_device is None or cfg.env.processor.inverse_kinematics is None:
                return None
            motor_names = env.get_motor_names() if hasattr(env, "get_motor_names") else []
            is_bimanual = bool(motor_names) and any(n.startswith("left_") for n in motor_names)
            if not motor_names:
                return None
            left_joint_names = [n.removeprefix("left_") for n in motor_names if n.startswith("left_")]
            right_joint_names = [n.removeprefix("right_") for n in motor_names if n.startswith("right_")]
            if is_bimanual and (not left_joint_names or not right_joint_names):
                return None
            urdf_path = cfg.env.processor.inverse_kinematics.urdf_path
            target_frame = cfg.env.processor.inverse_kinematics.target_frame_name
            left_solver = None
            right_solver = None
            if is_bimanual:
                left_solver = RobotKinematics(
                    urdf_path=urdf_path, target_frame_name=target_frame, joint_names=left_joint_names
                )
                right_solver = RobotKinematics(
                    urdf_path=urdf_path, target_frame_name=target_frame, joint_names=right_joint_names
                )

            left_min: Any = np.array([np.inf, np.inf, np.inf], dtype=float)
            left_max: Any = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
            right_min: Any = np.array([np.inf, np.inf, np.inf], dtype=float)
            right_max: Any = np.array([-np.inf, -np.inf, -np.inf], dtype=float)

            original_bounds = cfg.env.processor.inverse_kinematics.end_effector_bounds
            original_left = getattr(cfg.env.processor.inverse_kinematics, "end_effector_bounds_left", None)
            original_right = getattr(cfg.env.processor.inverse_kinematics, "end_effector_bounds_right", None)
            wide_bounds = {"min": [-1e3, -1e3, -1e3], "max": [1e3, 1e3, 1e3]}
            cfg.env.processor.inverse_kinematics.end_effector_bounds = wide_bounds
            if original_left is not None:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_left = wide_bounds
            if original_right is not None:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_right = wide_bounds

            action_processor_tmp = _build_keyboard_action_processor(env, cfg)
            raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None
            if raw_joints is None:
                env.reset()
                raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None

            def _step_with_keyboard(control_arm: str) -> dict[str, float]:
                raw_action = teleop_device.get_action()
                if not isinstance(raw_action, dict):
                    raw_action = {}
                if is_bimanual:
                    current_arm = control_arm
                    if "arm_switch_listener" in locals():
                        current_arm = getattr(arm_switch_listener, "control_arm", control_arm)
                    return _expand_keyboard_action(raw_action, control_arm=current_arm)
                return {
                    "delta_x": float(raw_action.get("delta_x", 0.0)),
                    "delta_y": float(raw_action.get("delta_y", 0.0)),
                    "delta_z": float(raw_action.get("delta_z", 0.0)),
                    "delta_rx": float(raw_action.get("delta_rx", 0.0)),
                    "delta_ry": float(raw_action.get("delta_ry", 0.0)),
                    "delta_rz": float(raw_action.get("delta_rz", 0.0)),
                    "gripper": float(raw_action.get("gripper", 1.0)),
                }

            def _has_keyboard_input(action_dict: dict[str, float]) -> bool:
                for key, value in action_dict.items():
                    if "delta_" in key and abs(float(value)) > 0.0:
                        return True
                    if "gripper" in key and float(value) != 1.0:
                        return True
                return False

            def _maybe_log_hint(last_time: float) -> float:
                now = time.perf_counter()
                if now - last_time > 2.0:
                    if use_fallback_teleop:
                        logger.info(
                            "测算中键位提示: ↑↓←→ 移动 | E/C Z+/Z- | U/O RX+/RX- | I/K RY+/RY- | J/L RZ+/RZ- | "
                            "F 夹爪关 | G 夹爪开 | 1 左臂 | 2 右臂 | 3 双臂 | S 成功 | R 重采 | Q 结束回合 | ESC 停止"
                        )
                    else:
                        logger.info(
                            "测算中键位提示: ↑↓←→ 移动 | Shift/Shift_R Z-/Z+ | U/O RX+/RX- | "
                            "I/K RY+/RY- | J/L RZ+/RZ- | Ctrl_L 夹爪关 | Ctrl_R 夹爪开 | "
                            "1 左臂 | 2 右臂 | 3 双臂 | S 成功 | R 重采 | Q 结束回合 | ESC 停止"
                        )
                    return now
                return last_time

            def _maybe_log_control_arm(last_time: float) -> float:
                if not is_bimanual:
                    return last_time
                now = time.perf_counter()
                if now - last_time > 2.0:
                    current_arm = "left"
                    if use_fallback_teleop:
                        current_arm = getattr(teleop_device, "control_arm", current_arm)
                    elif "arm_switch_listener" in locals():
                        current_arm = getattr(arm_switch_listener, "control_arm", current_arm)
                    logger.info(f"测算中当前控制臂: {current_arm}")
                    return now
                return last_time

            if is_bimanual:
                logger.info(f"左臂边界测算开始（请自由遥操 {int(duration_left_s)} 秒）")
                t_end = time.perf_counter() + float(duration_left_s)
                last_hint_time = 0.0
                last_arm_time = 0.0
                while time.perf_counter() < t_end:
                    last_hint_time = _maybe_log_hint(last_hint_time)
                    last_arm_time = _maybe_log_control_arm(last_arm_time)
                    action_dict = _step_with_keyboard("left")
                    if not _has_keyboard_input(action_dict):
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if raw_joints is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None
                        continue
                    transition = create_transition(observation=raw_joints or {}, info={}, complementary_data={})
                    transition[TransitionKey.ACTION] = action_dict
                    processed = action_processor_tmp(transition)
                    env.step(processed[TransitionKey.ACTION])
                    raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None
                    if raw_joints is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if all(f"left_{n}.pos" in raw_joints for n in left_joint_names):
                        left_q = np.array([float(raw_joints[f"left_{n}.pos"]) for n in left_joint_names], dtype=float)
                        lt = left_solver.forward_kinematics(left_q) if left_solver is not None else None
                        if lt is None:
                            precise_sleep(1.0 / float(cfg.env.fps))
                            continue
                        lp = lt[:3, 3]
                        left_min = np.minimum(left_min, lp)
                        left_max = np.maximum(left_max, lp)
                    precise_sleep(1.0 / float(cfg.env.fps))

                logger.info(f"右臂边界测算开始（请自由遥操 {int(duration_right_s)} 秒）")
                t_end = time.perf_counter() + float(duration_right_s)
                last_hint_time = 0.0
                last_arm_time = 0.0
                while time.perf_counter() < t_end:
                    last_hint_time = _maybe_log_hint(last_hint_time)
                    last_arm_time = _maybe_log_control_arm(last_arm_time)
                    action_dict = _step_with_keyboard("right")
                    if not _has_keyboard_input(action_dict):
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if raw_joints is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None
                        continue
                    transition = create_transition(observation=raw_joints or {}, info={}, complementary_data={})
                    transition[TransitionKey.ACTION] = action_dict
                    processed = action_processor_tmp(transition)
                    env.step(processed[TransitionKey.ACTION])
                    raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None
                    if raw_joints is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if all(f"right_{n}.pos" in raw_joints for n in right_joint_names):
                        right_q = np.array([float(raw_joints[f"right_{n}.pos"]) for n in right_joint_names], dtype=float)
                        rt = right_solver.forward_kinematics(right_q) if right_solver is not None else None
                        if rt is None:
                            precise_sleep(1.0 / float(cfg.env.fps))
                            continue
                        rp = rt[:3, 3]
                        right_min = np.minimum(right_min, rp)
                        right_max = np.maximum(right_max, rp)
                    precise_sleep(1.0 / float(cfg.env.fps))
            else:
                logger.info(f"边界测算开始（请自由遥操 {int(duration_left_s)} 秒）")
                joint_names = [n for n in motor_names]
                single_solver = RobotKinematics(
                    urdf_path=urdf_path, target_frame_name=target_frame, joint_names=joint_names
                )
                t_end = time.perf_counter() + float(duration_left_s)
                last_hint_time = 0.0
                last_arm_time = 0.0
                while time.perf_counter() < t_end:
                    last_hint_time = _maybe_log_hint(last_hint_time)
                    last_arm_time = _maybe_log_control_arm(last_arm_time)
                    action_dict = _step_with_keyboard("left")
                    if not _has_keyboard_input(action_dict):
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if raw_joints is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None
                        continue
                    transition = create_transition(observation=raw_joints or {}, info={}, complementary_data={})
                    transition[TransitionKey.ACTION] = action_dict
                    processed = action_processor_tmp(transition)
                    env.step(processed[TransitionKey.ACTION])
                    raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None
                    if raw_joints is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if all(f"{n}.pos" in raw_joints for n in joint_names):
                        q = np.array([float(raw_joints[f"{n}.pos"]) for n in joint_names], dtype=float)
                        t_mat = single_solver.forward_kinematics(q)
                        p = t_mat[:3, 3]
                        left_min = np.minimum(left_min, p)
                        left_max = np.maximum(left_max, p)
                    precise_sleep(1.0 / float(cfg.env.fps))

            cfg.env.processor.inverse_kinematics.end_effector_bounds = original_bounds
            if original_left is not None:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_left = original_left
            if original_right is not None:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_right = original_right

            if not np.isfinite(left_min).all():
                return None
            if is_bimanual and not np.isfinite(right_min).all():
                return None

            if is_bimanual:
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
                left_min_list = [float(v) for v in list(left_min)]
                left_max_list = [float(v) for v in list(left_max)]
                right_min_list = [float(v) for v in list(right_min)]
                right_max_list = [float(v) for v in list(right_max)]
                ee_min_list = [float(v) for v in list(ee_min)]
                ee_max_list = [float(v) for v in list(ee_max)]
                left_bounds = {
                    "min": [v + auto_bounds_margin for v in left_min_list],
                    "max": [v - auto_bounds_margin for v in left_max_list],
                }
                right_bounds = {
                    "min": [v + auto_bounds_margin for v in right_min_list],
                    "max": [v - auto_bounds_margin for v in right_max_list],
                }
                ee_min = [v + auto_bounds_margin for v in ee_min_list]
                ee_max = [v - auto_bounds_margin for v in ee_max_list]
                logger.info(f"左臂 EE 边界: min={left_bounds['min']}, max={left_bounds['max']}")
                logger.info(f"右臂 EE 边界: min={right_bounds['min']}, max={right_bounds['max']}")
                logger.info(f"自动估计最终 EE 边界(并集/交集): min={ee_min}, max={ee_max}")
                try:
                    cfg.env.processor.inverse_kinematics.end_effector_bounds_left = left_bounds
                    cfg.env.processor.inverse_kinematics.end_effector_bounds_right = right_bounds
                except Exception as e:
                    logger.warning(f"写入左右臂边界到配置失败: {e}")
                return {"min": ee_min, "max": ee_max}

            bounds = {
                "min": [float(v) + auto_bounds_margin for v in list(left_min)],
                "max": [float(v) - auto_bounds_margin for v in list(left_max)],
            }
            logger.info(f"自动估计 EE 边界: min={bounds['min']}, max={bounds['max']}")
            return bounds
        except Exception as e:
            logger.warning(f"自动边界估计失败: {e}")
            return None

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
        bounds = _estimate_bounds_keyboard(100.0, 100.0)
        if bounds is not None and cfg.env.processor.inverse_kinematics is not None:
            cfg.env.processor.inverse_kinematics.end_effector_bounds = bounds
            _save_bounds(bounds)

    env_processor, _ = make_processors(env, teleop_device, cfg.env, cfg.device)
    action_processor = _build_keyboard_action_processor(env, cfg)

    listener = KeyboardListener("s") if not use_fallback_teleop else _NoopListener()
    arm_switch_listener = ArmSwitchListener() if not use_fallback_teleop else None

    obs, info = env.reset()
    env_processor.reset()
    action_processor.reset()

    complementary_data = {}
    if hasattr(env, "get_raw_joint_positions"):
        complementary_data["raw_joint_positions"] = env.get_raw_joint_positions()
    transition = create_transition(observation=obs, info=info, complementary_data=complementary_data)
    transition = env_processor(transition)

    use_gripper = cfg.env.processor.gripper.use_gripper if cfg.env.processor.gripper is not None else True
    motor_names = env.get_motor_names() if hasattr(env, "get_motor_names") else None
    is_bimanual = bool(motor_names) and any(n.startswith("left_") for n in (motor_names or []))
    control_arm = "left"
    last_control_arm = control_arm

    if cfg.env.processor.inverse_kinematics is not None:
        if is_bimanual:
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
                "shape": (7,) if use_gripper else (6,),
                "names": (
                    ["delta_x", "delta_y", "delta_z", "delta_rx", "delta_ry", "delta_rz", "gripper"]
                    if use_gripper
                    else ["delta_x", "delta_y", "delta_z", "delta_rx", "delta_ry", "delta_rz"]
                ),
            }
    else:
        action_features = {"dtype": "float32", "shape": (len(motor_names or []),)}
    shape_value = action_features.get("shape")
    if isinstance(shape_value, tuple):
        action_dim = int(shape_value[0]) if shape_value else 0
    elif isinstance(shape_value, list):
        action_dim = int(shape_value[0]) if shape_value else 0
    elif isinstance(shape_value, (int, float)):
        action_dim = int(shape_value)
    else:
        action_dim = 0

    features: dict[str, Any] = {
        ACTION: action_features,
        REWARD: {"dtype": "float32", "shape": (1,), "names": None},
        DONE: {"dtype": "bool", "shape": (1,), "names": None},
    }
    if use_gripper:
        features["complementary_info.discrete_penalty"] = {
            "dtype": "float32",
            "shape": (1,),
            "names": None,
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

    robot_type = cfg.env.robot.type if cfg.env.robot is not None and hasattr(cfg.env.robot, "type") else None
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
    if use_fallback_teleop:
        logger.info(
            "Keys(终端模式): ↑↓←→ 移动 | E/C Z+/Z- | U/O RX+/RX- | I/K RY+/RY- | J/L RZ+/RZ- | "
            "F 夹爪关 | G 夹爪开 | 1 左 | 2 右 | 3 双臂 | S 成功 | R 重采 | Q 结束回合 | ESC 停止"
        )
    else:
        logger.info(
            "Keys: ↑↓←→ 移动 | Shift/Shift_R Z-/Z+ | U/O RX+/RX- | I/K RY+/RY- | J/L RZ+/RZ- | "
            "Ctrl_L 夹爪关 | Ctrl_R 夹爪开 | "
            "S 成功(按住) | R 重采 | Q 结束当前回合 | ESC 停止录制 | 1 左 | 2 右 | 3 双臂"
        )

    dt = 1.0 / cfg.env.fps
    stop_all = False

    try:
        with VideoEncodingManager(dataset):
            episode_idx = 0
            while episode_idx < cfg.dataset.num_episodes_to_record and not stop_all:
                logger.info(f"=== Episode {episode_idx + 1}/{cfg.dataset.num_episodes_to_record} START ===")
                terminated = False
                truncated = False
                last_warn_time = 0.0
                last_gripper_log_time = 0.0
                while not (terminated or truncated):
                    step_start_time = time.perf_counter()
                    raw_action = teleop_device.get_action() if teleop_device is not None else {}
                    if not isinstance(raw_action, dict):
                        raw_action = {}

                    if is_bimanual:
                        if use_fallback_teleop:
                            control_arm = getattr(teleop_device, "control_arm", control_arm)
                        else:
                            control_arm = getattr(arm_switch_listener, "control_arm", control_arm)
                        if control_arm != last_control_arm:
                            logger.info(f"当前控制臂: {control_arm}")
                            last_control_arm = control_arm
                        action_dict = _expand_keyboard_action(raw_action, control_arm=control_arm)
                        teleop_action_tensor = torch.tensor(
                            [
                                action_dict["left_delta_x"],
                                action_dict["left_delta_y"],
                                action_dict["left_delta_z"],
                                action_dict["left_delta_rx"],
                                action_dict["left_delta_ry"],
                                action_dict["left_delta_rz"],
                                action_dict["left_gripper"],
                                action_dict["right_delta_x"],
                                action_dict["right_delta_y"],
                                action_dict["right_delta_z"],
                                action_dict["right_delta_rx"],
                                action_dict["right_delta_ry"],
                                action_dict["right_delta_rz"],
                                action_dict["right_gripper"],
                            ],
                            dtype=torch.float32,
                        )
                    else:
                        action_dict = {
                            "delta_x": float(raw_action.get("delta_x", 0.0)),
                            "delta_y": float(raw_action.get("delta_y", 0.0)),
                            "delta_z": float(raw_action.get("delta_z", 0.0)),
                            "delta_rx": float(raw_action.get("delta_rx", 0.0)),
                            "delta_ry": float(raw_action.get("delta_ry", 0.0)),
                            "delta_rz": float(raw_action.get("delta_rz", 0.0)),
                            "gripper": float(raw_action.get("gripper", 1.0)),
                        }
                        teleop_action_tensor = torch.tensor(
                            [
                                action_dict["delta_x"],
                                action_dict["delta_y"],
                                action_dict["delta_z"],
                                action_dict["delta_rx"],
                                action_dict["delta_ry"],
                                action_dict["delta_rz"],
                                action_dict["gripper"],
                            ],
                            dtype=torch.float32,
                        )

                    transition[TransitionKey.COMPLEMENTARY_DATA]["teleop_action"] = teleop_action_tensor
                    transition[TransitionKey.COMPLEMENTARY_DATA]["teleop_action_raw"] = raw_action
                    try:
                        transition = step_env_and_process_transition_with_raw_joints(
                            env=env,
                            transition=transition,
                            action=action_dict,
                            env_processor=env_processor,
                            action_processor=action_processor,
                        )
                    except Exception as e:
                        logger.warning(f"环境步进异常，结束录制: {e}")
                        stop_all = True
                        terminated = True
                        break

                    info = transition.get(TransitionKey.INFO, {})
                    teleop_events = _get_teleop_events(teleop_device)
                    listener_intervention = bool(getattr(listener, "is_intervention", False))
                    listener_success = bool(getattr(listener, "is_success_pressed", False))
                    listener_rerecord = bool(getattr(listener, "rerecord_requested", False))
                    listener_quit = bool(getattr(listener, "quit_episode_requested", False))
                    listener_stop = bool(getattr(listener, "stop_requested", False))
                    info[TeleopEvents.IS_INTERVENTION] = bool(
                        teleop_events.get(TeleopEvents.IS_INTERVENTION, False)
                    ) or listener_intervention
                    info[TeleopEvents.SUCCESS] = bool(teleop_events.get(TeleopEvents.SUCCESS, False)) or listener_success
                    info[TeleopEvents.RERECORD_EPISODE] = bool(
                        teleop_events.get(TeleopEvents.RERECORD_EPISODE, False)
                    ) or listener_rerecord
                    info[TeleopEvents.TERMINATE_EPISODE] = (
                        bool(teleop_events.get(TeleopEvents.TERMINATE_EPISODE, False))
                        or listener_stop
                        or info[TeleopEvents.RERECORD_EPISODE]
                        or listener_quit
                    )
                    transition[TransitionKey.INFO] = info

                    if info[TeleopEvents.SUCCESS]:
                        transition[TransitionKey.REWARD] = 1.0
                        transition[TransitionKey.DONE] = True
                    if info[TeleopEvents.TERMINATE_EPISODE]:
                        transition[TransitionKey.DONE] = True

                    terminated = bool(transition.get(TransitionKey.DONE, False))
                    truncated = bool(transition.get(TransitionKey.TRUNCATED, False))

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
                        if left_leader is not None and right_leader is not None and left_follower is not None and right_follower is not None:
                            l_lead = float(left_leader.item() if hasattr(left_leader, "item") else left_leader)
                            r_lead = float(right_leader.item() if hasattr(right_leader, "item") else right_leader)
                            l_fol = float(left_follower.item() if hasattr(left_follower, "item") else left_follower)
                            r_fol = float(right_follower.item() if hasattr(right_follower, "item") else right_follower)
                            logger.info(
                                f"夹爪 左/右 主臂/从臂: L {l_lead:.2f}/{l_fol:.2f} | "
                                f"R {r_lead:.2f}/{r_fol:.2f}"
                            )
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
                    if hasattr(listener, "quit_episode_requested"):
                        listener.quit_episode_requested = False
                else:
                    dataset.save_episode()
                    episode_idx += 1
                    logger.info("当前回合已保存。")
                    if hasattr(listener, "rerecord_requested"):
                        listener.rerecord_requested = False
                    if hasattr(listener, "quit_episode_requested"):
                        listener.quit_episode_requested = False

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
        if teleop_device is not None:
            try:
                teleop_device.disconnect()
            except Exception:
                pass
        try:
            env.close()
        except Exception as e:
            logger.warning(f"环境关闭异常: {e}")


@parser.wrap()
def hilserl_main(cfg: GymManipulatorConfig):
    init_logging()
    collect_reward_dataset_keyboard(cfg)


if __name__ == "__main__":
    hilserl_main()
