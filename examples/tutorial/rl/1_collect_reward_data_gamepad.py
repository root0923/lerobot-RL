import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import lerobot.cameras.opencv.configuration_opencv
from lerobot.configs import parser
from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import (
    DataProcessorPipeline,
    TransitionKey,
    create_transition,
)
from lerobot.processor.bimanual_ee_ik_processor import (
    MapBimanualDeltaActionToRobotActionStep,
    PrefixedEEBoundsAndSafety,
    PrefixedEEReferenceAndDelta,
    PrefixedGripperVelocityToJoint,
    PrefixedInverseKinematicsRLStep,
)
from lerobot.processor.converters import identity_transition
from lerobot.processor.delta_action_processor import MapDeltaActionToRobotActionStep
from lerobot.processor.hil_processor import TeleopEvents
from lerobot.processor.policy_robot_bridge import RobotActionToPolicyActionProcessorStep
from lerobot.rl.gym_manipulator import GymManipulatorConfig, make_robot_env, make_processors
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    EEReferenceAndDelta,
    GripperVelocityToJoint,
    InverseKinematicsRLStep,
)
from lerobot.utils.constants import ACTION, DONE, HF_LEROBOT_HOME, REWARD
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging

logger = logging.getLogger(__name__)


def _get_teleop_events(teleop_device) -> dict[str, Any]:
    try:
        return teleop_device.get_teleop_events()
    except Exception:
        return {
            TeleopEvents.IS_INTERVENTION: True,
            TeleopEvents.TERMINATE_EPISODE: False,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }


def _build_gamepad_action_processor(env, cfg: GymManipulatorConfig) -> DataProcessorPipeline:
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


def _apply_deadzone(value: float, deadzone: float) -> float:
    return 0.0 if abs(value) < deadzone else value


def _expand_gamepad_action(raw_action: dict[str, float], control_arm: str, use_gripper: bool) -> dict[str, float]:
    delta_x = _apply_deadzone(float(raw_action.get("delta_x", 0.0)), 0.05)
    delta_y = _apply_deadzone(float(raw_action.get("delta_y", 0.0)), 0.05)
    delta_z = _apply_deadzone(float(raw_action.get("delta_z", 0.0)), 0.05)
    gripper = float(raw_action.get("gripper", 1.0)) if use_gripper else 1.0

    left = control_arm in {"left", "both"}
    right = control_arm in {"right", "both"}

    return {
        "left_delta_x": delta_x if left else 0.0,
        "left_delta_y": delta_y if left else 0.0,
        "left_delta_z": delta_z if left else 0.0,
        "left_delta_rx": 0.0,
        "left_delta_ry": 0.0,
        "left_delta_rz": 0.0,
        "left_gripper": gripper if left else 1.0,
        "right_delta_x": delta_x if right else 0.0,
        "right_delta_y": delta_y if right else 0.0,
        "right_delta_z": delta_z if right else 0.0,
        "right_delta_rx": 0.0,
        "right_delta_ry": 0.0,
        "right_delta_rz": 0.0,
        "right_gripper": gripper if right else 1.0,
    }


def _next_control_arm(current: str) -> str:
    order = ["left", "right", "both"]
    if current not in order:
        return "both"
    return order[(order.index(current) + 1) % len(order)]


def _read_lb_pressed(teleop_device) -> bool:
    gamepad = getattr(teleop_device, "gamepad", None)
    if gamepad is None:
        return False
    if hasattr(gamepad, "running") and not getattr(gamepad, "running", True):
        return False
    joystick = getattr(gamepad, "joystick", None)
    if joystick is not None and hasattr(joystick, "get_button"):
        try:
            return bool(joystick.get_button(4))
        except Exception:
            return False
    return False


def _read_gamepad_buttons(teleop_device) -> dict[str, bool]:
    state = {"lb": False, "rb": False, "lt": False, "rt": False}
    gamepad = getattr(teleop_device, "gamepad", None)
    if gamepad is None:
        return state
    for key in ["lb", "rb", "lt", "rt"]:
        attr = f"{key}_pressed"
        if hasattr(gamepad, attr):
            try:
                state[key] = bool(getattr(gamepad, attr))
            except Exception:
                pass
    joystick = getattr(gamepad, "joystick", None)
    if joystick is not None and hasattr(joystick, "get_button"):
        try:
            state["lb"] = state["lb"] or bool(joystick.get_button(4))
            state["rb"] = state["rb"] or bool(joystick.get_button(5))
            state["lt"] = state["lt"] or bool(joystick.get_button(6))
            state["rt"] = state["rt"] or bool(joystick.get_button(7))
        except Exception:
            pass
        try:
            axes_count = joystick.get_numaxes()
            if axes_count > 2:
                state["lt"] = state["lt"] or (joystick.get_axis(2) > 0.5)
            if axes_count > 5:
                state["rt"] = state["rt"] or (joystick.get_axis(5) > 0.5)
        except Exception:
            pass
    return state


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


def collect_reward_dataset_gamepad(cfg: GymManipulatorConfig) -> None:
    env, teleop_device = make_robot_env(cfg.env)
    if teleop_device is None or not getattr(teleop_device, "is_connected", True):
        raise RuntimeError("手柄遥操未连接，请检查手柄设备。")
    gamepad = getattr(teleop_device, "gamepad", None)
    joystick = getattr(gamepad, "joystick", None) if gamepad is not None else None
    device = getattr(gamepad, "device", None) if gamepad is not None else None
    if gamepad is None or (joystick is None and device is None):
        logger.error("未检测到手柄设备，已退出。")
        try:
            teleop_device.disconnect()
        except Exception:
            pass
        try:
            env.close()
        except Exception:
            pass
        return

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
            if not bounds_file.exists():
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

    def _estimate_bounds_gamepad(duration_left_s: float, duration_right_s: float) -> dict[str, list[float]] | None:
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

            left_min = np.array([np.inf, np.inf, np.inf], dtype=float)
            left_max = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
            right_min = np.array([np.inf, np.inf, np.inf], dtype=float)
            right_max = np.array([-np.inf, -np.inf, -np.inf], dtype=float)

            original_bounds = cfg.env.processor.inverse_kinematics.end_effector_bounds
            original_left = getattr(cfg.env.processor.inverse_kinematics, "end_effector_bounds_left", None)
            original_right = getattr(cfg.env.processor.inverse_kinematics, "end_effector_bounds_right", None)
            wide_bounds = {"min": [-1e3, -1e3, -1e3], "max": [1e3, 1e3, 1e3]}
            cfg.env.processor.inverse_kinematics.end_effector_bounds = wide_bounds
            if original_left is not None:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_left = wide_bounds
            if original_right is not None:
                cfg.env.processor.inverse_kinematics.end_effector_bounds_right = wide_bounds

            action_processor_tmp = _build_gamepad_action_processor(env, cfg)
            raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None
            if raw_joints is None:
                env.reset()
                raw_joints = env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else None

            def _step_with_gamepad(control_arm: str) -> dict[str, float] | None:
                try:
                    raw_action = teleop_device.get_action()
                except Exception:
                    return None
                if not isinstance(raw_action, dict):
                    raw_action = {}
                if is_bimanual:
                    return _expand_gamepad_action(raw_action, control_arm=control_arm, use_gripper=True)
                return {
                    "delta_x": float(raw_action.get("delta_x", 0.0)),
                    "delta_y": float(raw_action.get("delta_y", 0.0)),
                    "delta_z": float(raw_action.get("delta_z", 0.0)),
                    "gripper": float(raw_action.get("gripper", 1.0)),
                }

            def _has_gamepad_input(action_dict: dict[str, float] | None) -> bool:
                if not action_dict:
                    return False
                for key, value in action_dict.items():
                    if "delta_" in key and abs(float(value)) > 0.0:
                        return True
                    if "gripper" in key and float(value) != 1.0:
                        return True
                return False

            if is_bimanual:
                logger.info(f"左臂边界测算开始（请自由遥操 {int(duration_left_s)} 秒）")
                t_end = time.perf_counter() + float(duration_left_s)
                while time.perf_counter() < t_end:
                    action_dict = _step_with_gamepad("left")
                    if action_dict is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if not _has_gamepad_input(action_dict):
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
                while time.perf_counter() < t_end:
                    action_dict = _step_with_gamepad("right")
                    if action_dict is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if not _has_gamepad_input(action_dict):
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
                while time.perf_counter() < t_end:
                    action_dict = _step_with_gamepad("left")
                    if action_dict is None:
                        precise_sleep(1.0 / float(cfg.env.fps))
                        continue
                    if not _has_gamepad_input(action_dict):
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
        bounds = _estimate_bounds_gamepad(100.0, 100.0)
        if bounds is not None and cfg.env.processor.inverse_kinematics is not None:
            cfg.env.processor.inverse_kinematics.end_effector_bounds = bounds
            _save_bounds(bounds)

    env_processor, _ = make_processors(env, teleop_device, cfg.env, cfg.device)
    action_processor = _build_gamepad_action_processor(env, cfg)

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
    control_arm = "both" if is_bimanual else "left"
    lb_prev = False

    if cfg.env.processor.inverse_kinematics is not None:
        if is_bimanual:
            action_features = {
                "dtype": "float32",
                "shape": (14,) if use_gripper else (12,),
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
                ]
                if use_gripper
                else [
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
        action_features = {"dtype": "float32", "shape": (len(motor_names or []),)}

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
    logger.info(f"Recording: episodes={cfg.dataset.num_episodes_to_record}, fps={cfg.env.fps}")
    logger.info(
        "Gamepad: 左摇杆 XY | 右摇杆上下 Z | LB 切换左/右/双臂 | RB 介入 | LT 夹爪关 | RT 夹爪开 | "
        "Y 成功 | A 失败 | X 重采"
    )
    if is_bimanual:
        logger.info("双臂模式: 当前默认左右臂同时运动")

    dt = 1.0 / cfg.env.fps
    stop_all = False

    try:
        with VideoEncodingManager(dataset):
            episode_idx = 0
            while episode_idx < cfg.dataset.num_episodes_to_record and not stop_all:
                logger.info(f"=== Episode {episode_idx + 1}/{cfg.dataset.num_episodes_to_record} START ===")
                terminated = False
                truncated = False
                while not (terminated or truncated):
                    step_start_time = time.perf_counter()

                    try:
                        raw_action = teleop_device.get_action() if teleop_device is not None else {}
                    except Exception as e:
                        logger.warning(f"手柄读取失败，结束录制: {e}")
                        stop_all = True
                        break
                    if not isinstance(raw_action, dict):
                        raw_action = {}
                    buttons = _read_gamepad_buttons(teleop_device)
                    allow_motion = bool(buttons.get("rb", False))
                    if not allow_motion:
                        raw_action = {}
                    gripper_state = 2.0 if buttons.get("rt", False) else 0.0 if buttons.get("lt", False) else 1.0
                    raw_action["gripper"] = gripper_state

                    if is_bimanual:
                        lb_pressed = bool(buttons.get("lb", False))
                        if lb_pressed and not lb_prev:
                            control_arm = _next_control_arm(control_arm)
                            logger.info(f"当前控制臂: {control_arm}")
                        lb_prev = lb_pressed
                        action_dict = _expand_gamepad_action(raw_action, control_arm=control_arm, use_gripper=use_gripper)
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
                            "delta_x": _apply_deadzone(float(raw_action.get("delta_x", 0.0)), 0.05),
                            "delta_y": _apply_deadzone(float(raw_action.get("delta_y", 0.0)), 0.05),
                            "delta_z": _apply_deadzone(float(raw_action.get("delta_z", 0.0)), 0.05),
                            "gripper": float(raw_action.get("gripper", 1.0)),
                        }
                        teleop_action_tensor = torch.tensor(
                            [
                                action_dict["delta_x"],
                                action_dict["delta_y"],
                                action_dict["delta_z"],
                                action_dict["gripper"],
                            ],
                            dtype=torch.float32,
                        )

                    transition[TransitionKey.COMPLEMENTARY_DATA]["teleop_action"] = teleop_action_tensor
                    transition[TransitionKey.COMPLEMENTARY_DATA]["teleop_action_raw"] = raw_action
                    transition = step_env_and_process_transition_with_raw_joints(
                        env=env,
                        transition=transition,
                        action=action_dict,
                        env_processor=env_processor,
                        action_processor=action_processor,
                    )

                    info = transition.get(TransitionKey.INFO, {})
                    teleop_events = _get_teleop_events(teleop_device)
                    info[TeleopEvents.IS_INTERVENTION] = bool(allow_motion)
                    info[TeleopEvents.SUCCESS] = bool(teleop_events.get(TeleopEvents.SUCCESS, False))
                    info[TeleopEvents.RERECORD_EPISODE] = bool(
                        teleop_events.get(TeleopEvents.RERECORD_EPISODE, False)
                    )
                    info[TeleopEvents.TERMINATE_EPISODE] = bool(
                        teleop_events.get(TeleopEvents.TERMINATE_EPISODE, False)
                    ) or info[TeleopEvents.RERECORD_EPISODE]
                    transition[TransitionKey.INFO] = info

                    if info[TeleopEvents.SUCCESS]:
                        transition[TransitionKey.REWARD] = 1.0
                        transition[TransitionKey.DONE] = True

                    terminated = bool(transition.get(TransitionKey.DONE, False)) or info[TeleopEvents.TERMINATE_EPISODE]
                    truncated = bool(transition.get(TransitionKey.TRUNCATED, False))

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

                    if info[TeleopEvents.RERECORD_EPISODE]:
                        terminated = True

                    precise_sleep(max(dt - (time.perf_counter() - step_start_time), 0.0))

                if transition[TransitionKey.INFO].get(TeleopEvents.RERECORD_EPISODE, False):
                    dataset.clear_episode_buffer()
                    logger.info("当前回合重采：缓存已清空（未保存）。")
                else:
                    dataset.save_episode()
                    episode_idx += 1
                    logger.info("当前回合已保存。")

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
    collect_reward_dataset_gamepad(cfg)


if __name__ == "__main__":
    hilserl_main()
