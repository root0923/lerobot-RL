#!/usr/bin/env python
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import (
    ActionProcessorStep,
    EnvTransition,
    ProcessorStep,
    ProcessorStepRegistry,
    RobotAction,
    RobotActionProcessorStep,
    TransitionKey,
)
from lerobot.utils.rotation import Rotation


@ProcessorStepRegistry.register("map_tensor_to_bimanual_delta_action_dict")
@dataclass
class MapTensorToBimanualDeltaActionDictStep(ActionProcessorStep):
    use_gripper: bool = True

    def action(self, action):
        if action.dim() > 1:
            action = action.squeeze(0)
        if self.use_gripper:
            if action.numel() != 14:
                raise ValueError(f"Expected bimanual action dim 14 (with grippers), got {action.numel()}")
            return {
                "left_delta_x": action[0].item(),
                "left_delta_y": action[1].item(),
                "left_delta_z": action[2].item(),
                "left_delta_rx": action[3].item(),
                "left_delta_ry": action[4].item(),
                "left_delta_rz": action[5].item(),
                "left_gripper": action[6].item(),
                "right_delta_x": action[7].item(),
                "right_delta_y": action[8].item(),
                "right_delta_z": action[9].item(),
                "right_delta_rx": action[10].item(),
                "right_delta_ry": action[11].item(),
                "right_delta_rz": action[12].item(),
                "right_gripper": action[13].item(),
            }
        else:
            if action.numel() != 12:
                raise ValueError(f"Expected bimanual action dim 12 (no grippers), got {action.numel()}")
            return {
                "left_delta_x": action[0].item(),
                "left_delta_y": action[1].item(),
                "left_delta_z": action[2].item(),
                "left_delta_rx": action[3].item(),
                "left_delta_ry": action[4].item(),
                "left_delta_rz": action[5].item(),
                "right_delta_x": action[6].item(),
                "right_delta_y": action[7].item(),
                "right_delta_z": action[8].item(),
                "right_delta_rx": action[9].item(),
                "right_delta_ry": action[10].item(),
                "right_delta_rz": action[11].item(),
            }

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        for side in ["left", "right"]:
            for axis in ["x", "y", "z"]:
                features[PipelineFeatureType.ACTION][f"{side}_delta_{axis}"] = PolicyFeature(
                    type=FeatureType.ACTION, shape=(1,)
                )
            for axis in ["rx", "ry", "rz"]:
                features[PipelineFeatureType.ACTION][f"{side}_delta_{axis}"] = PolicyFeature(
                    type=FeatureType.ACTION, shape=(1,)
                )
            if self.use_gripper:
                features[PipelineFeatureType.ACTION][f"{side}_gripper"] = PolicyFeature(
                    type=FeatureType.ACTION, shape=(1,)
                )
        return features


@ProcessorStepRegistry.register("map_bimanual_delta_action_to_robot_action")
@dataclass
class MapBimanualDeltaActionToRobotActionStep(RobotActionProcessorStep):
    position_scale: float = 1.0
    rotation_scale: float = 1.0
    noise_threshold: float = 1e-3

    def action(self, action: RobotAction) -> RobotAction:
        action = dict(action)
        for side in ["left", "right"]:
            dx = float(action.pop(f"{side}_delta_x"))
            dy = float(action.pop(f"{side}_delta_y"))
            dz = float(action.pop(f"{side}_delta_z"))
            drx = float(action.pop(f"{side}_delta_rx"))
            dry = float(action.pop(f"{side}_delta_ry"))
            drz = float(action.pop(f"{side}_delta_rz"))
            gripper = float(action.pop(f"{side}_gripper", 1.0))

            magnitude = (dx * dx + dy * dy + dz * dz + drx * drx + dry * dry + drz * drz) ** 0.5
            enabled = magnitude > self.noise_threshold

            action[f"{side}_enabled"] = enabled
            action[f"{side}_target_x"] = dx * self.position_scale
            action[f"{side}_target_y"] = dy * self.position_scale
            action[f"{side}_target_z"] = dz * self.position_scale
            action[f"{side}_target_wx"] = drx * self.rotation_scale
            action[f"{side}_target_wy"] = dry * self.rotation_scale
            action[f"{side}_target_wz"] = drz * self.rotation_scale
            action[f"{side}_gripper_vel"] = gripper
        return action

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        for side in ["left", "right"]:
            for axis in ["x", "y", "z"]:
                features[PipelineFeatureType.ACTION].pop(f"{side}_delta_{axis}", None)
            for axis in ["rx", "ry", "rz"]:
                features[PipelineFeatureType.ACTION].pop(f"{side}_delta_{axis}", None)
            features[PipelineFeatureType.ACTION].pop(f"{side}_gripper", None)
            for feat in ["enabled", "target_x", "target_y", "target_z", "target_wx", "target_wy", "target_wz"]:
                features[PipelineFeatureType.ACTION][f"{side}_{feat}"] = PolicyFeature(
                    type=FeatureType.ACTION, shape=(1,)
                )
        return features


@ProcessorStepRegistry.register("prefixed_ee_reference_and_delta")
@dataclass
class PrefixedEEReferenceAndDelta(RobotActionProcessorStep):
    kinematics: RobotKinematics
    end_effector_step_sizes: dict
    joint_names: list[str]
    prefix: str
    use_latched_reference: bool = True
    use_ik_solution: bool = False

    reference_ee_pose: np.ndarray | None = field(default=None, init=False, repr=False)
    _prev_enabled: bool = field(default=False, init=False, repr=False)
    _command_when_disabled: np.ndarray | None = field(default=None, init=False, repr=False)

    def action(self, action: RobotAction) -> RobotAction:
        observation = self.transition.get(TransitionKey.OBSERVATION)
        if observation is None:
            raise ValueError("Observation is required for computing kinematics")

        if self.use_ik_solution:
            comp = self.transition.get(TransitionKey.COMPLEMENTARY_DATA, {})
            ik_key = f"{self.prefix}IK_solution"
            q_raw = comp.get(ik_key)
        else:
            q_raw = None

        if q_raw is None:
            q_raw = np.array(
                [float(observation[f"{self.prefix}{n}.pos"]) for n in self.joint_names],
                dtype=float,
            )

        t_curr = self.kinematics.forward_kinematics(q_raw)

        enabled = bool(action.pop(f"{self.prefix}enabled"))
        tx = float(action.pop(f"{self.prefix}target_x"))
        ty = float(action.pop(f"{self.prefix}target_y"))
        tz = float(action.pop(f"{self.prefix}target_z"))
        wx = float(action.pop(f"{self.prefix}target_wx"))
        wy = float(action.pop(f"{self.prefix}target_wy"))
        wz = float(action.pop(f"{self.prefix}target_wz"))
        gripper_vel = float(action.pop(f"{self.prefix}gripper_vel"))

        if enabled:
            ref = t_curr
            if self.use_latched_reference:
                if not self._prev_enabled or self.reference_ee_pose is None:
                    self.reference_ee_pose = t_curr.copy()
                ref = self.reference_ee_pose if self.reference_ee_pose is not None else t_curr

            delta_p = np.array(
                [
                    tx * self.end_effector_step_sizes["x"],
                    ty * self.end_effector_step_sizes["y"],
                    tz * self.end_effector_step_sizes["z"],
                ],
                dtype=float,
            )
            r_abs = Rotation.from_rotvec([wx, wy, wz]).as_matrix()
            desired = np.eye(4, dtype=float)
            desired[:3, :3] = ref[:3, :3] @ r_abs
            desired[:3, 3] = ref[:3, 3] + delta_p
            self._command_when_disabled = desired.copy()
        else:
            if self._command_when_disabled is None:
                self._command_when_disabled = t_curr.copy()
            desired = self._command_when_disabled.copy()

        pos = desired[:3, 3]
        tw = Rotation.from_matrix(desired[:3, :3]).as_rotvec()
        action[f"{self.prefix}ee.x"] = float(pos[0])
        action[f"{self.prefix}ee.y"] = float(pos[1])
        action[f"{self.prefix}ee.z"] = float(pos[2])
        action[f"{self.prefix}ee.wx"] = float(tw[0])
        action[f"{self.prefix}ee.wy"] = float(tw[1])
        action[f"{self.prefix}ee.wz"] = float(tw[2])
        action[f"{self.prefix}ee.gripper_vel"] = float(gripper_vel)

        self._prev_enabled = enabled
        return action

    def reset(self):
        self._prev_enabled = False
        self.reference_ee_pose = None
        self._command_when_disabled = None

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        for feat in [
            f"{self.prefix}enabled",
            f"{self.prefix}target_x",
            f"{self.prefix}target_y",
            f"{self.prefix}target_z",
            f"{self.prefix}target_wx",
            f"{self.prefix}target_wy",
            f"{self.prefix}target_wz",
            f"{self.prefix}gripper_vel",
        ]:
            features[PipelineFeatureType.ACTION].pop(feat, None)

        for feat in ["x", "y", "z", "wx", "wy", "wz", "gripper_vel"]:
            features[PipelineFeatureType.ACTION][f"{self.prefix}ee.{feat}"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )
        return features


@ProcessorStepRegistry.register("prefixed_ee_bounds_and_safety")
@dataclass
class PrefixedEEBoundsAndSafety(RobotActionProcessorStep):
    end_effector_bounds: dict
    prefix: str
    max_ee_step_m: float = 0.05
    _last_pos: np.ndarray | None = field(default=None, init=False, repr=False)

    def action(self, action: RobotAction) -> RobotAction:
        x = float(action[f"{self.prefix}ee.x"])
        y = float(action[f"{self.prefix}ee.y"])
        z = float(action[f"{self.prefix}ee.z"])
        pos = np.array([x, y, z], dtype=float)

        if self._last_pos is not None:
            dpos = pos - self._last_pos
            dnorm = float(np.linalg.norm(dpos))
            if dnorm > self.max_ee_step_m and dnorm > 0:
                pos = self._last_pos + dpos * (self.max_ee_step_m / dnorm)

        bmin = np.array(self.end_effector_bounds["min"], dtype=float)
        bmax = np.array(self.end_effector_bounds["max"], dtype=float)
        pos = np.clip(pos, bmin, bmax)

        action[f"{self.prefix}ee.x"] = float(pos[0])
        action[f"{self.prefix}ee.y"] = float(pos[1])
        action[f"{self.prefix}ee.z"] = float(pos[2])
        self._last_pos = pos.copy()
        return action

    def reset(self):
        self._last_pos = None

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        return features


@ProcessorStepRegistry.register("prefixed_gripper_velocity_to_joint")
@dataclass
class PrefixedGripperVelocityToJoint(RobotActionProcessorStep):
    prefix: str
    speed_factor: float = 20.0
    clip_min: float = 0.0
    clip_max: float = 100.0
    discrete_gripper: bool = False

    def action(self, action: RobotAction) -> RobotAction:
        observation = self.transition.get(TransitionKey.OBSERVATION)
        if observation is None:
            raise ValueError("Observation is required for gripper conversion")

        gripper_vel = float(action.pop(f"{self.prefix}ee.gripper_vel"))
        current_gripper = float(observation[f"{self.prefix}gripper.pos"])

        if self.discrete_gripper:
            gripper_vel = (gripper_vel - 1.0) * float(self.clip_max)

        delta = gripper_vel * float(self.speed_factor)
        gripper_pos = float(np.clip(current_gripper + delta, self.clip_min, self.clip_max))
        action[f"{self.prefix}ee.gripper_pos"] = gripper_pos
        return action

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        features[PipelineFeatureType.ACTION].pop(f"{self.prefix}ee.gripper_vel", None)
        features[PipelineFeatureType.ACTION][f"{self.prefix}ee.gripper_pos"] = PolicyFeature(
            type=FeatureType.ACTION, shape=(1,)
        )
        return features


@ProcessorStepRegistry.register("prefixed_inverse_kinematics_rl_step")
@dataclass
class PrefixedInverseKinematicsRLStep(ProcessorStep):
    kinematics: RobotKinematics
    joint_names: list[str]
    prefix: str
    q_curr: np.ndarray | None = field(default=None, init=False, repr=False)
    initial_guess_current_joints: bool = True

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        new_transition = dict(transition)
        action = new_transition.get(TransitionKey.ACTION)
        if action is None:
            raise ValueError("Action is required for IK")
        action = dict(action)

        x = float(action.pop(f"{self.prefix}ee.x"))
        y = float(action.pop(f"{self.prefix}ee.y"))
        z = float(action.pop(f"{self.prefix}ee.z"))
        wx = float(action.pop(f"{self.prefix}ee.wx"))
        wy = float(action.pop(f"{self.prefix}ee.wy"))
        wz = float(action.pop(f"{self.prefix}ee.wz"))
        gripper_pos = float(action.pop(f"{self.prefix}ee.gripper_pos"))

        observation = new_transition.get(TransitionKey.OBSERVATION)
        if observation is None:
            raise ValueError("Observation is required for IK")

        q_raw = np.array([float(observation[f"{self.prefix}{n}.pos"]) for n in self.joint_names], dtype=float)
        if self.initial_guess_current_joints or self.q_curr is None:
            self.q_curr = q_raw

        t_des = np.eye(4, dtype=float)
        t_des[:3, :3] = Rotation.from_rotvec([wx, wy, wz]).as_matrix()
        t_des[:3, 3] = [x, y, z]

        q_target = self.kinematics.inverse_kinematics(self.q_curr, t_des)
        self.q_curr = q_target

        for i, name in enumerate(self.joint_names):
            if name != "gripper":
                action[f"{self.prefix}{name}.pos"] = float(q_target[i])
            else:
                action[f"{self.prefix}gripper.pos"] = float(gripper_pos)

        new_transition[TransitionKey.ACTION] = action
        comp = new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {})
        comp[f"{self.prefix}IK_solution"] = q_target
        new_transition[TransitionKey.COMPLEMENTARY_DATA] = comp
        return new_transition

    def reset(self):
        self.q_curr = None

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        for feat in ["x", "y", "z", "wx", "wy", "wz", "gripper_pos"]:
            features[PipelineFeatureType.ACTION].pop(f"{self.prefix}ee.{feat}", None)

        for name in self.joint_names:
            features[PipelineFeatureType.ACTION][f"{self.prefix}{name}.pos"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )
        return features


@ProcessorStepRegistry.register("bi_so_leader_teleop_to_bimanual_delta")
@dataclass
class BiSOLeaderTeleopToBimanualDelta(ProcessorStep):
    left_kinematics: RobotKinematics
    right_kinematics: RobotKinematics
    left_joint_names: list[str]
    right_joint_names: list[str]
    end_effector_step_sizes: dict
    gripper_step_size: float = 0.1
    use_gripper: bool = True

    _prev_left_pos: np.ndarray | None = field(default=None, init=False, repr=False)
    _prev_right_pos: np.ndarray | None = field(default=None, init=False, repr=False)
    _prev_left_rot: np.ndarray | None = field(default=None, init=False, repr=False)
    _prev_right_rot: np.ndarray | None = field(default=None, init=False, repr=False)
    _prev_left_gripper: float | None = field(default=None, init=False, repr=False)
    _prev_right_gripper: float | None = field(default=None, init=False, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        new_transition = dict(transition)
        comp = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}))
        teleop_action = comp.get("teleop_action")
        if not isinstance(teleop_action, dict):
            new_transition[TransitionKey.COMPLEMENTARY_DATA] = comp
            return new_transition
        comp.setdefault("teleop_action_raw", teleop_action)

        left_q = np.array([float(teleop_action[f"left_{n}.pos"]) for n in self.left_joint_names], dtype=float)
        right_q = np.array([float(teleop_action[f"right_{n}.pos"]) for n in self.right_joint_names], dtype=float)

        left_t = self.left_kinematics.forward_kinematics(left_q)
        right_t = self.right_kinematics.forward_kinematics(right_q)
        left_pos = left_t[:3, 3]
        right_pos = right_t[:3, 3]
        left_rot = left_t[:3, :3]
        right_rot = right_t[:3, :3]

        if self._prev_left_pos is None:
            self._prev_left_pos = left_pos.copy()
        if self._prev_right_pos is None:
            self._prev_right_pos = right_pos.copy()
        if self._prev_left_rot is None:
            self._prev_left_rot = left_rot.copy()
        if self._prev_right_rot is None:
            self._prev_right_rot = right_rot.copy()

        left_dp = left_pos - self._prev_left_pos
        right_dp = right_pos - self._prev_right_pos
        left_dr = (Rotation.from_matrix(self._prev_left_rot).inv() * Rotation.from_matrix(left_rot)).as_rotvec()
        right_dr = (Rotation.from_matrix(self._prev_right_rot).inv() * Rotation.from_matrix(right_rot)).as_rotvec()

        sx = float(self.end_effector_step_sizes["x"])
        sy = float(self.end_effector_step_sizes["y"])
        sz = float(self.end_effector_step_sizes["z"])
        swx = float(self.end_effector_step_sizes.get("wx", 0.2))
        swy = float(self.end_effector_step_sizes.get("wy", 0.2))
        swz = float(self.end_effector_step_sizes.get("wz", 0.2))
        left_delta = np.array([left_dp[0] / sx, left_dp[1] / sy, left_dp[2] / sz], dtype=np.float32)
        right_delta = np.array([right_dp[0] / sx, right_dp[1] / sy, right_dp[2] / sz], dtype=np.float32)
        left_rot_delta = np.array([left_dr[0] / swx, left_dr[1] / swy, left_dr[2] / swz], dtype=np.float32)
        right_rot_delta = np.array([right_dr[0] / swx, right_dr[1] / swy, right_dr[2] / swz], dtype=np.float32)

        pre_clip_max_abs = float(
            max(
                np.max(np.abs(left_delta)).item(),
                np.max(np.abs(right_delta)).item(),
                np.max(np.abs(left_rot_delta)).item(),
                np.max(np.abs(right_rot_delta)).item(),
            )
        )
        clipped = bool(pre_clip_max_abs > 1.0)

        left_delta = np.clip(left_delta, -1.0, 1.0)
        right_delta = np.clip(right_delta, -1.0, 1.0)
        left_rot_delta = np.clip(left_rot_delta, -1.0, 1.0)
        right_rot_delta = np.clip(right_rot_delta, -1.0, 1.0)

        if self.use_gripper:
            left_gripper = float(teleop_action.get("left_gripper.pos", 0.0))
            right_gripper = float(teleop_action.get("right_gripper.pos", 0.0))

            if self._prev_left_gripper is None:
                self._prev_left_gripper = left_gripper
            if self._prev_right_gripper is None:
                self._prev_right_gripper = right_gripper

            lg_d = left_gripper - self._prev_left_gripper
            rg_d = right_gripper - self._prev_right_gripper

            denom = float(self.gripper_step_size) if self.gripper_step_size != 0 else 1.0
            left_g = float(np.clip(lg_d / denom, -1.0, 1.0))
            right_g = float(np.clip(rg_d / denom, -1.0, 1.0))
            comp["left_gripper_raw"] = left_gripper
            comp["right_gripper_raw"] = right_gripper
            comp["left_gripper_delta"] = float(lg_d)
            comp["right_gripper_delta"] = float(rg_d)
            comp["left_gripper_cmd"] = left_g
            comp["right_gripper_cmd"] = right_g
            action_tensor = torch.tensor(
                [
                    float(left_delta[0]),
                    float(left_delta[1]),
                    float(left_delta[2]),
                    float(left_rot_delta[0]),
                    float(left_rot_delta[1]),
                    float(left_rot_delta[2]),
                    left_g,
                    float(right_delta[0]),
                    float(right_delta[1]),
                    float(right_delta[2]),
                    float(right_rot_delta[0]),
                    float(right_rot_delta[1]),
                    float(right_rot_delta[2]),
                    right_g,
                ],
                dtype=torch.float32,
            )
            self._prev_left_gripper = left_gripper
            self._prev_right_gripper = right_gripper
        else:
            action_tensor = torch.tensor(
                [
                    float(left_delta[0]),
                    float(left_delta[1]),
                    float(left_delta[2]),
                    float(left_rot_delta[0]),
                    float(left_rot_delta[1]),
                    float(left_rot_delta[2]),
                    float(right_delta[0]),
                    float(right_delta[1]),
                    float(right_delta[2]),
                    float(right_rot_delta[0]),
                    float(right_rot_delta[1]),
                    float(right_rot_delta[2]),
                ],
                dtype=torch.float32,
            )

        if isinstance(teleop_action, dict):
            comp["teleop_action_raw"] = teleop_action
        comp["teleop_action"] = action_tensor
        comp["teleop_delta_clipped"] = clipped
        comp["teleop_delta_max_abs"] = pre_clip_max_abs
        new_transition[TransitionKey.COMPLEMENTARY_DATA] = comp

        self._prev_left_pos = left_pos.copy()
        self._prev_right_pos = right_pos.copy()
        self._prev_left_rot = left_rot.copy()
        self._prev_right_rot = right_rot.copy()
        return new_transition

    def reset(self) -> None:
        self._prev_left_pos = None
        self._prev_right_pos = None
        self._prev_left_rot = None
        self._prev_right_rot = None
        self._prev_left_gripper = None
        self._prev_right_gripper = None

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        return features
