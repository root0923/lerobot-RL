# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import abc
from dataclasses import dataclass, field, fields
from typing import Any

import draccus 
"""draccus 是一个轻量、易用的命令行参数 + 配置文件一体化解析库，基于 Python 标准库dataclasses实现，
核心解决了「传统 argparse 解析命令行参数繁琐」「命令行参数与配置文件解耦维护麻烦」的问题，让你用定义数据类的方式，
一次性搞定命令行参数解析、配置文件加载（YAML/JSON）、参数默认值 / 校验，还支持配置文件与命令行参数的优先级覆盖，
是工程化项目中替代 argparse、hydra（轻量场景）的优质选择。

draccus 的所有功能都围绕「用 dataclass 定义配置，一键解析多源参数」

无需像argparse那样逐行添加add_argument，只需用 Python 3.7 + 的dataclasses.dataclass定义参数结构，draccus 会自动将数据类的字段映射为命令行参数，
支持所有基础数据类型（str/int/float/bool/list 等）和嵌套数据类（应对复杂层级配置）

1 示例基础定义：
from dataclasses import dataclass
import draccus

@dataclass
class TrainConfig:
    epochs: int = 10  # 训练轮数，默认值10
    lr: float = 0.001 # 学习率，默认值0.001
    use_gpu: bool = True # 是否使用GPU，默认True
    dataset: str = "cifar10" # 数据集名称

if __name__ == "__main__":
    cfg = draccus.parse(config_class=TrainConfig)
    print(cfg) # 解析后直接得到数据类实例，可通过.访问字段

命令行运行时直接传参，语法和 argparse 一致：
python train.py --epochs 20 --lr 0.0001 --use_gpu False

2 定义好的 dataclass 可以直接加载 YAML/JSON 配置文件，无需额外写配置解析逻辑，配置文件的结构只需和数据类一致（支持嵌套）

示例：
# config.yaml
epochs: 20
lr: 0.0001
use_gpu: False
dataset: "cifar100"
运行时加载配置文件：
python train.py --config config.yaml

3 支持嵌套数据类（复杂层级配置）
示例嵌套配置：
from dataclasses import dataclass
import draccus

@dataclass
class ModelConfig:
    model_name: str = "resnet50"
    hidden_dim: int = 2048

@dataclass
class TrainConfig:
    epochs: int = 10
    model: ModelConfig = ModelConfig() # 嵌套模型配置

if __name__ == "__main__":
    cfg = draccus.parse(TrainConfig)
    print(cfg.model.model_name) # 访问嵌套字段

对应的train_config.yaml（嵌套结构）：
epochs: 30
model:
  model_name: vit
  hidden_dim: 768
"""

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.robots import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.utils.constants import (
    ACTION,
    LIBERO_KEY_EEF_MAT,
    LIBERO_KEY_EEF_POS,
    LIBERO_KEY_EEF_QUAT,
    LIBERO_KEY_GRIPPER_QPOS,
    LIBERO_KEY_GRIPPER_QVEL,
    LIBERO_KEY_JOINTS_POS,
    LIBERO_KEY_JOINTS_VEL,
    LIBERO_KEY_PIXELS_AGENTVIEW,
    LIBERO_KEY_PIXELS_EYE_IN_HAND,
    OBS_ENV_STATE,
    OBS_IMAGE,
    OBS_IMAGES,
    OBS_STATE,
)


@dataclass
class EnvConfig(draccus.ChoiceRegistry, abc.ABC):
    task: str | None = None
    fps: int = 30
    features: dict[str, PolicyFeature] = field(default_factory=dict)
    features_map: dict[str, str] = field(default_factory=dict)
    max_parallel_tasks: int = 1
    disable_env_checker: bool = True

    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)

    @property
    def package_name(self) -> str:
        """Package name to import if environment not found in gym registry"""
        return f"gym_{self.type}"

    @property
    def gym_id(self) -> str:
        """ID string used in gym.make() to instantiate the environment"""
        return f"{self.package_name}/{self.task}"

    @property
    @abc.abstractmethod
    def gym_kwargs(self) -> dict:
        raise NotImplementedError()


@dataclass
class HubEnvConfig(EnvConfig):
    """Base class for environments that delegate creation to a hub-hosted make_env.

    Hub environments download and execute remote code from the HF Hub.
    The hub_path points to a repository containing an env.py with a make_env function.
    """

    hub_path: str | None = None  # required: e.g., "username/repo" or "username/repo@branch:file.py"

    @property
    def gym_kwargs(self) -> dict:
        # Not used for hub environments - the hub's make_env handles everything
        return {}


@EnvConfig.register_subclass("aloha")
@dataclass
class AlohaEnv(EnvConfig):
    task: str | None = "AlohaInsertion-v0"
    fps: int = 50
    episode_length: int = 400
    obs_type: str = "pixels_agent_pos"
    observation_height: int = 480
    observation_width: int = 640
    render_mode: str = "rgb_array"
    features: dict[str, PolicyFeature] = field(
        default_factory=lambda: {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(14,)),
        }
    )
    features_map: dict[str, str] = field(
        default_factory=lambda: {
            ACTION: ACTION,
            "agent_pos": OBS_STATE,
            "top": f"{OBS_IMAGE}.top",
            "pixels/top": f"{OBS_IMAGES}.top",
        }
    )

    def __post_init__(self):
        if self.obs_type == "pixels":
            self.features["top"] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
            )
        elif self.obs_type == "pixels_agent_pos":
            self.features["agent_pos"] = PolicyFeature(type=FeatureType.STATE, shape=(14,))
            self.features["pixels/top"] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
            )

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "max_episode_steps": self.episode_length,
        }


@EnvConfig.register_subclass("pusht")
@dataclass
class PushtEnv(EnvConfig):
    task: str | None = "PushT-v0"
    fps: int = 10
    episode_length: int = 300
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    visualization_width: int = 384
    visualization_height: int = 384
    observation_height: int = 384
    observation_width: int = 384
    features: dict[str, PolicyFeature] = field(
        default_factory=lambda: {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
            "agent_pos": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        }
    )
    features_map: dict[str, str] = field(
        default_factory=lambda: {
            ACTION: ACTION,
            "agent_pos": OBS_STATE,
            "environment_state": OBS_ENV_STATE,
            "pixels": OBS_IMAGE,
        }
    )

    def __post_init__(self):
        if self.obs_type == "pixels_agent_pos":
            self.features["pixels"] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
            )
        elif self.obs_type == "environment_state_agent_pos":
            self.features["environment_state"] = PolicyFeature(type=FeatureType.ENV, shape=(16,))

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "visualization_width": self.visualization_width,
            "visualization_height": self.visualization_height,
            "max_episode_steps": self.episode_length,
        }


@dataclass
class ImagePreprocessingConfig:
    crop_params_dict: dict[str, tuple[int, int, int, int]] | None = None
    resize_size: tuple[int, int] | None = None


@dataclass
class RewardClassifierConfig:
    """Configuration for reward classification."""

    pretrained_path: str | None = None # 奖励分类器的预训练模型路径
    success_threshold: float = 0.5 # 判断成功阈值
    success_reward: float = 1.0 # 对应成功的episode的奖励值


@dataclass
class InverseKinematicsConfig:
    """Configuration for inverse kinematics processing."""

    urdf_path: str | None = None # URDF 文件路径
    target_frame_name: str | None = None # 末端执行器的坐标系名称
    end_effector_bounds: dict[str, list[float]] | None = None # 末端执行器的位置和旋转范围
    end_effector_step_sizes: dict[str, float] | None = None # 末端执行器在每个轴的步长


@dataclass
class ObservationConfig:
    """Configuration for observation processing."""

    add_joint_velocity_to_observation: bool = False # 是否将关节速度添加到观测中
    add_current_to_observation: bool = False # 是否将电机当前状态添加到观测中
    display_cameras: bool = False # 执行过程中是否显示相机图像


@dataclass
class GripperConfig:
    """Configuration for gripper control and penalties."""

    use_gripper: bool = True # 是否使用夹爪
    gripper_penalty: float = 0.0 # 错误使用夹爪的惩罚


@dataclass
class ResetConfig:
    """Configuration for environment reset behavior."""

    fixed_reset_joint_positions: Any | None = None # 重置时关节的初始位置
    reset_time_s: float = 5.0 # 等待重置完成时间（秒）
    control_time_s: float = 20.0 # 每个episode的最大持续时间（秒）
    terminate_on_success: bool = True # 是否在成功时终止


@dataclass
class HILSerlProcessorConfig:
    """Configuration for environment processing pipeline."""

    control_mode: str = "gamepad" # 控制模式
    observation: ObservationConfig | None = None # 观测处理配置
    image_preprocessing: ImagePreprocessingConfig | None = None # 图像预处理（裁剪和变换尺寸）配置
    gripper: GripperConfig | None = None # 夹爪和惩罚配置
    reset: ResetConfig | None = None # 环境重置和时间配置
    inverse_kinematics: InverseKinematicsConfig | None = None # 逆运动学配置
    reward_classifier: RewardClassifierConfig | None = None # 奖励分类器配置
    max_gripper_pos: float | None = 100.0 # 夹爪最大位置

""""
@EnvConfig.register_subclass(name="gym_manipulator") :
draccus 库提供的功能（ EnvConfig 继承自 draccus.ChoiceRegistry ）
作用：用 : 将 HILSerlRobotEnvConfig 类注册为 EnvConfig 的一个子类选项，并赋予它一个名字 "gym_manipulator"
意义 : 当你在命令行运行脚本时（例如 python train.py env=gym_manipulator ），系统会自动根据这个名字找到并加载这个类作为配置。这实现了多态配置

@dataclass :
- 这是 Python 标准库 dataclasses 的装饰器。
- 作用 : 自动为类生成 __init__ , __repr__ , __eq__ 等常用方法。你只需要定义变量，不需要手写构造函数。
"""
@EnvConfig.register_subclass(name="gym_manipulator")
@dataclass
class HILSerlRobotEnvConfig(EnvConfig): 
# - 继承 : 它继承自 EnvConfig ，这意味着它拥有父类的所有通用配置项（如 fps , task , features 等）。
#- 用途 : 专门用于配置 "HILSerlRobotEnv" 这种类型的环境。
    """Configuration for the HILSerlRobotEnv environment."""

    # 字段定义 (Fields)
    """
    - robot: RobotConfig | None = None :
    - 用于配置物理机器人的参数（如机器人类型、IP 地址等）。类型是 RobotConfig 。
    - 默认值为 None 。
    - teleop: TeleoperatorConfig | None = None :
    - 用于配置遥操作设备（如手柄、VR 控制器）。类型是 TeleoperatorConfig 。
    - 默认值为 None 。
    """
    robot: RobotConfig | None = None 
    """
    - | (管道符) : 这是 Python 3.10+ 引入的 联合类型 (Union Type) 写法。它等同于“或者”。
    - 在旧版本 Python (3.9及以下) 中，这通常写成 Union[RobotConfig, None] 。
    - None : 表示这个变量也可以是空值 ( None )。
    - 综合含义 : robot 这个变量，要么是一个 RobotConfig 对象，要么是 None （空）。
    """
    teleop: TeleoperatorConfig | None = None
    processor: HILSerlProcessorConfig = field(default_factory=HILSerlProcessorConfig) 
    # 这确保了每个 HILSerlRobotEnvConfig 实例都有自己独立的 processor 配置对象，互不干扰。
    # 在 Python 中， 永远不要使用可变对象（如 list, dict, class instance）作为默认参数值 。
    # @dataclass
    # class MyConfig:
    #     # 危险！所有 MyConfig 实例会共享同一个 processor 对象！
    #     # 修改一个实例的 processor，会影响所有其他实例。
    #     processor: ProcessorConfig = ProcessorConfig()
    """"
    processor: HILSerlProcessorConfig = field(default_factory=HILSerlProcessorConfig) :
    - 核心配置 : 配置数据处理流程。 HILSerlProcessorConfig (定义在 L230 ) 包含了图像预处理、奖励分类器、逆运动学等详细设置。
    - field(default_factory=...) : 这是一个标准的 dataclass 用法。它表示如果初始化时没有提供 processor 参数，
    就会调用 HILSerlProcessorConfig() 创建一个新的默认实例。 注意 ：不能直接写 = HILSerlProcessorConfig() ，因为这会导致所有实例共享同一个对象。
    """

    #- 给这个环境配置起的一个默认名称。
    name: str = "real_robot"


    """
    gym_kwargs :
    - 这是对父类 EnvConfig 中抽象属性的具体实现。
    - 功能 : 通常用于在使用 gym.make() 创建 Gym 环境时传递额外的关键字参数（kwargs）。
    - 实现 : 这里返回空字典 {} ，说明创建这个特定的 "gym_manipulator" 环境时，不需要通过 gym.make 传递额外的参数，或者参数是通过其他方式（如 processor ）传递的。
    """
    @property
    def gym_kwargs(self) -> dict:
        return {}


@EnvConfig.register_subclass("libero")
@dataclass
class LiberoEnv(EnvConfig):
    task: str = "libero_10"  # can also choose libero_spatial, libero_object, etc.
    task_ids: list[int] | None = None
    fps: int = 30
    episode_length: int | None = None
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    camera_name: str = "agentview_image,robot0_eye_in_hand_image"
    init_states: bool = True
    camera_name_mapping: dict[str, str] | None = None
    observation_height: int = 360
    observation_width: int = 360
    features: dict[str, PolicyFeature] = field(
        default_factory=lambda: {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        }
    )
    features_map: dict[str, str] = field(
        default_factory=lambda: {
            ACTION: ACTION,
            LIBERO_KEY_EEF_POS: f"{OBS_STATE}.eef_pos",
            LIBERO_KEY_EEF_QUAT: f"{OBS_STATE}.eef_quat",
            LIBERO_KEY_EEF_MAT: f"{OBS_STATE}.eef_mat",
            LIBERO_KEY_GRIPPER_QPOS: f"{OBS_STATE}.gripper_qpos",
            LIBERO_KEY_GRIPPER_QVEL: f"{OBS_STATE}.gripper_qvel",
            LIBERO_KEY_JOINTS_POS: f"{OBS_STATE}.joint_pos",
            LIBERO_KEY_JOINTS_VEL: f"{OBS_STATE}.joint_vel",
            LIBERO_KEY_PIXELS_AGENTVIEW: f"{OBS_IMAGES}.image",
            LIBERO_KEY_PIXELS_EYE_IN_HAND: f"{OBS_IMAGES}.image2",
        }
    )
    control_mode: str = "relative"  # or "absolute"

    def __post_init__(self):
        if self.obs_type == "pixels":
            self.features[LIBERO_KEY_PIXELS_AGENTVIEW] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
            )
            self.features[LIBERO_KEY_PIXELS_EYE_IN_HAND] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
            )
        elif self.obs_type == "pixels_agent_pos":
            self.features[LIBERO_KEY_PIXELS_AGENTVIEW] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
            )
            self.features[LIBERO_KEY_PIXELS_EYE_IN_HAND] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
            )
            self.features[LIBERO_KEY_EEF_POS] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(3,),
            )
            self.features[LIBERO_KEY_EEF_QUAT] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(4,),
            )
            self.features[LIBERO_KEY_EEF_MAT] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(3, 3),
            )
            self.features[LIBERO_KEY_GRIPPER_QPOS] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(2,),
            )
            self.features[LIBERO_KEY_GRIPPER_QVEL] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(2,),
            )
            self.features[LIBERO_KEY_JOINTS_POS] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(7,),
            )
            self.features[LIBERO_KEY_JOINTS_VEL] = PolicyFeature(
                type=FeatureType.STATE,
                shape=(7,),
            )
        else:
            raise ValueError(f"Unsupported obs_type: {self.obs_type}")

    @property
    def gym_kwargs(self) -> dict:
        kwargs: dict[str, Any] = {"obs_type": self.obs_type, "render_mode": self.render_mode}
        if self.task_ids is not None:
            kwargs["task_ids"] = self.task_ids
        return kwargs


@EnvConfig.register_subclass("metaworld")
@dataclass
class MetaworldEnv(EnvConfig):
    task: str = "metaworld-push-v2"  # add all tasks
    fps: int = 80
    episode_length: int = 400
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    multitask_eval: bool = True
    features: dict[str, PolicyFeature] = field(
        default_factory=lambda: {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(4,)),
        }
    )
    features_map: dict[str, str] = field(
        default_factory=lambda: {
            "action": ACTION,
            "agent_pos": OBS_STATE,
            "top": f"{OBS_IMAGE}",
            "pixels/top": f"{OBS_IMAGE}",
        }
    )

    def __post_init__(self):
        if self.obs_type == "pixels":
            self.features["top"] = PolicyFeature(type=FeatureType.VISUAL, shape=(480, 480, 3))

        elif self.obs_type == "pixels_agent_pos":
            self.features["agent_pos"] = PolicyFeature(type=FeatureType.STATE, shape=(4,))
            self.features["pixels/top"] = PolicyFeature(type=FeatureType.VISUAL, shape=(480, 480, 3))

        else:
            raise ValueError(f"Unsupported obs_type: {self.obs_type}")

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
        }


@EnvConfig.register_subclass("isaaclab_arena")
@dataclass
class IsaaclabArenaEnv(HubEnvConfig):
    hub_path: str = "nvidia/isaaclab-arena-envs"
    episode_length: int = 300
    num_envs: int = 1
    embodiment: str | None = "gr1_pink"
    object: str | None = "power_drill"
    mimic: bool = False
    teleop_device: str | None = None
    seed: int | None = 42
    device: str | None = "cuda:0"
    disable_fabric: bool = False
    enable_cameras: bool = False
    headless: bool = False
    enable_pinocchio: bool = True
    environment: str | None = "gr1_microwave"
    task: str | None = "Reach out to the microwave and open it."
    state_dim: int = 54
    action_dim: int = 36
    camera_height: int = 512
    camera_width: int = 512
    video: bool = False
    video_length: int = 100
    video_interval: int = 200
    # Comma-separated keys, e.g., "robot_joint_pos,left_eef_pos"
    state_keys: str = "robot_joint_pos"
    # Comma-separated keys, e.g., "robot_pov_cam_rgb,front_cam_rgb"
    # Set to None or "" for environments without cameras
    camera_keys: str | None = None
    features: dict[str, PolicyFeature] = field(default_factory=dict)
    features_map: dict[str, str] = field(default_factory=dict)
    kwargs: dict | None = None

    def __post_init__(self):
        if self.kwargs:
            # dynamically convert kwargs to fields in the dataclass
            # NOTE! the new fields will not bee seen by the dataclass repr
            field_names = {f.name for f in fields(self)}
            for key, value in self.kwargs.items():
                if key not in field_names and key != "kwargs":
                    setattr(self, key, value)
            self.kwargs = None

        # Set action feature
        self.features[ACTION] = PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))
        self.features_map[ACTION] = ACTION

        # Set state feature
        self.features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(self.state_dim,))
        self.features_map[OBS_STATE] = OBS_STATE

        # Add camera features for each camera key
        if self.enable_cameras and self.camera_keys:
            for cam_key in self.camera_keys.split(","):
                cam_key = cam_key.strip()
                if cam_key:
                    self.features[cam_key] = PolicyFeature(
                        type=FeatureType.VISUAL,
                        shape=(self.camera_height, self.camera_width, 3),
                    )
                    self.features_map[cam_key] = f"{OBS_IMAGES}.{cam_key}"

    @property
    def gym_kwargs(self) -> dict:
        return {}
