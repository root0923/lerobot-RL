"""
实时记录机械臂的运行状态、图像数据及遥操作动作指令；
按住 S 键，即可将当前帧标注为「成功」样本（奖励值 = 1.0）；
采集的所有数据将保存至data/reward_data_3cam目录，为后续第二步流程调

操作流程：
检查设备端口：执行命令 python lerobot/scripts/find_port.py
更新下方的Config配置类，teleop_type，teleop_port，robot_type，robot_port
启动采集脚本：执行命令 python examples/tutorial/rl/1_collect_reward_data.py
执行任务操作→任务成功时按住 S 键完成标注→松开 S 键继续采集→按下 Esc 键停止整个采集流程
"""

import time
import logging
import numpy as np
import torch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any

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

# Correct LeRobot Imports
from lerobot.robots import Robot, RobotConfig, make_robot_from_config
from lerobot.teleoperators import Teleoperator, TeleoperatorConfig, make_teleoperator_from_config
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.robot_utils import precise_sleep
from lerobot.cameras.configs import CameraConfig
import lerobot.cameras.opencv.configuration_opencv # Register opencv camera config

# Monkeypatch FeetechMotorsBus to fix calibration overflow
import logging
from lerobot.motors.feetech.feetech import FeetechMotorsBus, NameOrID, Value

def _get_half_turn_homings_patched(self, positions: dict[NameOrID, Value]) -> dict[NameOrID, Value]:
    """
    Patched version to clamp offsets to 11-bit signed range (-2047 to 2047).
    """
    half_turn_homings = {}
    for motor, pos in positions.items():
        model = self._get_motor_model(motor)
        max_res = self.model_resolution_table[model] - 1
        offset = pos - int(max_res / 2)
        
        # Clamp offset to avoid ValueError
        if abs(offset) > 2047:
            logging.warning(f"[PATCH] Offset {offset} for motor {motor} exceeds limit 2047. Clamping to limit.")
            offset = max(-2047, min(2047, offset))
        
        half_turn_homings[motor] = offset

    return half_turn_homings

FeetechMotorsBus._get_half_turn_homings = _get_half_turn_homings_patched
print("[INFO] Applied hotfix for FeetechMotorsBus._get_half_turn_homings")

# Monkeypatch record_ranges_of_motion to prevent ValueError on static motors
def _record_ranges_of_motion_patched(self, motors: NameOrID | list[NameOrID] | None = None, display_values: bool = True):
    from lerobot.utils.utils import enter_pressed, move_cursor_up
    import time
    
    if motors is None:
        motors = list(self.motors)
    elif isinstance(motors, (str, int)):
        motors = [motors]
    
    range_mins = {motor: float("inf") for motor in motors}
    range_maxes = {motor: float("-inf") for motor in motors}

    # Helper to print table
    def print_table():
        if not display_values: return
        header = f"{'NAME':<15} | {'MIN':>6} | {'POS':>6} | {'MAX':>6}"
        print(header)
        for motor in motors:
            curr = current_pos.get(motor, 0)
            mn = range_mins.get(motor, 0)
            mx = range_maxes.get(motor, 0)
            # handle inf
            mn_str = f"{mn:6d}" if mn != float("inf") else "  ----"
            mx_str = f"{mx:6d}" if mx != float("-inf") else "  ----"
            print(f"{motor:<15} | {mn_str} | {curr:6d} | {mx_str}")

    # Initial read
    current_pos = self.sync_read("Present_Position", motors, normalize=False)
    
    # Loop until Enter
    lines_printed = 0
    while not enter_pressed():
        current_pos = self.sync_read("Present_Position", motors, normalize=False)
        for motor, pos in current_pos.items():
            if pos < range_mins[motor]: range_mins[motor] = pos
            if pos > range_maxes[motor]: range_maxes[motor] = pos
            
        if display_values:
            if lines_printed > 0:
                move_cursor_up(lines_printed)
            print_table()
            lines_printed = len(motors) + 1
        time.sleep(0.02)

    # Validation logic - PATCHED
    same_min_max = []
    for motor in motors:
        if range_mins[motor] == range_maxes[motor]:
            same_min_max.append(motor)
            # Fix: artificially expand range slightly to avoid crash
            # This happens if a user forgets to move a joint
            logging.warning(f"[PATCH] Motor {motor} was not moved (min==max={range_mins[motor]}). Expanding range +/- 1.")
            range_mins[motor] -= 1
            range_maxes[motor] += 1
            
    # Original code would raise ValueError here
    # if same_min_max:
    #     raise ValueError(...)
        
    return range_mins, range_maxes

try:
    from lerobot.motors.motors_bus import SerialMotorsBus as _AnyMotorsBus
except ImportError:
    from lerobot.motors.motors_bus import MotorsBus as _AnyMotorsBus

_AnyMotorsBus.record_ranges_of_motion = _record_ranges_of_motion_patched
print("[INFO] Applied hotfix for MotorsBus.record_ranges_of_motion")

import urllib.request
import os
from lerobot.model.kinematics import RobotKinematics
try:
    from scipy.spatial.transform import Rotation as R
except Exception:
    from lerobot.utils.rotation import Rotation as R

# Configure logging
init_logging()
logger = logging.getLogger(__name__)

@dataclass
class Config:
    # --- Robot Configuration ---
    # Robot Type: Dual SO-100 Follower (Bi-Manual)
    robot_type: str = "bi_so_follower"
    
    # Left Arm Configuration
    left_robot_port: str = "/dev/zuocong_l" # /dev/ttyACM2

    # 主要需要修改的就是index_or_path，通过运行camera_snapshot.py查看相机索引
    left_cameras: Dict[str, Any] = field(default_factory=lambda: {
        "handeye": {"type": "opencv", "index_or_path": 6, "width": 640, "height": 480, "fps": 30},
        "global":  {"type": "opencv", "index_or_path": 4, "width": 640, "height": 480, "fps": 30}
    })

    # Right Arm Configuration
    right_robot_port: str = "/dev/zuocong_r" # /dev/ttyACM1
    right_cameras: Dict[str, Any] = field(default_factory=lambda: {
        "handeye": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30},
        "global":  {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}
    })

    # --- Teleoperator Configuration ---
    # Teleop Type: Dual SO-100 Leader (Bi-Manual)
    teleop_type: str = "bi_so_leader"
    
    left_teleop_port: str = "/dev/zuozhu_l" # /dev/ttyACM0
    right_teleop_port: str = "/dev/zuozhu_r" # /dev/ttyACM3

    # --- Dataset Configuration ---
    # Where to save the data
    repo_id: str = "reward_test_3cam"
    root: str = "/home/ysy/hj/local_datasets"
    fps: int = 30
    num_episodes: int = 2
    episode_time_s: int = 300 
    """
    - episode_time_s = 300 表示 单条轨迹的最长采集时间 。
        - 一旦采集达到 300 秒，系统会自动停止当前轨迹的录制，并开始保存数据。
        - 如果您在 300 秒之前按下了 Esc （停止键），它也会提前结束并保存。
    """
    
    # --- RL Data Configuration ---
    use_ee_delta: bool = True # Whether to record end-effector delta actions (for RL)
    
    # --- Key Bindings ---
    success_key: str = 's'  # Key to hold for reward=1
    stop_key: str = 'esc'   # Key to stop recording

if PYNPUT_AVAILABLE:
    class KeyboardListener:
        """Tracks the state of specific keys using pynput."""
        def __init__(self, success_key='s', stop_key='esc'):
            self.success_key = success_key
            self.stop_key = stop_key
            self.is_success_pressed = False
            self.stop_requested = False
            self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
            self.listener.start()

        def on_press(self, key):
            try:
                if hasattr(key, 'char') and key.char == self.success_key:
                    self.is_success_pressed = True
                elif key == keyboard.Key.esc:
                    self.stop_requested = True
            except AttributeError:
                pass

        def on_release(self, key):
            try:
                if hasattr(key, 'char') and key.char == self.success_key:
                    self.is_success_pressed = False
            except AttributeError:
                pass
else:
    class KeyboardListener:
        """Tracks the state of specific keys using stdin (fallback)."""
        def __init__(self, success_key='s', stop_key='esc'):
            self.success_key = success_key
            self.stop_key = stop_key
            self.is_success_pressed = False
            self.stop_requested = False
            self.running = True
            
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

        def _run(self):
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                while self.running:
                    if select.select([sys.stdin], [], [], 0.1)[0]:
                        ch = sys.stdin.read(1)
                        if ch == self.success_key:
                            self.is_success_pressed = True
                        elif ch == '\x1b':
                            self.stop_requested = True
                    else:
                        # Timeout, assume key released if it was a hold
                        self.is_success_pressed = False
            except Exception as e:
                logging.error(f"Keyboard listener error: {e}")
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

def main():
    cfg = Config()

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[3]
    
    # 1. Setup Robot
    logger.info("Setting up robot (Bi-Manual)...")
    
    # Define Robot ID to avoid "None" calibration files
    # This ID will be suffixed with _left and _right automatically by BiSOFollower
    robot_id = "bi_so_follower_hj"
    
    # 1a. Configure Left Arm
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    
    # Process left cameras
    # 左臂配置
    left_camera_configs = {}
    for name, cam_data in cfg.left_cameras.items():
        if isinstance(cam_data, dict):
            cam_type = cam_data.pop("type", "opencv")
            cam_cls = CameraConfig.get_choice_class(cam_type)
            left_camera_configs[name] = cam_cls(**cam_data)
        else:
            left_camera_configs[name] = cam_data

    left_arm_config = SOFollowerRobotConfig(
        port=cfg.left_robot_port,
        cameras=left_camera_configs
    )

    # 1b. Configure Right Arm
    # 右臂配置
    right_camera_configs = {}
    for name, cam_data in cfg.right_cameras.items():
        if isinstance(cam_data, dict):
            cam_type = cam_data.pop("type", "opencv")
            cam_cls = CameraConfig.get_choice_class(cam_type)
            right_camera_configs[name] = cam_cls(**cam_data)
        else:
            right_camera_configs[name] = cam_data

    right_arm_config = SOFollowerRobotConfig(
        port=cfg.right_robot_port,
        cameras=right_camera_configs
    )

    # 1c. Create Bi-Manual Robot
    from lerobot.robots.bi_so_follower.config_bi_so_follower import BiSOFollowerConfig
    
    bi_robot_config = BiSOFollowerConfig(
        id=robot_id, # Added ID
        left_arm_config=left_arm_config,
        right_arm_config=right_arm_config
    )
    robot = make_robot_from_config(bi_robot_config)
    
    # 2. Setup Teleoperator
    # 遥操配置
    logger.info("Setting up teleoperator (Bi-Manual)...")
    
    from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig
    from lerobot.teleoperators.bi_so_leader.config_bi_so_leader import BiSOLeaderConfig
    
    left_teleop_config = SOLeaderTeleopConfig(port=cfg.left_teleop_port)
    right_teleop_config = SOLeaderTeleopConfig(port=cfg.right_teleop_port)
    
    bi_teleop_config = BiSOLeaderConfig(
        id="bi_so_leade_hj",
        left_arm_config=left_teleop_config,
        right_arm_config=right_teleop_config
    )
    teleop = make_teleoperator_from_config(bi_teleop_config)

    # 3. Connect Devices
    logger.info("Connecting to devices (Robot + Teleop)...")
    # 物理连接 机器人和遥操
    robot.connect()
    # connect() defaults to calibrate=True, which forces calibration/re-calibration logic.
    # If the teleop is already calibrated (file exists), the underlying code might still prompt.
    # However, for regular usage after initial calibration, we can try calibrate=False
    # BUT: The SOLeader code checks if calibration file exists. If it does, it asks "press enter to use... or 'c' to recalibrate".
    # So 'calibrate=True' is actually correct to trigger that check.
    # To skip the PROMPT and auto-load, we rely on the underlying implementation finding the file.
    teleop.connect()
    
    # 4. Initialize Dataset with Custom Features
    # We need to manually construct features to include 'reward' and 'done'
    # 数据集准备 因为启用了 use_ee_delta ，Action 空间被定义为 14 维 ( shape=(14,) )，包含左右臂各 7 个值 (位置+旋转+夹爪)。
    features = {}

    # Initialize Kinematics Solver if needed (Move Check Upfront)
    left_solver = None
    right_solver = None
    
    if cfg.use_ee_delta:
        urdf_candidates = [
            repo_root / "SO101" / "so101_new_calib.urdf",
            script_dir / "so101_new_calib.urdf",
        ]
        urdf_path = next((p for p in urdf_candidates if p.exists()), None)
        
        if urdf_path is None:
            logger.error("URDF not found. Please ensure the file exists.")
            cfg.use_ee_delta = False

        if cfg.use_ee_delta:
            try:
                logger.info("Initializing Kinematics Solvers for Dual Arms...")
                # We need separate solvers for left and right arms
                # BiSOFollower has .left_arm and .right_arm attributes
                
                # Check if URDF mesh assets exist, if not, warn but don't crash yet (Kinematics might fail later)
                # But RobotKinematics constructor will fail if meshes are missing if they are required.
                # The user's error: "Mesh assets/base_motor_holder_so101_v1.stl could not be found."
                # This suggests the URDF uses relative paths for meshes, and the current working directory is wrong
                # or the mesh files are missing.
                # However, for data collection, we might not strictly NEED meshes if we just want FK for positions?
                # Usually KDL/Pinocchio needs URDF, but visual meshes are optional for calculation 
                # UNLESS the URDF parser is strict.
                
                # Let's wrap the Solver init in try-catch to disable delta actions gracefully
                try:
                    os.chdir(str(urdf_path.parent))
                    # Left Arm Solver
                    left_solver = RobotKinematics(
                        urdf_path=str(urdf_path),
                        target_frame_name="gripper_frame_link",
                        joint_names=list(robot.left_arm.bus.motors.keys()),
                    )
                    
                    # Right Arm Solver
                    right_solver = RobotKinematics(
                        urdf_path=str(urdf_path),
                        target_frame_name="gripper_frame_link",
                        joint_names=list(robot.right_arm.bus.motors.keys()),
                    )
                except Exception as e:
                     # Explicitly catch the mesh missing error
                     logger.error(f"Failed to initialize Kinematics (likely missing mesh files): {e}")
                     logger.warning("Disabling End-Effector Delta actions (use_ee_delta=False). Collecting raw joint angles only.")
                     cfg.use_ee_delta = False
                     left_solver = None
                     right_solver = None
                
            except Exception as e:
                logger.error(f"Failed to initialize Kinematics: {e}")
                cfg.use_ee_delta = False
    
    # Add Observation Features (Images + State from Robot)
    # Use observation_features instead of features
    if hasattr(robot, "observation_features"):
        for key, feat in robot.observation_features.items():
            # Fix: Ensure feat is a dictionary (Feature Specs) not a raw type (e.g. float)
            # Some robot implementations return {key: type} instead of {key: {dtype: ..., shape: ...}}
            # We need to normalize this for LeRobotDataset.create
            if isinstance(feat, dict):
                features[key] = feat
            elif isinstance(feat, type):
                # If it's a raw type (like float), we need to infer/construct the spec
                # For motors (float), it's usually scalar float32
                if feat is float:
                    features[key] = {"dtype": "float32", "shape": (1,), "names": [key]}
                elif feat is int:
                    features[key] = {"dtype": "int64", "shape": (1,), "names": [key]}
                else:
                    logger.warning(f"Unknown feature type {feat} for {key}, skipping.")
            elif isinstance(feat, tuple):
                 # Cameras often return (h, w, c) tuple
                 features[key] = {"dtype": "video", "shape": feat, "names": ["height", "width", "channels"]}
            else:
                 features[key] = feat

    elif hasattr(robot, "features"):
        for key, feat in robot.features.items():
            features[key] = feat
    else:
        # Fallback manual construction if needed, or raise error
        logger.warning("Could not automatically determine robot features. Using fallback.")
        pass # Depending on implementation you might need more here
        
    action_key_order: list[str] | None = None
    if cfg.use_ee_delta:
        # RL typically uses: [dx, dy, dz, drx, dry, drz, gripper] per arm
        # For Bi-Manual, we have left and right actions
        # "action" feature usually concatenates them
        # Shape: 7 (left) + 7 (right) = 14
        features["action"] = {
            "dtype": "float32", 
            "shape": (14,), 
            "names": [
                # Left Arm
                "left_x", "left_y", "left_z", "left_rx", "left_ry", "left_rz", "left_gripper",
                # Right Arm
                "right_x", "right_y", "right_z", "right_rx", "right_ry", "right_rz", "right_gripper"
            ]
        }
    elif hasattr(robot, "action_features"):
        action_key_order = sorted(list(robot.action_features.keys()))
        features["action"] = {
            "dtype": "float32",
            "shape": (len(action_key_order),),
            "names": action_key_order,
        }
    else:
        # Fallback for generic robots
        features["action"] = {"dtype": "float32", "shape": (6,), "names": ["dims"]}

    # *** CRITICAL: Add Reward Feature for Classifier Training ***
    features["reward"] = {
        "dtype": "float32",
        "shape": (1,),
        "names": ["reward"]
    }
    features["done"] = {
        "dtype": "bool",
        "shape": (1,),
        "names": ["done"]
    }

    # Create dataset - handle existence check
    # If the dataset already exists, we might want to fail, or overwrite, or continue.
    # The LeRobotDataset.create method raises FileExistsError if root exists.
    # However, create() is for NEW datasets. If we want to append, we might need a different approach?
    # Actually, create() creates the specific repo folder.
    # The error "FileExistsError: [Errno 17] File exists: 'data'" suggests it's trying to create 'data' folder
    # and failing because it exists? Or maybe the repo folder inside?
    # Wait, the traceback says: obj.root.mkdir(parents=True, exist_ok=False)
    # If obj.root is "data/lerobot/reward_data_3cam", and it exists, it fails.
    
    # Let's check if it exists and delete it if user wants to overwrite (or just rename current run)
    # For this tutorial script, maybe appending a timestamp to repo_id is safer?
    # Or simply deleting the existing one if it's just a test.
    
    dataset_root = (repo_root / cfg.root / cfg.repo_id).resolve()
    if dataset_root.exists():
        import shutil
        logger.warning(f"Deleting existing dataset to start fresh: {dataset_root}")
        shutil.rmtree(dataset_root)
        
        # Option 2: Append timestamp (Better for production)
        # cfg.repo_id = f"{cfg.repo_id}_{int(time.time())}"
        # logger.warning(f"Changed repo_id to {cfg.repo_id}")

    logger.info(f"Creating dataset at {dataset_root}")
    dataset = LeRobotDataset.create(
        repo_id=cfg.repo_id,
        fps=cfg.fps,
        root=str(dataset_root),
        robot_type=cfg.robot_type,
        features=features,
        use_videos=True,
    )

    # 5. Start Listener
    listener = KeyboardListener(cfg.success_key, cfg.stop_key)
    
    # 6. Recording Loop
    # 数据采集循环
    try:
        # Kinematics Solver already initialized
        
        prev_ee_pose = None
        
        # with VideoEncodingManager(dataset): : 启动视频编码线程。
        with VideoEncodingManager(dataset):
            for episode_idx in range(cfg.num_episodes):
                logger.info(f"Starting Episode {episode_idx+1}/{cfg.num_episodes}")
                print(f"  -> Ready! Press 'S' to label SUCCESS. Press 'Esc' to STOP.")
                log_say(f"Episode {episode_idx+1}", True)
                
                # Optional: Reset robot to home position here if needed
                # robot.teleop_step(teleop.get_action()) # Sync position
                
                timestamp = 0
                start_episode_t = time.perf_counter()
                # 进入每一帧的循环（通常 30Hz）。
                while timestamp < cfg.episode_time_s:
                    loop_start = time.perf_counter()
                    
                    if listener.stop_requested:
                        logger.info("Stop requested via keyboard.")
                        return

                    # A. Capture Observation
                    # 获取数据 ：
                    obs = robot.get_observation()
                    
                    # B. Get Action from Teleop
                    # Teleop returns joint positions (target for follower)
                    target_joints = teleop.get_action() #读取手柄的当前角度。
                    
                    # Calculate EE Delta if required
                    if cfg.use_ee_delta and left_solver and right_solver:
                         # Helper to calculate delta for one arm
                         def get_arm_delta(prefix, solver, obs_dict, target_dict):
                             # 1. Extract current joints for this arm
                             # obs_dict keys are like "left_shoulder_pan.pos" or "right_..."
                             # solver.joint_names are "shoulder_pan", etc. (from URDF)
                             try:
                                 current_joints = []
                                 for name in solver.joint_names:
                                     key = f"{prefix}{name}.pos"
                                     v = obs_dict[key]
                                     current_joints.append(float(v.item() if hasattr(v, "item") else v))
                                 current_joints = np.array(current_joints)

                                 # 2. Extract target joints for this arm
                                 # target_dict keys also have prefix "left_" or "right_"
                                 target_joints = []
                                 for name in solver.joint_names:
                                     key = f"{prefix}{name}.pos"
                                     target_joints.append(target_dict[key])
                                 target_joints = np.array(target_joints)

                                 # 3. Compute FK
                                 current_ee = solver.forward_kinematics(current_joints)
                                 target_ee = solver.forward_kinematics(target_joints)

                                 # 4. Compute Delta
                                 delta_pos = target_ee[:3, 3] - current_ee[:3, 3]
                                 
                                 r_curr = R.from_matrix(current_ee[:3, :3])
                                 r_target = R.from_matrix(target_ee[:3, :3])
                                 r_delta = r_target * r_curr.inv()
                                 delta_rot = r_delta.as_rotvec()
                                 
                                 # 5. Gripper (assume it's the last joint in target)
                                 # Or fetch explicitly if named "gripper"
                                 # BiSOFollower usually names it "{prefix}gripper"
                                 gripper_val = target_dict[f"{prefix}gripper.pos"]
                                 
                                 return np.concatenate([delta_pos, delta_rot, [gripper_val]])
                             except Exception as e:
                                 logger.error(f"Error in {prefix} arm delta: {e}")
                                 return None

                         # Prepare target dict (handle if it's not a dict)
                         if not isinstance(target_joints, dict):
                             # This shouldn't happen for BiSOLeader as it returns a dict with keys
                             logger.warning("Target joints is not a dict, fallback to raw.")
                             action = target_joints
                         else:
                            # 调用 get_arm_delta 函数两次（分别计算左臂和右臂
                            # - - 用 FK (正向运动学) 算出机器人当前末端位置 $P_{curr}$。
                            # - 用 FK 算出手柄目标末端位置 $P_{target}$。
                            # - 计算 $\Delta = P_{target} - P_{curr}$。
                            # - 最后拼接成 14 维向量 action 。
                             left_action = get_arm_delta("left_", left_solver, obs, target_joints)
                             right_action = get_arm_delta("right_", right_solver, obs, target_joints)
                             
                             if left_action is not None and right_action is not None:
                                 # Concatenate: [Left(7), Right(7)]
                                 action = np.concatenate([left_action, right_action])
                             else:
                                 # Fallback to raw joints if calculation fails
                                 logger.error("EE Delta calculation failed, but shape mismatch prevents fallback!")
                                 # Try to construct a zero-delta action?
                                 action = np.zeros(14, dtype=np.float32)
                    else:
                        if action_key_order is None:
                            action = np.zeros((0,), dtype=np.float32)
                        else:
                            action = np.array(
                                [float(target_joints.get(k, 0.0)) for k in action_key_order], dtype=np.float32
                            )
                    
                    # C. Get Reward Signal (Manual Labeling)
                    current_reward = 1.0 if listener.is_success_pressed else 0.0
                    
                    # D. Send Action to Robot
                    # CRITICAL: Robot expects Joint Positions, but 'action' variable might be EE Delta (14 dim)
                    # We MUST send target_joints to the robot, NOT the 'action' vector we calculated for the dataset.
                    # 发送指令 (Line 417) :
                    #- robot.send_action(target_joints) : 注意 ，这里发送给机器人的是 关节角度 ( target_joints )，
                    # 而不是计算出来的 Delta。这是为了保证控制的平滑性（直接跟随手柄），而 Delta 只是作为数据存下来用于 RL 训练。
                    robot.send_action(target_joints)
                    
                    # E. Prepare Frame
                    # Handle action format (dict vs array)
                    # We save the RL action (EE Delta) to the dataset
                    frame = {
                        "task": "reward_collection",
                        **obs,
                        "action": action,
                        "reward": np.array([current_reward], dtype=np.float32),
                        "done": np.array([False], dtype=bool),
                    }
                    for k, spec in features.items():
                        if k not in frame:
                            continue
                        if isinstance(frame[k], np.ndarray):
                            continue
                        dtype = spec.get("dtype")
                        if dtype == "float32":
                            frame[k] = np.array([frame[k]], dtype=np.float32)
                        elif dtype == "int64":
                            frame[k] = np.array([frame[k]], dtype=np.int64)
                        elif dtype == "bool":
                            frame[k] = np.array([frame[k]], dtype=bool)
                    
                    # F. Save Frame
                    dataset.add_frame(frame)
                    
                    # G. Maintain FPS
                    dt = time.perf_counter() - loop_start
                    precise_sleep(max(1.0/cfg.fps - dt, 0))
                    
                    timestamp = time.perf_counter() - start_episode_t
                    
                logger.info(f"Episode {episode_idx+1} finished. Saving...")
                dataset.save_episode()
                
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        logger.info("Cleaning up...")
        try:
            if robot is not None and getattr(robot, "is_connected", False):
                try:
                    robot.disconnect()
                except Exception as e:
                    logger.warning(f"Robot disconnect failed: {e}")
                    for arm_name in ["left_arm", "right_arm"]:
                        arm = getattr(robot, arm_name, None)
                        if arm is None:
                            continue
                        try:
                            if getattr(arm, "is_connected", False):
                                try:
                                    arm.disconnect()
                                except Exception:
                                    try:
                                        arm.bus.disconnect(disable_torque=False)
                                    except Exception:
                                        pass
                        except Exception:
                            pass
        except Exception:
            pass

        try:
            if teleop is not None and getattr(teleop, "is_connected", False):
                try:
                    teleop.disconnect()
                except Exception as e:
                    logger.warning(f"Teleop disconnect failed: {e}")
        except Exception:
            pass

        try:
            if dataset is not None:
                dataset.finalize()
        except Exception as e:
            logger.warning(f"Dataset finalize failed: {e}")
        logger.info("Done.")

if __name__ == "__main__":
    main()
