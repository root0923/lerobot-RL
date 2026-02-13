"""
奖励网络训练数据采集脚本：python examples/tutorial/rl/collect_reward_data.py

执行脚本后使用遥操设备，控制机器人运动；按下并保持 'S' 键，记录的帧将被标记为成功（reward=1.0），
否则为失败（reward=0.0）。ESC退出录制

录制完之后，通过verft_reward_data.py来验证是否正确
After recording, use the provided verification snippet to check if 'reward' is correctly saved.
"""

import time
import logging
import numpy as np
import torch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any

from pynput import keyboard

# LeRobot imports
from lerobot.common.robot_devices.robots.utils import Robot, RobotConfig
from lerobot.common.robot_devices.robots.factory import make_robot_from_config
from lerobot.common.robot_devices.teleoperators.utils import Teleoperator, TeleoperatorConfig
from lerobot.common.robot_devices.teleoperators.factory import make_teleoperator_from_config
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.video_utils import VideoEncodingManager
from lerobot.common.utils.utils import init_logging, log_say
from lerobot.common.utils.robot_utils import precise_sleep

# Configure logging
init_logging()
logger = logging.getLogger(__name__)

@dataclass
class Config:
    # --- Robot Configuration ---
    #  (e.g. 'so100_follower', 'koch_follower')
    robot_type: str = "so100_follower" 
    # 用'python lerobot/scripts/find_port.py'查
    robot_port: str = "COM3"  

    # 相机配置
    cameras: Dict[str, Any] = field(default_factory=lambda: {
        "laptop": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30},
        # "phone": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30},
    })

    # 遥操设备
    teleop_type: str = "so100_leader"
    teleop_port: str = "COM4" 

    # --- Dataset Configuration ---
    repo_id: str = "lerobot/reward_data_test"  # 存储的数据集名称
    root: str = "data"  # 路径
    fps: int = 30
    num_episodes: int = 50
    episode_time_s: int = 60
    
    # --- Key Bindings ---
    success_key: str = 's'  # Key to hold for reward=1
    stop_key: str = 'esc'   # Key to stop recording

class KeyboardListener:
    """键盘类"""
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

def main():
    cfg = Config()
    
    robot_config = RobotConfig(
        type=cfg.robot_type,
        specific_config={"port": cfg.robot_port, "cameras": cfg.cameras}
    )
    robot = make_robot_from_config(robot_config)
    
    logger.info("Setting up teleoperator...")
    teleop_config = TeleoperatorConfig(
        type=cfg.teleop_type,
        specific_config={"port": cfg.teleop_port}
    )
    teleop = make_teleoperator_from_config(teleop_config)

    # 3. 连接设备
    logger.info("Connecting to devices...")
    robot.connect()
    teleop.connect()
    
    # 4. Initialize Dataset
    # We need to manually construct features because we are adding a custom 'reward' field
    # Get standard features from robot (images, state) and teleop (action)
    features = {}
    
    # Add Observation Features (Images + State)
    for key, feat in robot.features.items():
        features[key] = feat
        
    # Add Action Features (from robot's action definition, assuming teleop matches)
    # Note: usually we map teleop output to robot input. 
    # Here we assume direct mapping for simplicity or use robot's action definition.
    # In LeRobot, actions are usually stored under 'action' key.
    # We take the structure from the robot's action_features if available.
    if hasattr(robot, "action_features"):
        for key, feat in robot.action_features.items():
            features[key] = feat
    else:
        # Fallback generic action definition if not found
        features["action"] = {"dtype": "float32", "shape": (6,), "names": ["dims"]}

    # *** CRITICAL: Add Reward Feature ***
    features["reward"] = {
        "dtype": "float32",
        "shape": (1,),
        "names": ["reward"]
    }
    # Add Done Feature (optional but good practice for RL)
    features["done"] = {
        "dtype": "bool",
        "shape": (1,),
        "names": ["done"]
    }

    logger.info(f"Creating dataset at {cfg.root}/{cfg.repo_id}")
    dataset = LeRobotDataset.create(
        repo_id=cfg.repo_id,
        fps=cfg.fps,
        root=cfg.root,
        robot_type=cfg.robot_type,
        features=features,
        use_videos=True,
    )

    # 5. Start Listener
    listener = KeyboardListener(cfg.success_key, cfg.stop_key)
    
    # 6. Recording Loop
    try:
        with VideoEncodingManager(dataset):
            for episode_idx in range(cfg.num_episodes):
                logger.info(f"Starting Episode {episode_idx+1}/{cfg.num_episodes}")
                log_say(f"Episode {episode_idx+1}", True)
                
                # Reset logic could go here (e.g. move to home)
                
                timestamp = 0
                start_episode_t = time.perf_counter()
                
                while timestamp < cfg.episode_time_s:
                    loop_start = time.perf_counter()
                    
                    if listener.stop_requested:
                        logger.info("Stop requested via keyboard.")
                        return

                    # A. Capture Observation
                    obs = robot.capture_observation()
                    
                    # B. Get Action from Teleop
                    action = teleop.get_action()
                    
                    # C. Get Reward Signal
                    # If 'S' is pressed, reward is 1.0, else 0.0
                    current_reward = 1.0 if listener.is_success_pressed else 0.0
                    
                    # D. Send Action to Robot
                    robot.send_action(action)
                    
                    # E. Prepare Frame
                    frame = {
                        **obs,
                        "action": action["action"] if "action" in action else action, # Handle dict vs array
                        "reward": np.array([current_reward], dtype=np.float32),
                        "done": np.array([False], dtype=bool), # Always false for continuous recording
                    }
                    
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
        if robot.is_connected: robot.disconnect()
        if teleop.is_connected: teleop.disconnect()
        if dataset: dataset.finalize()
        logger.info("Done.")

if __name__ == "__main__":
    main()
