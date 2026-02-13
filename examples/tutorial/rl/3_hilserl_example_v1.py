"""
修改main的端口配置号
执行命令 python examples/tutorial/rl/3_hilserl_example.py
人工干预机制：
下空格键，切换人工干预模式； 终端会显示 [INTERVENTION] Toggled ON
模式开启时：机械臂执行遥操作动作）；
再按一次空格键，模式关闭时：机械臂执行策略网络输出的动作）；
所有人工干预操作都会被记录至离线经验缓冲区，为模型学习提供增益。

"""

import multiprocessing as mp
import signal
import time
import logging
from pathlib import Path
from queue import Empty, Full

import torch
import torch.optim as optim
import numpy as np
from pynput import keyboard

# LeRobot Imports
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import hw_to_dataset_features
from lerobot.envs.configs import HILSerlProcessorConfig, HILSerlRobotEnvConfig
from lerobot.policies.sac.configuration_sac import SACConfig
from lerobot.policies.sac.modeling_sac import SACPolicy
from lerobot.policies.sac.reward_model.modeling_classifier import Classifier
from lerobot.rl.buffer import ReplayBuffer
from lerobot.rl.gym_manipulator import make_robot_env
from lerobot.robots.so_follower import SO100FollowerConfig
from lerobot.teleoperators.so_leader import SO100LeaderConfig
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.utils import init_logging
from lerobot.common.robot_devices.utils import RobotState # For some type checking if needed

# Configure logging
init_logging()
logger = logging.getLogger(__name__)

# --- Hyperparameters ---
LOG_EVERY = 10
SEND_EVERY = 10
MAX_EPISODES = 100
MAX_STEPS_PER_EPISODE = 200 # Approx 6-7 seconds at 30Hz

class InterventionListener:
    """
    """
    def __init__(self, key='space'):
        self.key = key
        self.is_intervening = False
        self.listener = keyboard.Listener(on_press=self.on_press)
        self.listener.start()

    def on_press(self, key):
        try:
            if key == keyboard.Key.space:
                # Toggle State
                self.is_intervening = not self.is_intervening
                
                if self.is_intervening:
                    print("\n" + "="*40)
                    print(">>> INTERVENTION STARTED (Mode: ON)")
                    print("    Control: HUMAN (Teleop)")
                    print("    Action: Robot will now follow the Leader Arm.")
                    print("    Recording: Data tagged as 'Expert Demonstration'.")
                    print("    TO STOP: Press SPACE again.")
                    print("="*40 + "\n")
                else:
                    print("\n" + "="*40)
                    print(">>> INTERVENTION STOPPED (Mode: OFF)")
                    print("    Control: RL (Policy)")
                    print("    Action: Robot resumes autonomous execution.")
                    print("="*40 + "\n")
                    
        except AttributeError:
            pass

def run_learner(
    transitions_queue: mp.Queue,
    parameters_queue: mp.Queue,
    shutdown_event: mp.Event,
    policy_learner: SACPolicy,
    online_buffer: ReplayBuffer,
    offline_buffer: ReplayBuffer,
    lr: float = 3e-4,
    batch_size: int = 32,
    device: torch.device = "cuda",
):
    """
    Learner Process: Updates the SAC Policy.
    """
    policy_learner.train()
    policy_learner.to(device)

    # Create Adam optimizer
    optimizer = optim.Adam(policy_learner.parameters(), lr=lr)

    print(f"[LEARNER] Online buffer capacity: {online_buffer.capacity}")
    print(f"[LEARNER] Offline buffer capacity: {offline_buffer.capacity}")

    training_step = 0

    while not shutdown_event.is_set():
        # 1. Consume Transitions from Actor
        try:
            # Get all available items (batch process for speed)
            while True:
                transitions = transitions_queue.get_nowait()
                for transition in transitions:
                    # Add everything to Online Buffer
                    online_buffer.add(**transition)

                    # Add Interventions to Offline Buffer
                    is_intervention = transition.get("complementary_info", {}).get("is_intervention", False)
                    if is_intervention:
                        offline_buffer.add(**transition)
        except Empty:
            pass

        # 2. Train if enough data
        if len(online_buffer) >= policy_learner.config.online_step_before_learning:
            # Sample mixed batch
            online_batch = online_buffer.sample(batch_size // 2)
            
            # Use offline buffer if we have data, otherwise fallback to online
            if len(offline_buffer) > batch_size // 2:
                offline_batch = offline_buffer.sample(batch_size // 2)
            else:
                offline_batch = online_buffer.sample(batch_size // 2) # Fallback

            # Combine batches
            batch = {}
            for key in online_batch:
                if key in offline_batch:
                    batch[key] = torch.cat([online_batch[key], offline_batch[key]], dim=0)
                else:
                    batch[key] = online_batch[key]

            # Forward & Backward
            loss, _ = policy_learner.forward(batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            training_step += 1

            if training_step % LOG_EVERY == 0:
                print(
                    f"[LEARNER] Step {training_step}, Loss: {loss.item():.4f}, "
                    f"Buf: On={len(online_buffer)} Off={len(offline_buffer)}"
                )

            # Send Weights to Actor
            if training_step % SEND_EVERY == 0:
                try:
                    state_dict = {k: v.cpu() for k, v in policy_learner.state_dict().items()}
                    # Clear queue if full to ensure latest weights
                    while not parameters_queue.empty():
                        try: parameters_queue.get_nowait()
                        except Empty: break
                    parameters_queue.put_nowait(state_dict)
                except Full:
                    pass
        else:
            time.sleep(0.1) # Idle wait

    print("[LEARNER] Finished.")


def run_actor(
    transitions_queue: mp.Queue,
    parameters_queue: mp.Queue,
    shutdown_event: mp.Event,
    policy_actor: SACPolicy,
    reward_classifier: Classifier,
    env_cfg: HILSerlRobotEnvConfig,
    dataset_stats: dict, # Needed for normalizing teleop actions
    device: torch.device = "cpu", # Inference on CPU is often fine
    output_directory: Path | None = None,
):
    """
    Actor Process: Runs the interaction loop.
    """
    policy_actor.eval()
    policy_actor.to(device)
    
    reward_classifier.eval()
    reward_classifier.to(device)

    # Create Environment & Teleop
    env, teleop_device = make_robot_env(env_cfg)
    
    # Keyboard Listener for Intervention
    listener = InterventionListener(key='space')
    
    # Prepare Stats for Teleop Normalization
    # Action stats are typically [mean, std] for each dimension
    # We assume 'action' key in stats
    action_mean = torch.from_numpy(dataset_stats["action"]["mean"]).to(device)
    action_std = torch.from_numpy(dataset_stats["action"]["std"]).to(device)

    try:
        for episode in range(MAX_EPISODES):
            if shutdown_event.is_set(): break

            obs, _info = env.reset()
            episode_reward = 0.0
            step = 0
            episode_transitions = []

            print(f"[ACTOR] Episode {episode + 1} Start")

            while step < MAX_STEPS_PER_EPISODE and not shutdown_event.is_set():
                # 1. Update Policy Weights
                try:
                    new_params = parameters_queue.get_nowait()
                    policy_actor.load_state_dict(new_params)
                    # print("[ACTOR] Updated weights")
                except Empty:
                    pass

                # 2. Prepare Observation
                policy_obs = make_policy_obs(obs, device=device)

                # 3. Get Policy Action
                with torch.no_grad():
                    policy_action_tensor = policy_actor.select_action(policy_obs)
                
                # 4. Get Teleop Action (and Normalize it)
                # teleop_device.get_action() returns dict {'shoulder_pan.pos': ...}
                # We need to convert this to the same vector format as the policy
                raw_teleop_action = teleop_device.get_action()
                
                # Robustly map teleop dict to vector based on robot features order
                teleop_vec = []
                for name in env.robot.action_features:
                    val = None
                    # Try exact match (e.g. "shoulder_pan")
                    if name in raw_teleop_action:
                        val = raw_teleop_action[name]
                    # Try with .pos suffix (e.g. "shoulder_pan.pos")
                    elif f"{name}.pos" in raw_teleop_action:
                        val = raw_teleop_action[f"{name}.pos"]
                    
                    if val is not None:
                        teleop_vec.append(val)
                    else:
                        # Fallback: search for partial match
                        found = False
                        for k, v in raw_teleop_action.items():
                            if name in k:
                                teleop_vec.append(v)
                                found = True
                                break
                        if not found:
                            print(f"[Warning] Missing teleop key for {name}, using 0.0")
                            teleop_vec.append(0.0)

                teleop_tensor = torch.tensor([teleop_vec], device=device, dtype=torch.float32)
                
                # Normalize Teleop Action: (x - mean) / std
                # This simulates "what the policy would output if it were the expert"
                norm_teleop_tensor = (teleop_tensor - action_mean) / (action_std + 1e-8)

                # 5. Decide Intervention
                is_intervention = listener.is_intervening
                
                # Choose Action
                if is_intervention:
                    # Human Control (Teleoperation)
                    # The robot will follow the Leader Arm's position.
                    # This normalized action is sent to the Env, which Unnormalizes it and sends to Robot.
                    final_action_tensor = norm_teleop_tensor
                else:
                    # Policy Control (Autonomous)
                    final_action_tensor = policy_action_tensor
                
                final_action_np = final_action_tensor.squeeze(0).cpu().numpy()

                # 6. Step Environment
                next_obs, _env_reward, terminated, truncated, _info = env.step(final_action_np)
                done = terminated or truncated

                # 7. Predict Reward (using Classifier)
                policy_next_obs = make_policy_obs(next_obs, device=device)
                with torch.no_grad():
                    # Classifier outputs probability [0, 1]
                    # We use threshold 0.5 for binary reward
                    pred_reward = reward_classifier.predict_reward(policy_next_obs)
                
                reward_val = pred_reward.item() if hasattr(pred_reward, 'item') else float(pred_reward)

                # Success Condition
                if reward_val >= 0.5 and not done:
                    print(f"  -> Success Detected! (Reward: {reward_val:.2f})")
                    terminated = True
                    done = True

                # 8. Store Transition
                transition = {
                    "state": policy_obs,
                    "action": final_action_tensor, # Store as tensor [1, D]
                    "reward": float(reward_val),
                    "next_state": policy_next_obs,
                    "done": done,
                    "truncated": truncated,
                    "complementary_info": {
                        "is_intervention": is_intervention,
                    },
                }
                episode_transitions.append(transition)
                episode_reward += reward_val
                step += 1
                obs = next_obs

                if done: break

            # Send to Learner
            transitions_queue.put_nowait(episode_transitions)
            print(f"[ACTOR] Episode End. Reward: {episode_reward:.2f}. Steps: {step}")

    except KeyboardInterrupt:
        print("[ACTOR] Interrupted")
    finally:
        if hasattr(env, "robot") and env.robot.is_connected: env.robot.disconnect()
        if teleop_device and teleop_device.is_connected: teleop_device.disconnect()
        if output_directory:
            policy_actor.save_pretrained(output_directory)
            print(f"Saved policy to {output_directory}")

def make_policy_obs(obs, device="cpu"):
    """Helper to convert gym observation dict to policy input tensor dict."""
    # obs['agent_pos'] -> state
    # obs['pixels']['laptop'] -> image.laptop
    out = {}
    if "agent_pos" in obs:
        out["observation.state"] = torch.from_numpy(obs["agent_pos"]).float().unsqueeze(0).to(device)
    
    if "pixels" in obs:
        for k, v in obs["pixels"].items():
            # Ensure channel first [C, H, W] (Gym usually returns this if configured right, or HWC)
            # LeRobot envs usually return channel first? 
            # Check: LeRobotDataset returns CHW. Gym env usually returns HWC or CHW depending on wrapper.
            # Assuming standard LeRobot Gym wrapper returns CHW.
            out[f"observation.images.{k}"] = torch.from_numpy(v).float().unsqueeze(0).to(device)
    return out

def main():
    # --- CONFIGURATION ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Ports (Set these!)
    follower_port = "COM3"
    leader_port = "COM4"
    
    # 2. Paths
    output_dir = Path("outputs/hil_serl_run")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1 Data (for Offline Buffer & Stats)
    demo_dataset_path = "data" # root
    demo_dataset_id = "lerobot/reward_data_3cam" # repo_id
    
    # Step 2 Model (Reward Classifier)
    reward_model_path = "data/reward_classifier_model"

    print("Initializing HIL-SERL...")

    # 3. Load Resources
    # Load Dataset for Stats (Normalization)
    print("Loading dataset for statistics...")
    dataset = LeRobotDataset(demo_dataset_id, root=demo_dataset_path)
    stats = dataset.meta.stats
    
    # Load Reward Classifier
    print(f"Loading Reward Classifier from {reward_model_path}...")
    reward_classifier = Classifier.from_pretrained(reward_model_path)
    reward_classifier.to(device)
    reward_classifier.eval()

    # 4. Environment Config
    # SO-100 Robot & Teleop
    robot_cfg = SO100FollowerConfig(port=follower_port)
    teleop_cfg = SO100LeaderConfig(port=leader_port)
    
    # Processor Config (Controls how data is processed)
    processor_cfg = HILSerlProcessorConfig(
        control_mode="leader", # Not strictly used since we manually handle intervention
    )

    env_cfg = HILSerlRobotEnvConfig(
        robot=robot_cfg, 
        teleop=teleop_cfg, 
        processor=processor_cfg
    )

    # 5. Policy Config
    # We need feature definitions to build the policy
    # We can get them from the dataset or creating a dummy env
    # Using dataset is safer as it matches training data
    print("Configuring SAC Policy...")
    policy_cfg = SACConfig(
        device=device,
        input_features=dataset.features, # Use dataset features
        output_features=dataset.features, # Output matches action features in dataset
        # SAC specific params
        online_step_before_learning=200, # Start training after 200 steps
    )

    policy_actor = SACPolicy(policy_cfg)
    policy_learner = SACPolicy(policy_cfg)

    # 6. Replay Buffers
    print("Initializing Replay Buffers...")
    online_buffer = ReplayBuffer(
        device=device, 
        state_keys=[k for k in dataset.features if k.startswith("observation")]
    )
    
    # Offline Buffer (Pre-filled with Step 1 Data)
    print("Populating Offline Buffer with Step 1 data...")
    offline_buffer = ReplayBuffer.from_lerobot_dataset(
        lerobot_dataset=dataset, 
        device=device,
        state_keys=[k for k in dataset.features if k.startswith("observation")]
    )

    # 7. Multiprocessing Setup
    transitions_queue = mp.Queue(maxsize=10)
    parameters_queue = mp.Queue(maxsize=2)
    shutdown_event = mp.Event()

    def signal_handler(sig, frame):
        print("\n[MAIN] Shutdown Signal Received.")
        shutdown_event.set()

    signal.signal(signal.SIGINT, signal_handler)

    # 8. Start Processes
    print("Starting Processes...")
    learner_process = mp.Process(
        target=run_learner,
        args=(transitions_queue, parameters_queue, shutdown_event, policy_learner, online_buffer, offline_buffer),
        kwargs={"device": device}
    )

    actor_process = mp.Process(
        target=run_actor,
        args=(transitions_queue, parameters_queue, shutdown_event, policy_actor, reward_classifier, env_cfg, stats),
        kwargs={"device": "cpu", "output_directory": output_dir}
    )

    learner_process.start()
    actor_process.start()

    try:
        actor_process.join()
        shutdown_event.set()
        learner_process.join(timeout=5)
    except KeyboardInterrupt:
        shutdown_event.set()
    finally:
        if learner_process.is_alive(): learner_process.terminate()
        if actor_process.is_alive(): actor_process.terminate()
        print("[MAIN] Exited.")

if __name__ == "__main__":
    # Windows MP support
    mp.set_start_method("spawn", force=True)
    main()
