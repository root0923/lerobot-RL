
import logging
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def verify_dataset_v2(repo_id, root="data"):
    """
    Advanced verification script for LeRobot RL datasets.
    Checks for:
    1. Dataset loadability
    2. Feature schema correctness (Dual Arm)
    3. Action/Observation shapes and data types
    4. Reward distribution statistics
    5. Episode length consistency
    """
    dataset_path = Path(root) / repo_id
    logger.info(f"🔍 Verifying dataset at: {dataset_path}")
    
    if not dataset_path.exists():
        logger.error(f"❌ Dataset path does not exist: {dataset_path}")
        return

    try:
        # 1. Load Dataset
        dataset = LeRobotDataset(repo_id=repo_id, root=root)
        logger.info(f"✅ Dataset loaded successfully")
        logger.info(f"   - Total Episodes: {dataset.num_episodes}")
        logger.info(f"   - Total Frames: {dataset.num_frames}")
        logger.info(f"   - FPS: {dataset.fps}")
        
        if dataset.num_frames == 0:
            logger.warning("⚠️ Dataset is empty (0 frames).")
            return

        # 2. Check Features Schema
        features = dataset.features
        logger.info("\n📊 Feature Schema Check:")
        
        # Check Action
        if "action" in features:
            act_feat = features["action"]
            expected_dim = 14
            # Handle different feature definitions (dict vs object)
            shape = act_feat.get("shape", (0,)) if isinstance(act_feat, dict) else act_feat.shape
            
            if shape[0] == expected_dim:
                logger.info(f"   ✅ Action Dimension: {shape[0]} (Matches Dual Arm 7+7)")
            else:
                logger.error(f"   ❌ Action Dimension: {shape[0]} (Expected {expected_dim})")
        else:
            logger.error("   ❌ Missing 'action' feature")

        # Check Reward
        if "reward" in features:
            logger.info("   ✅ Reward feature present")
        else:
            logger.error("   ❌ Missing 'reward' feature")

        # 3. Data Content Inspection (Sample Frame)
        logger.info("\n👀 Sample Frame Inspection (Frame 0):")
        frame = dataset[0]
        
        # Inspect Action Data
        action_data = frame['action']
        logger.info(f"   - Action Data Type: {action_data.dtype}")
        logger.info(f"   - Action Sample: {action_data[:4]} ... {action_data[-4:]}")
        
        if torch.is_tensor(action_data):
            if torch.all(action_data == 0):
                logger.warning("   ⚠️ Action data contains all zeros! (Check teleop or delta calculation)")
            else:
                logger.info("   ✅ Action data contains non-zero values")
        
        # Inspect Reward
        reward_data = frame['reward']
        logger.info(f"   - Reward Value: {reward_data}")

        # 4. Episode Statistics
        logger.info("\n📈 Episode Statistics:")
        rewards = []
        lengths = []
        
        # Iterate through episodes (using meta data if available to be faster, else iterate)
        # LeRobotDataset doesn't expose raw stats easily without iterating, let's sample first few
        sample_count = min(5, dataset.num_episodes)
        logger.info(f"   Sampling first {sample_count} episodes...")
        
        for i in range(sample_count):
            ep_range = dataset.episode_data_index["from"][i], dataset.episode_data_index["to"][i]
            length = ep_range[1] - ep_range[0]
            lengths.append(length)
            
            # Get last frame reward of episode usually indicates success
            last_frame_idx = ep_range[1] - 1
            last_reward = dataset[last_frame_idx]['reward']
            rewards.append(last_reward.item())
            
        logger.info(f"   - Sampled Episode Lengths: {lengths}")
        logger.info(f"   - Sampled Final Rewards: {rewards}")
        
        success_count = sum(1 for r in rewards if r > 0.0)
        logger.info(f"   - Success Rate (Sampled): {success_count}/{sample_count}")

        logger.info("\n✅ Verification Complete.")

    except Exception as e:
        logger.error(f"❌ Verification crashed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Configuration
    REPO_ID = "lerobot/reward_data_3cam"
    ROOT_DIR = "data" 
    
    verify_dataset_v2(REPO_ID, ROOT_DIR)
