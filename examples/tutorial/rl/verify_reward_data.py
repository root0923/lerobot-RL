"""
Script to verify that the collected reward data contains valid reward labels.
Usage: python examples/tutorial/rl/verify_reward_data.py
"""

from lerobot.datasets.lerobot_dataset import LeRobotDataset
import torch

def verify(repo_id, root="data"):
    print(f"Attempting to load dataset: {repo_id} from {root}")
    
    try:
        dataset = LeRobotDataset(repo_id, root=root)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Make sure you have recorded data first using 'collect_reward_data.py'")
        return

    print("-" * 30)
    print(f"Dataset Info:")
    print(f"  Episodes: {dataset.num_episodes}")
    print(f"  Frames: {dataset.num_frames}")
    print(f"  FPS: {dataset.fps}")
    print(f"  Features: {list(dataset.features.keys())}")
    print("-" * 30)

    # 1. Check if 'reward' key exists in features
    if "reward" not in dataset.features and "next.reward" not in dataset.features:
        print("❌ FAILED: 'reward' feature is missing from dataset metadata.")
        return
    else:
        print("✅ 'reward' feature definition found.")

    # 2. Scan data for positive rewards
    print("Scanning data for positive rewards (reward=1.0)...")
    positive_count = 0
    scanned_frames = 0
    
    # We'll scan the first 1000 frames or all frames if less
    limit = min(len(dataset), 1000) 
    
    for i in range(len(dataset)):
        item = dataset[i]
        
        # LeRobotDataset item keys might vary based on version, usually it returns 'reward' or 'next.reward'
        reward_val = None
        if "reward" in item:
            reward_val = item["reward"]
        elif "next.reward" in item:
            reward_val = item["next.reward"]
            
        if reward_val is not None:
            # Check if it's a tensor or numpy array
            if isinstance(reward_val, torch.Tensor):
                val = reward_val.item()
            else:
                val = float(reward_val)
                
            if val > 0.5:
                positive_count += 1
                if positive_count <= 3:
                    print(f"  -> Found positive reward at frame {i}: {val}")
        
        scanned_frames += 1
        
    print("-" * 30)
    print(f"Scanned {scanned_frames} frames.")
    print(f"Found {positive_count} frames with reward > 0.5")
    
    if positive_count > 0:
        print("✅ VERIFICATION PASSED: The dataset contains positive reward samples.")
    else:
        print("⚠️ WARNING: No positive rewards found.")
        print("   Did you remember to press and HOLD 'S' while recording successful states?")

if __name__ == "__main__":
    # Match the default repo_id from collect_reward_data.py
    dataset_name = "lerobot/reward_data_test"
    verify(dataset_name)
