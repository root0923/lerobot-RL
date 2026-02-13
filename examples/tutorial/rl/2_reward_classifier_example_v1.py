"""
第一步数据集：data/lerobot/reward_data_3cam

# 下载microsoft/resnet-18模型，保存至local_model_path
python examples/tutorial/rl/2_reward_classifier_example.py
# 训练完后模型保存至data/reward_classifier_mode
"""

import torch
import logging
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors 
from lerobot.policies.sac.reward_model.configuration_classifier import RewardClassifierConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # 1. Device Configuration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # 2. Load Dataset (from Step 1)
    # Using 'root' argument to load from local disk
    dataset_repo_id = "lerobot/reward_data_3cam"
    dataset_root = "data"
    
    logger.info(f"Loading dataset {dataset_repo_id} from {dataset_root}...")
    try:
        dataset = LeRobotDataset(dataset_repo_id, root=dataset_root)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.error("Did you run Step 1 (collect_reward_data.py) first?")
        return

    # 3. Configure Policy
    # Automatically detect number of cameras from dataset metadata
    camera_keys = dataset.meta.camera_keys
    logger.info(f"Detected {len(camera_keys)} cameras: {camera_keys}")

    # Model path handling
    # Option A: Local path (Recommended for offline/custom setup)
    local_model_path = r"c:\Users\Lenovo\Desktop\VLA论文\lerobot\models\resnet-18"
    # Option B: Hugging Face Hub ID
    hf_model_id = "microsoft/resnet-18"
    
    # Check if local path exists
    model_name = hf_model_id
    if Path(local_model_path).exists():
        logger.info(f"Found local backbone model at {local_model_path}")
        model_name = local_model_path
    else:
        logger.info(f"Local backbone not found, using Hub ID: {hf_model_id}")

    config = RewardClassifierConfig(
        num_cameras=len(camera_keys),
        device=device,
        model_name=model_name,
        # Standard ResNet-18 config
        model_type="cnn", 
        num_classes=2, # Success (1) vs Failure (0)
    )

    # 4. Instantiate Policy (Classifier)
    logger.info("Instantiating policy...")
    policy = make_policy(config, ds_meta=dataset.meta) 
    policy.to(device)

    # 5. Build Optimizer & Preprocessor
    optimizer = config.get_optimizer_preset().build(policy.parameters())
    preprocessor, _ = make_pre_post_processors(policy_cfg=config, dataset_stats=dataset.meta.stats)
    
    # 6. Training Setup
    batch_size = 16
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    num_epochs = 5
    
    logger.info(f"Starting training for {num_epochs} epochs...")

    # 7. Training Loop
    for epoch in range(num_epochs):
        total_loss = 0
        total_accuracy = 0
        num_batches = 0
        
        policy.train()
        for batch in dataloader:
            # Preprocess (Normalize images, etc.)
            batch = preprocessor(batch)
            
            # Forward Pass
            # policy.forward automatically computes CrossEntropyLoss against batch["next.reward"]
            loss, output_dict = policy.forward(batch)

            # Backward Pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_accuracy += output_dict.get("accuracy", 0.0)
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        avg_acc = total_accuracy / num_batches if num_batches > 0 else 0
        
        logger.info(f"Epoch {epoch + 1}/{num_epochs} | Loss: {avg_loss:.4f} | Accuracy: {avg_acc:.2f}%")

    logger.info("Training finished!")

    # 8. Save Trained Model
    # Save to a local directory for Step 3 to use
    output_dir = Path("data/reward_classifier_model")
    logger.info(f"Saving trained model to {output_dir}...")
    policy.save_pretrained(output_dir)
    logger.info("Model saved successfully.")

if __name__ == "__main__":
    main()
