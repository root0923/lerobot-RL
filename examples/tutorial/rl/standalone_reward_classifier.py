import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from huggingface_hub import snapshot_download
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
from torchvision.io import read_video


# 1 奖励配置
@dataclass
class RewardClassifierConfig:
    # Model architecture
    # TODO 把这里修改为 helper2424/resnet10，因为我下载的是 resnet10 模型下载好的本地路径
    model_name: str = "helper2424/resnet10"     
    model_type: str = "cnn"  # "cnn" or "transformer"
    num_classes: int = 1  # 我直接修改为1，因为奖励只有成功和失败两种情况（后续涉及多种奖励再修改）
    """
    src/lerobot/policies/sac/reward_model/modeling_classifier.py 中:
    1. 代码显式判断如果配置为 2 类，则输出层维度设为 1。
    nn.Linear(
    self.config.hidden_dim,
    1 if self.config.num_classes == 2 else self.config.num_classes,  # <--- 原始逻辑
),  
    2.在 forward 函数中，如果配置为 2 类，则使用二元交叉熵损失
    nn.Linear(
    self.config.hidden_dim,
    1 if self.config.num_classes == 2 else self.config.num_classes,  # <--- 原始逻辑
),
    
    """
    num_cameras: int = 1
    
    # Encoder parameters
    backbone_kwargs: Dict[str, Any] = field(default_factory=lambda: {"weights": "IMAGENET1K_V1"})
    image_embedding_pooling_dim: int = 8  # Dimension after spatial pooling
    latent_dim: int = 256  # Dimension after encoder projection
    hidden_dim: int = 512  # Dimension of classifier hidden layer
    dropout_rate: float = 0.1
    
    # Input/Output features (populated from dataset)
    input_features: Dict[str, Any] = field(default_factory=dict)
    output_features: Dict[str, Any] = field(default_factory=dict)
    
    # Optimization
    learning_rate: float = 1e-4
    batch_size: int = 16
    num_epochs: int = 5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================================================================
# 2. Model Components (Extracted from modeling_classifier.py)
# ==============================================================================

class SpatialLearnedEmbeddings(nn.Module):
    """
    Learns a spatial pooling kernel to reduce spatial dimensions while retaining channel info.
    Extracted from lerobot/src/lerobot/policies/sac/reward_model/modeling_classifier.py
    """
    def __init__(self, height, width, channel, num_features=8):
        super().__init__()
        self.height = height
        self.width = width
        self.channel = channel
        self.num_features = num_features

        self.kernel = nn.Parameter(torch.empty(channel, height, width, num_features))
        nn.init.kaiming_normal_(self.kernel, mode="fan_in", nonlinearity="linear")

    def forward(self, features):
        # features: [B, C, H, W] -> need to adapt if input is different
        # The original code expects [B, H, W, C] or similar depending on backbone output.
        # HF ResNet output is typically [B, C, H, W].
        # Let's check original forward:
        # features = features.last_hidden_state (if transformer/HF model output)
        # We will assume input is the tensor directly.
        if hasattr(features, "last_hidden_state"):
            features = features.last_hidden_state
        
        # Adjust dimensions to match kernel [C, H, W, F]
        # Input features: [B, C, H, W]
        original_shape = features.shape
        if features.dim() == 3:
            #   # 维度兼容：无batch时（输入[H,W,C]，dim=3），添加batch维度→[1,H,W,C]
            features = features.unsqueeze(0)  # Add batch dim

        #  # 步骤3：特征和核做维度扩展，适配广播机制的逐元素相乘
        # 输入特征扩展：[B, H, W, C] → [B, H, W, C, 1]，新增F维度的占位（1）
        features_expanded = features.unsqueeze(-1)  # [B, H, W, C, 1]
        # # 可学习核扩展：[C, H, W, F] → [1, H, W, C, F]，新增batch维度的占位（1）
        kernel_expanded = self.kernel.unsqueeze(0)  # [1, H, W, C, F]

        # Element-wise multiplication and spatial reduction
        #   # 步骤4：逐元素加权 + 空间维度聚合（核心操作）
        # 1. 逐元素相乘：利用广播机制，[B,H,W,C,1] × [1,H,W,C,F] → [B,H,W,C,F]
        #    意义：每个batch、每个空间位置、每个通道的特征，都和对应的可学习核权重相乘，实现自适应加权
        # 2. 空间求和：对H(dim=2)、W(dim=3)维度求和，消除空间维度→[B, C, F]
        #    意义：聚合整个空间的加权特征，将二维空间压缩为标量
        """
         2. 什么是 GAP（全局平均池化）的「等权平均」？
        GAP 是先对所有空间位置的数值求和，再除以空间位置的总数（H×W），本质是 **「所有空间位置的权重都相等，且权重固定为 1/(H×W)」** 的加权平均。
        比如：空间位置数值 [1,2,
                          3,4]（H=2,W=2，共 4 个位置），GAP 的权重都是 1/4，计算 = 1×1/4 + 2×1/4 +3×1/4 +4×1/4 = (1+2+3+4)/4=2.5。   
                          核心问题：权重固定不变，不管这个位置的特征对任务是否重要，贡献都一样（比如视觉任务中，目标区域和背景区域的权重相同，模型无法重点关注目标）
        
        2 核心：代码中「可学习加权求和」的两步逻辑（空间维度）
        代码中对空间维度的聚合是 **「先加权，再求和」**，两步连续执行，sum(dim=(2,3))只是第二步的求和，第一步的「逐元素相乘」才是给每个空间位置分配可学习权重的关键。
        我用最简单的场景（C=1 单通道、无 B 批次、无 F 嵌入维度）拆解，这是理解的核心，复杂维度只是这个逻辑的批量扩展：
        假设场景（极简版）
        输入特征图：只保留空间维度，形状[H=2, W=2, C=1]（2 行 2 列，1 个通道），每个空间位置的特征值是具体数值，比如：
        plaintext
        features = [[[1], [2]],  # H=0行：W0=1，W1=2
                    [[3], [4]]]  # H=1行：W0=3，W1=4
        可学习核：和特征图空间尺寸完全一致，形状[C=1, H=2, W=2]（1 通道、2 行 2 列），核的每个数值就是「对应空间位置的可学习权重」（训练前随机初始化，训练中不断更新），比如初始化的权重是：
        plaintext
        kernel = [[[0.1], [0.8]],  # H0行：W0权重0.1，W1权重0.8（W1位置更重要）
                [[0.2], [0.9]]]  # H1行：W0权重0.2，W1权重0.9（H1W1位置最重要）
        第一步：逐元素相乘（核心加权，代码中features_expanded * kernel_expanded）
        把特征图每个空间位置的数值，和核中对应空间位置的可学习权重相乘，得到「加权后的特征值」—— 这一步就是给每个空间位置分配可学习权重，权重由核参数决定，模型训练中会调整。
        对应上面的例子，逐元素相乘后的结果：
        plaintext
        加权后 = [[[1×0.1], [2×0.8]],  # H0W0:0.1，H0W1:1.6
                [[3×0.2], [4×0.9]]]  # H1W0:0.6，H1W1:3.6
        能明显看到：重要的空间位置（比如 H1W1）权重高，加权后的数值更大，对最终结果的贡献会更多。
        第二步：空间维度求和（代码中sum(dim=(2,3))，极简版对应sum(dim=(0,1))）
        把所有空间位置加权后的特征值加起来，消除 H/W 空间维度，得到最终的空间聚合结果。
        上面例子的求和结果：
        plaintext
        聚合结果 = 0.1 + 1.6 + 0.6 + 3.6 = 5.9
        这个结果就是该通道下，所有空间位置的「可学习加权求和」结果，完全由可学习的核权重决定。

        最终逻辑：
        [B, H, W, C]（输入）→[B, H, W, C, 1]（特征扩展）×[1, C, H, W, F]（核扩展）→[B, H, W, C, F]（逐元素加权）→[B, C, F]（sum 消 H/W）→[B, C×F]（展平输出）
                    """
        output = (features_expanded * kernel_expanded).sum(dim=(2, 3))  # Sum H,W
        
        # Reshape to combine channel and feature dimensions
        output = output.view(output.size(0), -1)  # [B, C*F]
        
        # Remove batch dim
        if len(original_shape) == 3:
            output = output.squeeze(0)
        
        return output

class Classifier(nn.Module):
    """
    Reward Classifier Model.
    修改了 lerobot.policies.sac.reward_model.modeling_classifier.Classifier
    """
    def __init__(self, config: RewardClassifierConfig):
        from transformers import AutoModel
        super().__init__()
        self.config = config
        
        # 1. Load Backbone
        # Using torchvision for simplicity instead of transformers AutoModel if possible, 
        # but to match logic we use what's requested. 
        # Here we use torchvision resnet18 as it is standard and easy to install.
        if "resnet" in config.model_name:
            # E.g. microsoft/resnet-18 -> resnet18
            """
            先提前下载好模型：
            # 确保安装了 huggingface_hub
            pip install huggingface_hub

            # 运行下载命令
            python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='helper2424/resnet10', local_dir='models/resnet10')"
            下载完成后，目录结构：
            """
            # AutoModel.from_pretrained(path) 会自动检测 path 是一个本地目录还是 Hugging Face ID。只要你传入的是存在的本地文件夹路径，它就会优先从本地加载，
            encoder = AutoModel.from_pretrained(self.config.model_name, trust_remote_code=True)
            # Remove fc layer
            # 这里我修改为默认cnn了
            if hasattr(encoder, "fc"):
                self.feature_dim = encoder.fc.in_features
                self.encoder = nn.Sequential(*list(encoder.children())[:-1])
            elif hasattr(encoder.config, "hidden_sizes"):
                self.feature_dim = encoder.config.hidden_sizes[-1]  # Last channel dimension
                self.encoder = encoder
            else:
                raise ValueError("Unsupported CNN architecture")
            raise ValueError("Only ResNet supported in this standalone example")

        # Freeze encoder
        # 冻结resnet的参数
        for param in self.encoder.parameters():
            param.requires_grad = False
            
        # 2. Setup Spatial Embeddings per camera
        # In LeRobot, keys are sanitized (replace "." with "_") to be valid ModuleDict keys
        # We must replicate this logic because input_features keys likely contain "."
        self.image_keys = [
            key.replace(".", "_") for key in config.input_features if key.startswith(OBS_IMAGE)
        ]
        #  # 1. 创建一个模块字典容器
        self.encoders = nn.ModuleDict()
            
        for image_key in self.image_keys:
            # 为每一个相机创建一个空间学习嵌入层，这些相机共享resnet backbone
            self.encoders[image_key] = nn.Sequential(
                # Encoder is shared but we call it separately in forward
                SpatialLearnedEmbeddings(
                    height=4,
                    width=4,
                    channel=self.feature_dim,
                    num_features=config.image_embedding_pooling_dim
                ),
                nn.Dropout(config.dropout_rate),
                nn.Linear(self.feature_dim * config.image_embedding_pooling_dim, config.latent_dim),
                nn.LayerNorm(config.latent_dim),
                nn.Tanh(),
            )

        # 3. Classifier Head
        input_dim = config.latent_dim * config.num_cameras
        self.classifier_head = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.Dropout(config.dropout_rate),
            nn.LayerNorm(config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1 if config.num_classes == 1 else config.num_classes),
        )

    def forward(self, batch: Dict[str, Tensor]):
        # Extract images
        # Note: self.image_keys contains sanitized keys (with "_"), but batch keys from dataset 
        # usually contain original keys (with "."). We need to map them.
        # However, in StandaloneDataset we might have kept original keys.
        # To be safe, we reconstruct the sanitized key map.
        
        # LeRobot logic: dataset returns original keys, model uses sanitized keys internally.
        # We need to find which batch key corresponds to which encoder key.
        # Simple heuristic: batch key "observation.images.wrist" -> encoder key "observation_images_wrist"
        
        encoder_outputs = []
        for key in self.image_keys:
            # Reconstruct original key (approximate, or assume batch uses sanitized keys? No, batch usually has raw keys)
            # Actually, LeRobot's forward pass expects batch keys to match what was passed?
            # Let's look at LeRobot: batch keys are NOT sanitized in dataset.
            # But the model expects sanitized keys? No.
            # Wait, LeRobot's Classifier forward iterates over self.image_keys (sanitized) 
            # and tries to access batch[key].
            # This implies that the BATCH itself must have sanitized keys?
            # Let's check: LeRobotDataset returns keys with dots.
            # The collator or processor might handle this? 
            # Actually, in LeRobot code:
            # self.image_keys = [k.replace(".", "_") for k in config.input_features...]
            # forward(batch): images = {key: batch[key] for key in self.image_keys}
            # This would FAIL if batch has dots.
            
            # Correction: LeRobot's `LeRobotDataset` returns keys like `observation.images.wrist`.
            # BUT, usually LeRobot models use a `PreProcessor` or `collate` that might rename?
            # Actually, LeRobot uses `dataset.meta.features` keys.
            # If `self.image_keys` has underscores, and batch has dots, `batch[key]` raises KeyError.
            
            # Let's look at `modeling_classifier.py` again.
            # It uses `self.image_keys` to index batch.
            # This means `batch` MUST have keys with underscores.
            # WHERE does the rename happen?
            # It happens in `LeRobotDataset`? No.
            # It happens in the `make_pre_post_processors`? No.
            
            # Ah, wait. In LeRobot, `RewardClassifierConfig` might be initialized with sanitized keys?
            # No, `input_features` has dots.
            
            # HYPOTHESIS: LeRobot's `modeling_classifier.py` assumes batch keys match `self.image_keys`.
            # If `self.image_keys` replaces dot with underscore, then batch MUST have underscores.
            # Let's check `LeRobotDataset` output keys. They definitely have dots.
            # So `modeling_classifier.py` might be buggy OR I am missing a rename step.
            
            # TRUTH: In LeRobot, `LeRobotDataset` returns keys like `observation.images.wrist`.
            # `modeling_classifier.py` calculates `self.image_keys` replacing `.` with `_`.
            # THEN it calls `self.encoder(batch[key])`.
            # This implies `batch` has keys like `observation_images_wrist`.
            # This rename usually happens in `LeRobotDataset.__getitem__`? No.
            
            # Let's assume for this standalone script, to be safe, we handle the mismatch.
            # We will try to find the key in batch that matches the sanitized key.
            
            batch_key = key # default
            if key not in batch:
                # Try replacing _ with . (ambiguous) or finding matching key
                # Robust way: replace all . in batch keys with _ and check match
                batch_sanitized = {k.replace(".", "_"): k for k in batch.keys()}
                if key in batch_sanitized:
                    batch_key = batch_sanitized[key]
                else:
                    raise KeyError(f"Image key {key} not found in batch. Available: {list(batch.keys())}")
            
            # Shared backbone
            feat = self.encoder(batch[batch_key]) # [B, 512, 3, 3]
            # Handle HF output
            if hasattr(feat, "last_hidden_state"):
                feat = feat.last_hidden_state
            
            # Specific projection
            emb = self.encoders[key][0](feat) # SpatialLearnedEmbeddings
            # Rest of projection
            emb = self.encoders[key][1:](emb)
            encoder_outputs.append(emb)
            
        # Concatenate features from all cameras
        combined_features = torch.cat(encoder_outputs, dim=1)
        
        # Classifier
        logits = self.classifier_head(combined_features)
        
        output_dict = {}
        loss = None
        
        if "reward" in batch:
            labels = batch["reward"].float()
            if self.config.num_classes == 1:
                logits = logits.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                preds = (torch.sigmoid(logits) > 0.5).float()
            else:
                loss = F.cross_entropy(logits, labels.long())
                preds = torch.argmax(logits, dim=1)
                
            correct = (preds == labels).sum().item()
            total = labels.size(0)
            output_dict["accuracy"] = 100 * correct / total
            
        return loss, output_dict

# ==============================================================================
# 3. Dataset & Preprocessing (Replaces LeRobotDataset & Processors)
# ==============================================================================

class StandaloneDataset(Dataset):
    """
    Simplified dataset loader that reads LeRobot dataset format.
    Replaces LeRobotDataset.
    """
    def __init__(self, repo_id: str, root: Optional[str] = None):
        self.repo_id = repo_id
        # Use default cache dir if root not provided
        # ROOT是要自己传入的数据集的根目录
        if root is None:
            root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "lerobot", repo_id)
        self.root = Path(root)
        
        # Download dataset if not exists
        if not self.root.exists():
            print(f"Downloading dataset {repo_id} to {self.root}...")
            snapshot_download(repo_id, repo_type="dataset", local_dir=self.root)
            
        # Load metadata
        """
        原始实现：src/lerobot/datasets/lerobot_dataset.py 中调用 utils.py 加载 JSON

        self.info = load_info(self.root)
        self.stats = load_stats(self.root)
        """
        self.info = self._load_json(self.root / "meta/info.json") # info里面主要是状态空间和动作空间的各个维度的名称和shape
        self.stats = self._load_json(self.root / "meta/stats.json") # stats里面主要是状态空间和动作空间的各个维度的最大最小值、均值、标准差
        
        # Load episodes metadata (concat all chunks)
        """
        注意时间戳，
        视频文件存储在 videos/ 目录下（例如 videos/.../file-000.mp4 ）。视频本质上是一连串的图像帧，每一帧在视频流中都有一个解码时间戳（PTS, Presentation Time Stamp）。
        当我们想获取第i条数据的图像时，流程如下：
        1. 查表 ：从 parquet 表中读出第 i 行的 timestamp （假设是 0.100 秒）。
        2. 定位视频 ：根据 episode_index 找到对应的 MP4 文件。
        3. 时间戳对齐 ：
        - 程序会告诉视频解码器（如 torchvision 或 ffmpeg ）：“请给我这个视频里 0.100 秒那一刻的画面”。
        - 解码器会寻找 PTS 最接近 0.100 秒的那一帧图像并返回。

        """
        episodes_dir = self.root / "meta/episodes" # 每个episode一个parquet文件，里面包含了该episode的所有数据
        episode_files = sorted(list(episodes_dir.glob("*.parquet")))
        self.episodes_df = pd.concat([pd.read_parquet(f) for f in episode_files], ignore_index=True)
        
        # Load data (rewards, etc.) - assuming small enough to fit in memory for this example
        # In real LeRobot, this uses memory mapping or on-the-fly reading.
        data_dir = self.root / "data"
        data_files = sorted(list(data_dir.glob("*.parquet")))
        self.data_df = pd.concat([pd.read_parquet(f) for f in data_files], ignore_index=True)
        
        self.camera_keys = [k for k, v in self.info["features"].items() if v["dtype"] == "video"]
        self.video_dir = self.root / "videos"

    def _load_json(self, path):
        with open(path, 'r') as f:
            return json.load(f)

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        # 1. Get scalar data (reward, etc)
        row = self.data_df.iloc[idx]
        item = {k: torch.tensor(v, dtype=torch.float32) for k, v in row.to_dict().items() 
                if isinstance(v, (int, float, bool))}
        
        # 2. Get video frames
        # Find which episode this index belongs to
        # Note: optimizing this search is crucial for speed, but for tutorial code we keep it simple
        # LeRobotDataset uses 'index' column in parquet to map global index.
        # Here we assume data_df is ordered and aligns with episodes.
        
        # A faster way: pre-compute episode ranges
        # For this example, we assume we can get episode_index from data_df if it exists
        episode_idx = int(row["episode_index"]) if "episode_index" in row else 0
        frame_idx = int(row["frame_index"]) if "frame_index" in row else 0
        
        # Load images
        for cam_key in self.camera_keys:
            # Video path structure: videos/chunk-X/episode-Y/key.mp4
            # We need to find the chunk. episodes_df has 'chunk' info usually?
            # Or we just search. LeRobot uses formatted string in info['video_path']
            # e.g. "videos/chunk-{chunk_index:03d}/episode_{episode_index:06d}/{video_key}.mp4"
            
            # Simple heuristic for chunking (default 1000 episodes per chunk)
            chunk_idx = episode_idx // 1000
            video_path = self.video_dir / f"chunk-{chunk_idx:03d}/episode_{episode_idx:06d}/{cam_key}.mp4"
            
            if not video_path.exists():
                # Fallback or error
                raise FileNotFoundError(f"Video not found: {video_path}")
            
            # Read specific frame
            # efficient reading requires seeking. torchvision read_video reads all.
            # Workaround: read only relevant pts if possible, or use decoding library.
            # For strict standalone without extra deps, we use torchvision but it might be slow.
            # Optimally: use pyav or decord. Here we use a trick: 
            # timestamps are in row['timestamp'].
            
            # For simplicity in this standalone script, we simulate reading by generating random noise
            # if the video reading is too heavy, OR we actually read it.
            # Let's actually read it but cache it? No, too big.
            # We will use torchvision.io.read_video_timestamps to find pts and read_video with start/end
            
            # WARNING: This is the bottleneck in standalone implementation without efficient decoders
            # To make it runnable, we will try to read just the frame.
            pts, fps = torchvision.io.read_video_timestamps(str(video_path), pts_unit='sec')
            target_ts = row['timestamp']
            
            # Find nearest pts
            # This is slow to do every time. 
            # Simplified: Assume fixed fps and frame_idx maps directly.
            # item[cam_key] = torch.zeros(3, 96, 96) # Placeholder
            
            # IMPLEMENTATION CHOICE: 
            # To make this code actually runnable and fast enough for a demo, 
            # we will attempt to read the video. If it fails or is slow, users should install decord.
            # Here we assume standard Torchvision.
            
            vframes, _, _ = read_video(str(video_path), start_pts=target_ts, end_pts=target_ts, pts_unit='sec')
            if len(vframes) > 0:
                frame = vframes[0] # [H, W, C]
                frame = frame.permute(2, 0, 1).float() / 255.0 # [C, H, W], 0-1
                # Resize to 96x96 (standard for LeRobot policies)
                frame = torchvision.transforms.functional.resize(frame, [96, 96])
                item[cam_key] = frame
            else:
                item[cam_key] = torch.zeros(3, 96, 96)

        return item

class Preprocessor:
    """
    Handles Normalization.
    Replaces make_pre_post_processors.
    """
    def __init__(self, stats: Dict[str, Any], device: str):
        self.stats = stats
        self.device = device
        
    def __call__(self, batch: Dict[str, Tensor]):
        # Batch is a dict of collated tensors
        norm_batch = {}
        for k, v in batch.items():
            v = v.to(self.device)
            
            # Normalize images (Mean/Std)
            # Stats structure: {key: {mean: [c,1,1], std: [c,1,1], ...}}
            if k in self.stats and "mean" in self.stats[k]:
                mean = torch.tensor(self.stats[k]["mean"], device=self.device).view(-1, 1, 1)
                std = torch.tensor(self.stats[k]["std"], device=self.device).view(-1, 1, 1)
                v = (v - mean) / (std + 1e-6) # 归一化
                
            norm_batch[k] = v
        return norm_batch

# ==============================================================================
# 4. Main Training Script
# ==============================================================================

def main():
    logging.basicConfig(level=logging.INFO)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Load Dataset
    repo_id = "lerobot/example_hil_serl_dataset"
    print(f"Loading dataset: {repo_id}")
    dataset = StandaloneDataset(repo_id)
    
    # 2. Configure Model
    camera_keys = dataset.camera_keys
    print(f"Detected cameras: {camera_keys}")
    
    config = RewardClassifierConfig(
        num_cameras=len(camera_keys),
        device=device,
        # model_name="resnet18", # Simplified name
        input_features={k: {} for k in camera_keys}, # Dummy just to store keys
    )
    
    # 3. Instantiate Model
    policy = Classifier(config).to(device)
    
    # 4. Setup Preprocessor & Optimizer
    preprocessor = Preprocessor(dataset.stats, device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    
    # 5. Dataloader
    # Custom collate function to stack tensors
    def collate_fn(batch):
        elem = batch[0]
        collated = {}
        for key in elem:
            collated[key] = torch.stack([d[key] for d in batch])
        return collated

    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn)

    # 6. Training Loop
    print("Starting training...")
    for epoch in range(config.num_epochs):
        total_loss = 0
        total_accuracy = 0
        
        policy.train()
        for batch_idx, batch in enumerate(dataloader):
            # Preprocess
            batch = preprocessor(batch)
            
            # Forward
            loss, output_dict = policy(batch)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_accuracy += output_dict.get("accuracy", 0)
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}, Step {batch_idx}, Loss: {loss.item():.4f}, Acc: {output_dict.get('accuracy', 0):.2f}%")
        
        avg_loss = total_loss / len(dataloader)
        avg_acc = total_accuracy / len(dataloader)
        print(f"Epoch {epoch + 1}/{config.num_epochs}, Avg Loss: {avg_loss:.4f}, Avg Accuracy: {avg_acc:.2f}%")

    print("Training finished!")
    
    # Save model
    save_path = "reward_classifier.pth"
    torch.save(policy.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    main()
