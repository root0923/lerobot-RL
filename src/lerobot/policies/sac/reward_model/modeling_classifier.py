# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import logging
import os

import torch
from torch import Tensor, nn

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.sac.reward_model.configuration_classifier import RewardClassifierConfig
from lerobot.utils.constants import OBS_IMAGE, REWARD


class ClassifierOutput:
    """Wrapper for classifier outputs with additional metadata."""

    def __init__(
        self,
        logits: Tensor,
        probabilities: Tensor | None = None,
        hidden_states: Tensor | None = None,
    ):
        self.logits = logits
        self.probabilities = probabilities
        self.hidden_states = hidden_states

    def __repr__(self):
        return (
            f"ClassifierOutput(logits={self.logits}, "
            f"probabilities={self.probabilities}, "
            f"hidden_states={self.hidden_states})"
        )


class SpatialLearnedEmbeddings(nn.Module):
    def __init__(self, height, width, channel, num_features=8):
        """
        PyTorch implementation of learned spatial embeddings

        Args:
            height: Spatial height of input features
            width: Spatial width of input features
            channel: Number of input channels
            num_features: Number of output embedding dimensions
        """
        super().__init__()
        self.height = height
        self.width = width
        self.channel = channel
        self.num_features = num_features

        self.kernel = nn.Parameter(torch.empty(channel, height, width, num_features))
        nn.init.kaiming_normal_(self.kernel, mode="fan_in", nonlinearity="linear")

    def _reset_kernel(self, channel, height, width, device, dtype):
        self.channel = channel
        self.height = height
        self.width = width
        self.kernel = nn.Parameter(torch.empty(channel, height, width, self.num_features, device=device, dtype=dtype))
        nn.init.kaiming_normal_(self.kernel, mode="fan_in", nonlinearity="linear")

    def forward(self, features):
        """
        Forward pass for spatial embedding

        Args:
            features: Input tensor of shape [B, H, W, C] or [H, W, C] if no batch
        Returns:
            Output tensor of shape [B, C*F] or [C*F] if no batch
        """

        features = features.last_hidden_state if hasattr(features, "last_hidden_state") else features
        original_shape = features.shape
        if features.dim() == 3:
            features = features.unsqueeze(0)
        if features.dim() == 4 and features.shape[1] != self.channel and features.shape[-1] == self.channel:
            features = features.permute(0, 3, 1, 2).contiguous()
        if features.dim() == 4 and (
            features.shape[1] != self.channel or features.shape[2] != self.height or features.shape[3] != self.width
        ):
            self._reset_kernel(features.shape[1], features.shape[2], features.shape[3], features.device, features.dtype)

        features_expanded = features.unsqueeze(-1)
        kernel_expanded = self.kernel.unsqueeze(0)
        output = (features_expanded * kernel_expanded).sum(dim=(2, 3))
        output = output.view(output.size(0), -1)
        if len(original_shape) == 3:
            output = output.squeeze(0)
        return output


class Classifier(PreTrainedPolicy):
    """Image classifier built on top of a pre-trained encoder."""

    name = "reward_classifier"
    config_class = RewardClassifierConfig

    def __init__(
        self,
        config: RewardClassifierConfig,
    ):
        from transformers import AutoModel

        super().__init__(config)
        self.config = config

        # Set up encoder
        local_files_only = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        encoder = AutoModel.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        # Extract vision model if we're given a multimodal model
        if hasattr(encoder, "vision_model"):
            logging.info("Multimodal model detected - using vision encoder only")
            self.encoder = encoder.vision_model
            self.vision_config = encoder.config.vision_config
        else:
            self.encoder = encoder
            self.vision_config = getattr(encoder, "config", None)

        # Model type from config
        self.is_cnn = self.config.model_type == "cnn"

        # For CNNs, initialize backbone
        if self.is_cnn:
            self._setup_cnn_backbone()
            self.spatial_height, self.spatial_width, self.spatial_channels = self._infer_spatial_dims()

        self._freeze_encoder()

        # Extract image keys from input_features
        self.image_keys = [
            key.replace(".", "_") for key in config.input_features if key.startswith(OBS_IMAGE)
        ]

        if self.is_cnn:
            self.encoders = nn.ModuleDict()
            for image_key in self.image_keys:
                encoder = self._create_single_encoder()
                self.encoders[image_key] = encoder

        self._build_classifier_head()

    def _setup_cnn_backbone(self):
        """Set up CNN encoder"""
        if hasattr(self.encoder, "fc"):
            self.feature_dim = self.encoder.fc.in_features
            self.encoder = nn.Sequential(*list(self.encoder.children())[:-1])
        elif hasattr(self.encoder.config, "hidden_sizes"):
            self.feature_dim = self.encoder.config.hidden_sizes[-1]  # Last channel dimension
        else:
            raise ValueError("Unsupported CNN architecture")

    def _infer_spatial_dims(self):
        image_keys = [key for key in self.config.input_features if key.startswith(OBS_IMAGE)]
        if not image_keys:
            return 4, 4, self.feature_dim
        feature = self.config.input_features[image_keys[0]]
        if isinstance(feature, dict):
            shape = feature.get("shape")
        else:
            shape = feature.shape

        if not shape:
            return 4, 4, self.feature_dim
        dummy = torch.zeros(1, *shape)
        with torch.no_grad():
            out = self.encoder(dummy)
        features = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
        if features.dim() == 4:
            if features.shape[1] == self.feature_dim:
                _, channels, height, width = features.shape
                return height, width, channels
            if features.shape[-1] == self.feature_dim:
                height, width, channels = features.shape[1], features.shape[2], features.shape[3]
                return height, width, channels
        return 4, 4, self.feature_dim
    def _freeze_encoder(self) -> None:
        """Freeze the encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def _create_single_encoder(self):
        encoder = nn.Sequential(
            self.encoder,
            SpatialLearnedEmbeddings(
                height=self.spatial_height,
                width=self.spatial_width,
                channel=self.spatial_channels,
                num_features=self.config.image_embedding_pooling_dim,
            ),
            nn.Dropout(self.config.dropout_rate),
            nn.Linear(self.spatial_channels * self.config.image_embedding_pooling_dim, self.config.latent_dim),
            nn.LayerNorm(self.config.latent_dim),
            nn.Tanh(),
        )

        return encoder

    def _build_classifier_head(self) -> None:
        """Initialize the classifier head architecture."""
        # Get input dimension based on model type
        if self.is_cnn:
            input_dim = self.config.latent_dim
        else:  # Transformer models
            if hasattr(self.encoder.config, "hidden_size"):
                input_dim = self.encoder.config.hidden_size
            else:
                raise ValueError("Unsupported transformer architecture since hidden_size is not found")

        self.classifier_head = nn.Sequential(
            nn.Linear(input_dim * self.config.num_cameras, self.config.hidden_dim),
            nn.Dropout(self.config.dropout_rate),
            nn.LayerNorm(self.config.hidden_dim),
            nn.ReLU(),
            nn.Linear(
                self.config.hidden_dim,
                1 if self.config.num_classes == 2 else self.config.num_classes,
            ),
        )

    def _get_encoder_output(self, x: torch.Tensor, image_key: str) -> torch.Tensor:
        """Extract the appropriate output from the encoder."""
        with torch.no_grad():
            if self.is_cnn:
                # The HF ResNet applies pooling internally
                outputs = self.encoders[image_key](x)
                return outputs
            else:  # Transformer models
                outputs = self.encoder(x)
                return outputs.last_hidden_state[:, 0, :]

    def extract_images_and_labels(self, batch: dict[str, Tensor]) -> tuple[list, Tensor]:
        """Extract image tensors and label tensors from batch."""
        # Check for both OBS_IMAGE and OBS_IMAGES prefixes
        images = [batch[key] for key in self.config.input_features if key.startswith(OBS_IMAGE)]
        labels = batch[REWARD]

        return images, labels

    def predict(self, xs: list) -> ClassifierOutput:
        """Forward pass of the classifier for inference."""
        encoder_outputs = torch.hstack(
            [self._get_encoder_output(x, img_key) for x, img_key in zip(xs, self.image_keys, strict=True)]
        )
        logits = self.classifier_head(encoder_outputs)

        if self.config.num_classes == 2:
            logits = logits.squeeze(-1)
            probabilities = torch.sigmoid(logits)
        else:
            probabilities = torch.softmax(logits, dim=-1)

        return ClassifierOutput(logits=logits, probabilities=probabilities, hidden_states=encoder_outputs)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Standard forward pass for training compatible with train.py."""
        # Extract images and labels
        images, labels = self.extract_images_and_labels(batch)
        if labels.dim() > 1:
            labels = labels.view(labels.size(0), -1)
            if labels.size(1) == 1:
                labels = labels.squeeze(1)

        # Get predictions
        outputs = self.predict(images)

        # Calculate loss
        if self.config.num_classes == 2:
            # Binary classification
            loss = nn.functional.binary_cross_entropy_with_logits(outputs.logits, labels)
            predictions = (torch.sigmoid(outputs.logits) > 0.5).float()
        else:
            # Multi-class classification
            loss = nn.functional.cross_entropy(outputs.logits, labels.long())
            predictions = torch.argmax(outputs.logits, dim=1)

        # Calculate accuracy for logging
        correct = (predictions == labels).sum().item()
        total = labels.size(0)
        accuracy = 100 * correct / total

        # Return loss and metrics for logging
        output_dict = {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        }

        return loss, output_dict

    def normalize_inputs(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Normalize input features (images, state) using the configured normalization stats."""
        # Create a copy to avoid modifying the original batch in-place if needed elsewhere
        batch = batch.copy()
        
        for key in self.config.input_features:
            if key not in batch:
                continue
            
            # Skip if no normalization stats are available for this key
            if self.config.dataset_stats is None or key not in self.config.dataset_stats:
                continue

            stats = self.config.dataset_stats[key]
            
            # Determine normalization type based on stats keys
            # MEAN_STD (Gaussian)
            if "mean" in stats and "std" in stats:
                mean = torch.as_tensor(stats["mean"], device=batch[key].device, dtype=batch[key].dtype)
                std = torch.as_tensor(stats["std"], device=batch[key].device, dtype=batch[key].dtype)
                
                # Handle broadcasting based on tensor dimensions
                if batch[key].ndim == 4: # Image (B, C, H, W)
                    # For images, mean/std usually (C,), reshape to (1, C, 1, 1)
                    if mean.ndim == 1:
                        mean = mean.view(1, -1, 1, 1)
                        std = std.view(1, -1, 1, 1)
                elif batch[key].ndim == 2: # State (B, D)
                    if mean.ndim == 1:
                        mean = mean.view(1, -1)
                        std = std.view(1, -1)
                    
                batch[key] = (batch[key] - mean) / (std + 1e-8)
                
            # MIN_MAX ([-1, 1])
            elif "min" in stats and "max" in stats:
                min_val = torch.as_tensor(stats["min"], device=batch[key].device, dtype=batch[key].dtype)
                max_val = torch.as_tensor(stats["max"], device=batch[key].device, dtype=batch[key].dtype)
                
                # Handle broadcasting
                if batch[key].ndim == 2: # State (B, D)
                     if min_val.ndim == 1:
                        min_val = min_val.view(1, -1)
                        max_val = max_val.view(1, -1)
                
                # Scale to [0, 1] then to [-1, 1]
                batch[key] = 2 * (batch[key] - min_val) / (max_val - min_val + 1e-8) - 1

        return batch

    def normalize_targets(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Normalize target features (rewards) - currently a no-op as rewards are typically discrete/binary."""
        return batch

    def predict_reward(self, batch, threshold=0.5):
        """Eval method. Returns predicted reward with the decision threshold as argument."""
        # Check for both OBS_IMAGE and OBS_IMAGES prefixes
        model_device = next(self.parameters()).device
        batch = {
            key: (value.to(model_device) if isinstance(value, torch.Tensor) and value.device != model_device else value)
            for key, value in batch.items()
        }
        batch = self.normalize_inputs(batch)
        batch = self.normalize_targets(batch)

        # Extract images from batch dict
        images = [batch[key] for key in self.config.input_features if key.startswith(OBS_IMAGE)]

        if self.config.num_classes == 2:
            probs = self.predict(images).probabilities
            logging.debug(f"Predicted reward images: {probs}")
            return (probs > threshold).float()
        else:
            return torch.argmax(self.predict(images).probabilities, dim=1)

    def get_optim_params(self):
        """Return optimizer parameters for the policy."""
        return self.parameters()

    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """
        This method is required by PreTrainedPolicy but not used for reward classifiers.
        The reward classifier is not an actor and does not select actions.
        """
        raise NotImplementedError("Reward classifiers do not select actions")

    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """
        This method is required by PreTrainedPolicy but not used for reward classifiers.
        The reward classifier is not an actor and does not produce action chunks.
        """
        raise NotImplementedError("Reward classifiers do not predict action chunks")

    def reset(self):
        """
        This method is required by PreTrainedPolicy but not used for reward classifiers.
        The reward classifier is not an actor and does not select actions.
        """
        pass
