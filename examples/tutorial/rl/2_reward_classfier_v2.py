import argparse
import json
import logging
import math
import os
from pathlib import Path
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.sac.reward_model.configuration_classifier import RewardClassifierConfig
from lerobot.policies.sac.reward_model.modeling_classifier import Classifier

logger = logging.getLogger(__name__)


class SuccessWindowDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: LeRobotDataset, steps_after_success: int):
        self.dataset = dataset
        self.steps_after_success = int(steps_after_success)
        self.meta = dataset.meta
        self.positive_indices: set[int] | None = None
        if self.steps_after_success <= 0:
            return

        index_map: dict[tuple[int, int], int] = {}
        success_frames: list[tuple[int, int]] = []
        for idx in range(len(dataset)):
            item = dataset[idx]
            ep = int(item["episode_index"].item())
            frame = int(item["frame_index"].item())
            index_map[(ep, frame)] = idx
            reward = float(item["next.reward"].item())
            if reward > 0.5:
                success_frames.append((ep, frame))

        positive_indices: set[int] = set()
        for ep, frame in success_frames:
            for f in range(frame, frame + self.steps_after_success + 1):
                idx = index_map.get((ep, f))
                if idx is not None:
                    positive_indices.add(idx)

        self.positive_indices = positive_indices

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        item = self.dataset[idx]
        reward = item.get("next.reward")
        if not isinstance(reward, torch.Tensor):
            reward = torch.tensor(reward)
        reward = reward.float().view(-1)
        if self.positive_indices is not None and idx in self.positive_indices:
            reward = torch.ones_like(reward)
        item["next.reward"] = reward
        return item


def _build_image_transforms(input_features: dict) -> object | None:
    visual_shapes = []
    for key, feature in input_features.items():
        if isinstance(feature, dict) and feature.get("type") == "VISUAL":
            shape = feature.get("shape")
            if shape and len(shape) == 3:
                visual_shapes.append(shape)
    if not visual_shapes:
        return None

    _, height, width = visual_shapes[0]
    try:
        from torchvision.transforms import v2 as T
    except Exception:
        from torchvision import transforms as T
    return T.Resize((height, width))


def _resolve_input_features(dataset: LeRobotDataset, policy_cfg: dict) -> dict:
    input_features = policy_cfg.get("input_features") or {}
    if input_features:
        return input_features
    features = dataset.meta.features
    visual_features = {
        key: {"type": "VISUAL", "shape": list(ft["shape"])}
        for key, ft in features.items()
        if key.startswith("observation.images.")
    }
    return visual_features


def _sanitize_value(value: object) -> tuple[object, int]:
    if isinstance(value, torch.Tensor):
        if torch.isfinite(value).all():
            return value, 0
        bad = ~torch.isfinite(value)
        count = int(bad.sum().item())
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        return value, count
    if isinstance(value, dict):
        total = 0
        updated = {}
        for k, v in value.items():
            new_v, cnt = _sanitize_value(v)
            updated[k] = new_v
            total += cnt
        return updated, total
    if isinstance(value, (list, tuple)):
        total = 0
        items = []
        for v in value:
            new_v, cnt = _sanitize_value(v)
            items.append(new_v)
            total += cnt
        return (type(value)(items), total)
    return value, 0


def _sanitize_batch(batch: dict) -> tuple[dict, int]:
    updated, total = _sanitize_value(batch)
    return updated, total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, force=True)
    logger.setLevel(logging.INFO)

    logger.info(f"Loading config: {args.config}")
    with open(args.config, "r") as f:
        cfg = json.load(f)

    dataset_cfg = cfg["dataset"]
    policy_cfg = cfg["policy"]

    repo_id = dataset_cfg["repo_id"]
    root_cfg = dataset_cfg.get("root")
    dataset_root = Path(root_cfg).expanduser() if root_cfg else None
    if dataset_root is not None:
        if not (dataset_root / "meta" / "info.json").exists():
            candidate = dataset_root / repo_id
            if (candidate / "meta" / "info.json").exists():
                dataset_root = candidate
    logger.info(f"Loading dataset repo_id={repo_id} root={dataset_root}")
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=str(dataset_root) if dataset_root is not None else None,
        image_transforms=None,
    )

    input_features = _resolve_input_features(dataset, policy_cfg)
    image_transforms = _build_image_transforms(input_features)
    if image_transforms is not None:
        dataset = LeRobotDataset(
            repo_id=repo_id,
            root=str(dataset_root) if dataset_root is not None else None,
            image_transforms=image_transforms,
        )
    logger.info(f"Dataset loaded. frames={len(dataset)} cameras={dataset.meta.camera_keys}")

    steps_after_success = int(cfg.get("number_of_steps_after_success", 0))
    if steps_after_success > 0:
        dataset = SuccessWindowDataset(dataset, steps_after_success)

    device = policy_cfg.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model_name = policy_cfg.get("model_name", "helper2424/resnet10")
    local_model_path = policy_cfg.get("local_model_path")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    logger.info(f"Model config: model_name={model_name} local_model_path={local_model_path}")
    if local_model_path:
        local_path = Path(local_model_path).expanduser()
        if not local_path.exists():
            raise FileNotFoundError(f"Local model path not found: {local_path}")
        model_name = str(local_path)
        logger.info(f"Using local backbone model: {model_name}")
    else:
        candidate = Path(model_name).expanduser()
        if candidate.exists():
            model_name = str(candidate)
            logger.info(f"Using local backbone model: {model_name}")
    policy_config = RewardClassifierConfig(
        num_cameras=policy_cfg.get("num_cameras", len(dataset.meta.camera_keys)),
        device=device,
        model_name=model_name,
        model_type=policy_cfg.get("model_type", "cnn"),
        num_classes=policy_cfg.get("num_classes", 2),
        hidden_dim=policy_cfg.get("hidden_dim", 256),
        dropout_rate=policy_cfg.get("dropout_rate", 0.1),
        learning_rate=policy_cfg.get("learning_rate", 1e-4),
        grad_clip_norm=cfg.get("optimizer", {}).get("grad_clip_norm", 1.0),
        input_features=input_features,
    )

    policy = Classifier(policy_config)
    policy.to(device)
    optimizer = policy_config.get_optimizer_preset().build(policy.parameters())
    preprocessor, _ = make_pre_post_processors(policy_cfg=policy_config, dataset_stats=dataset.meta.stats)

    batch_size = int(cfg.get("batch_size", 16))
    num_workers = int(cfg.get("num_workers", 4))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    logger.info("Warming up dataloader (first batch)...")
    warmup_start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    warmup_end = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    if warmup_start and warmup_end:
        warmup_start.record()
    try:
        _ = next(iter(dataloader))
    except Exception as e:
        logger.warning(f"Failed to fetch first batch: {e}")
        logger.warning("建议将 num_workers 设置为 0 以排查视频解码阻塞问题")
    if warmup_start and warmup_end:
        warmup_end.record()
        torch.cuda.synchronize()
        logger.info(f"Dataloader warmup time: {warmup_start.elapsed_time(warmup_end):.1f} ms")

    use_amp = bool(policy_cfg.get("use_amp", False))
    if device == "cuda":
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_ctx = torch.cuda.amp.autocast(enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        autocast_ctx = nullcontext()
    grad_clip_norm = float(policy_config.grad_clip_norm or 0.0)

    steps = int(cfg.get("steps", 5000))
    log_freq = int(cfg.get("log_freq", 10))
    save_freq = int(cfg.get("save_freq", 1000))
    save_checkpoint = bool(cfg.get("save_checkpoint", True))
    output_dir = Path(cfg.get("output_dir", "outputs/reward_classifier_v2"))
    output_dir.mkdir(parents=True, exist_ok=True)

    wandb_cfg = cfg.get("wandb", {})
    if wandb_cfg.get("enable", False):
        import wandb

        wandb.init(project=wandb_cfg.get("project", "reward-classifier"), name=cfg.get("job_name"))

    data_iter = iter(dataloader)
    policy.train()
    logger.info(f"Training steps: {steps} | batch_size={batch_size} | num_workers={num_workers}")
    for step in range(1, steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        batch = preprocessor(batch)
        batch, nan_count = _sanitize_batch(batch)
        if nan_count > 0 and (step == 1 or step % log_freq == 0):
            logger.warning(f"Detected {nan_count} NaN/Inf values in batch, replaced with 0")

        optimizer.zero_grad()
        with autocast_ctx:
            loss, output_dict = policy.forward(batch)
        if not torch.isfinite(loss):
            if use_amp and device == "cuda":
                logger.warning("Non-finite loss detected, disabling AMP for stability")
                use_amp = False
                scaler = torch.cuda.amp.GradScaler(enabled=False)
                autocast_ctx = nullcontext()
            logger.warning(f"Non-finite loss at step {step}, skipping optimizer step")
            continue

        scaler.scale(loss).backward()
        if grad_clip_norm > 0.0:
            if device == "cuda" and use_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        if step % log_freq == 0 or step == 1 or step == steps:
            acc = float(output_dict.get("accuracy", 0.0))
            logger.info(f"Step {step}/{steps} | Loss: {loss.item():.4f} | Acc: {acc:.2f}%")
            if wandb_cfg.get("enable", False):
                wandb.log({"loss": loss.item(), "accuracy": acc, "step": step})
        elif step % max(1, steps // 20) == 0:
            logger.info(f"Progress: {step}/{steps}")

        if save_checkpoint and step % save_freq == 0:
            ckpt_dir = output_dir / f"checkpoint_step_{step}"
            policy.save_pretrained(ckpt_dir)

    policy.save_pretrained(output_dir / "final")
    print('reward classifier v2 training done,output_dir: ', output_dir)


if __name__ == "__main__":
    main()
