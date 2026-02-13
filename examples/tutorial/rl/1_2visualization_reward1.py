import argparse
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def resolve_dataset(path: str, repo_id: str | None):
    root = Path(path).expanduser()
    if repo_id is None:
        if (root / "meta" / "info.json").exists():
            return root.name, root
        repo_id = root.name
    if not (root / "meta" / "info.json").exists():
        candidate = root / repo_id
        if (candidate / "meta" / "info.json").exists():
            return repo_id, candidate
    return repo_id, root


def tensor_to_pil(t: torch.Tensor):
    if t.dim() == 4:
        t = t[0]
    if t.max() > 1:
        t = t / 255.0
    t = t.clamp(0, 1)
    return to_pil_image(t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--out", default="outputs/reward1_images")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    repo_id, root = resolve_dataset(args.dataset, args.repo_id)
    dataset = LeRobotDataset(repo_id=repo_id, root=str(root))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for idx in range(len(dataset)):
        item = dataset[idx]
        reward = item.get("next.reward")
        if isinstance(reward, torch.Tensor):
            reward_val = float(reward.view(-1)[0].item())
        else:
            reward_val = float(reward)
        if reward_val <= args.threshold:
            continue

        for cam_key in dataset.meta.camera_keys:
            if cam_key not in item:
                continue
            img = item[cam_key]
            if not isinstance(img, torch.Tensor):
                img = torch.tensor(img)
            pil = tensor_to_pil(img)
            cam_name = cam_key.replace(".", "_").replace("/", "_").replace("\\", "_")
            cam_dir = out_dir / cam_name
            cam_dir.mkdir(parents=True, exist_ok=True)
            pil.save(cam_dir / f"{idx:06d}.png")

        saved += 1
        if saved >= args.max_samples:
            break

    print(f"saved {saved} positive frames into {out_dir}")


if __name__ == "__main__":
    main()