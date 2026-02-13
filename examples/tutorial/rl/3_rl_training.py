import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _start_process(cmd: list[str], env: dict | None = None) -> subprocess.Popen:
    logging.info(" ".join(cmd))
    return subprocess.Popen(cmd, env=env)


def _apply_cpu_thread_limits(env: dict[str, str]) -> dict[str, str]:
    limits = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
        "TORCH_NUM_INTEROP_THREADS": "1",
        "OMP_WAIT_POLICY": "PASSIVE",
    }
    for key, value in limits.items():
        env.setdefault(key, value)
    return env

def _load_config(path: str) -> dict:
    config_path = Path(path).expanduser()
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_output_dir(cfg: dict, config_path: Path) -> tuple[dict, Path]:
    output_dir = cfg.get("output_dir")
    resume = bool(cfg.get("resume", False))
    if output_dir:
        output_path = Path(output_dir).expanduser()
        if output_path.exists() and not resume:
            suffix = time.strftime("%Y%m%d_%H%M%S")
            candidate = output_path.with_name(f"{output_path.name}_{suffix}")
            counter = 1
            while candidate.exists():
                candidate = output_path.with_name(f"{output_path.name}_{suffix}_{counter}")
                counter += 1
            updated = dict(cfg)
            updated["output_dir"] = str(candidate)
            new_config_name = f"{config_path.stem}_{suffix}_{counter}{config_path.suffix}" if counter > 1 else f"{config_path.stem}_{suffix}{config_path.suffix}"
            updated_path = config_path.with_name(new_config_name)
            with updated_path.open("w", encoding="utf-8") as f:
                json.dump(updated, f, indent=2)
            logging.info(
                f"输出目录已存在，自动切换到新目录: {candidate}，并生成配置: {updated_path}"
            )
            return updated, updated_path
    return cfg, config_path


def _maybe_fallback_teleop(cfg: dict, config_path: Path) -> tuple[dict, Path]:
    env_cfg = cfg.get("env", {})
    teleop_cfg = env_cfg.get("teleop", {})
    teleop_type = teleop_cfg.get("type")
    if teleop_type != "gamepad":
        return cfg, config_path
    if os.environ.get("LEROBOT_FORCE_GAMEPAD") == "1":
        return cfg, config_path
    input_dir = Path("/dev/input")
    has_gamepad = input_dir.exists() and any(input_dir.glob("js*"))
    if has_gamepad:
        return cfg, config_path
    updated = dict(cfg)
    updated_env = dict(env_cfg)
    updated_teleop = dict(teleop_cfg)
    updated_teleop["type"] = "keyboard_ee"
    updated_env["teleop"] = updated_teleop
    updated["env"] = updated_env
    suffix = time.strftime("%Y%m%d_%H%M%S")
    updated_path = config_path.with_name(f"{config_path.stem}_teleop_fallback_{suffix}{config_path.suffix}")
    with updated_path.open("w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2)
    logging.info(f"未检测到手柄，自动切换 teleop=keyboard_ee，并生成配置: {updated_path}")
    return updated, updated_path


def _print_overview(cfg: dict) -> None:
    output_dir = cfg.get("output_dir")
    steps = cfg.get("steps")
    log_freq = cfg.get("log_freq")
    save_freq = cfg.get("save_freq")
    policy = cfg.get("policy", {})
    env = cfg.get("env", {})
    online_steps = policy.get("online_steps")
    device = policy.get("device")
    dataset = cfg.get("dataset", {})
    teleop = env.get("teleop", {})
    teleop_type = teleop.get("type")

    logging.info("阶段 1/3: 启动 learner")
    logging.info("阶段 2/3: 启动 actor")
    logging.info("阶段 3/3: 进入在线交互与优化")
    logging.info(f"训练输出目录: {output_dir}")
    logging.info(f"设备: {device}")
    logging.info(f"训练步数(优化): {steps} | 在线交互步数: {online_steps}")
    logging.info(f"log_freq: {log_freq} | save_freq: {save_freq}")
    if dataset:
        logging.info(f"离线数据集: {dataset.get('repo_id')} | root: {dataset.get('root')}")

    if teleop_type == "gamepad":
        logging.info("操作提示(手柄): 左摇杆XY, 右摇杆竖直Z, RB=干预, LT=关夹爪, RT=开夹爪")
        logging.info("操作提示(手柄): Y=成功结束, A=失败结束, X=重录, B=退出")
    elif teleop_type == "keyboard":
        logging.info("操作提示(键盘): 方向键=XY, Shift/Shift_R=Z")
        logging.info("操作提示(键盘): Enter=成功, Backspace=失败, ESC=退出")
    else:
        logging.info(f"操作提示: teleop={teleop_type}，请参考对应遥操作设备按键映射")
    logging.info("干预数据: 标记为 is_intervention 的transition会进入 offline buffer")
    logging.info(f"干预数据保存位置: {output_dir}/dataset_offline (checkpoint 时保存)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["both", "learner", "actor"], default="both")
    parser.add_argument("--wait-before-actor", type=float, default=2.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, force=True)
    config_path = Path(args.config).expanduser()
    cfg = _load_config(str(config_path))
    cfg, config_path = _resolve_output_dir(cfg, config_path)
    cfg, config_path = _maybe_fallback_teleop(cfg, config_path)
    _print_overview(cfg)

    learner_cmd = [sys.executable, "-m", "lerobot.rl.learner", "--config_path", str(config_path)]
    actor_cmd = [sys.executable, "-m", "lerobot.rl.actor", "--config_path", str(config_path)]

    procs: list[subprocess.Popen] = []

    def shutdown(_sig, _frame):
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    if args.mode in {"both", "learner"}:
        learner_env = _apply_cpu_thread_limits(os.environ.copy())
        procs.append(_start_process(learner_cmd, env=learner_env))

    if args.mode in {"both", "actor"}:
        if args.mode == "both":
            time.sleep(args.wait_before_actor)
        actor_env = _apply_cpu_thread_limits(os.environ.copy())
        actor_env["LEROBOT_SKIP_OUTPUT_DIR_CHECK"] = "1"
        procs.append(_start_process(actor_cmd, env=actor_env))

    if not procs:
        return

    exit_code = 0
    try:
        if args.mode == "both":
            procs[-1].wait()
            for proc in procs[:-1]:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=10)
        else:
            procs[0].wait()
        exit_code = procs[0].returncode or 0
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
