"""Train G1 to step onto the still platform, starting from the walking model.

    python -m foresight_g1.scripts.train_step_up                     # short trial
    python -m foresight_g1.scripts.train_step_up --iterations 5000   # longer run
    python -m foresight_g1.scripts.train_step_up --resume logs/step_up/<run>/model_300.pt

Checkpoints and TensorBoard logs go to logs/step_up/. The walking model is only
read, never changed.
"""

import argparse
import copy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

import foresight_g1.environments.dynamic_playground  # noqa: F401
from foresight_g1.scripts.check_approach import CHECKPOINT, PROJECT_ROOT


TASK_ID = "ForesightG1-StepUp-v1"

# Typical size of the new height inputs, used to scale them.
GROUND_HEIGHT_STD_M = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--resume", type=Path, help="continue a step-up checkpoint")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "logs" / "step_up"
    )
    return parser.parse_args()


def widen_network(old: dict, new: dict) -> dict:
    """Copy a network into one with extra inputs at the end.

    The new inputs start with zero weight, so the network's output is the same
    as before until training changes it.
    """
    widened = {name: value.clone() for name, value in old.items()}
    extra = new["mlp.0.weight"].shape[1] - old["mlp.0.weight"].shape[1]
    if extra < 0:
        raise ValueError("The checkpoint has more inputs than this task.")

    def pad(name: str, value: float) -> None:
        tensor = widened[name]
        fill = torch.full(
            (tensor.shape[0], extra), value, dtype=tensor.dtype, device=tensor.device
        )
        widened[name] = torch.cat([tensor, fill], dim=1)

    pad("mlp.0.weight", 0.0)
    pad("obs_normalizer._mean", 0.0)
    pad("obs_normalizer._std", GROUND_HEIGHT_STD_M)
    pad("obs_normalizer._var", GROUND_HEIGHT_STD_M**2)
    return widened


def load_walking_model(runner, path: Path, device: str) -> None:
    """Load a flat-ground checkpoint into the step-up actor and critic."""
    saved = torch.load(path, map_location=device, weights_only=False)
    for network, key in (
        (runner.alg.actor, "actor_state_dict"),
        (runner.alg.critic, "critic_state_dict"),
    ):
        network.load_state_dict(widen_network(saved[key], network.state_dict()))


def main() -> None:
    args = parse_args()
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    start_from = args.resume or args.checkpoint
    if not start_from.exists():
        raise FileNotFoundError(f"Checkpoint not found: {start_from}")

    env_cfg = load_env_cfg(TASK_ID)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed

    agent_cfg = load_rl_cfg(TASK_ID)
    agent_cfg.seed = args.seed
    agent_cfg.logger = "tensorboard"
    agent_cfg.experiment_name = "step_up"
    agent_cfg.save_interval = args.save_interval
    # Start gently, so early updates do not wipe out the walking skill. The
    # adaptive schedule raises the rate again when it is safe.
    agent_cfg.algorithm.learning_rate = 1.0e-4

    log_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    # The runner edits the dictionary it is given, so log an untouched copy.
    agent_dict = asdict(agent_cfg)
    runner = load_runner_cls(TASK_ID)(
        env, copy.deepcopy(agent_dict), str(log_dir), device
    )
    if args.resume:
        runner.load(str(args.resume), map_location=device)
    else:
        load_walking_model(runner, args.checkpoint, device)

    dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
    dump_yaml(log_dir / "params" / "agent.yaml", agent_dict)
    print(f"[INFO] Starting from {start_from}")
    print(f"[INFO] Logging to {log_dir}")

    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    env.close()

    last = runner.current_learning_iteration
    print(f"\nFinal model: {log_dir / f'model_{last}.pt'}")


if __name__ == "__main__":
    main()
