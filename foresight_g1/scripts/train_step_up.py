"""Train G1 to step onto the still platform, starting from the walking model.

    python -m foresight_g1.scripts.train_step_up                     # short trial
    python -m foresight_g1.scripts.train_step_up --iterations 5000   # longer run
    python -m foresight_g1.scripts.train_step_up --resume logs/step_up/<run>/model_300.pt

Checkpoints and TensorBoard logs go to logs/step_up/. The walking model is only
read, never changed.
"""

import argparse
import copy
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

import foresight_g1.environments.dynamic_playground  # noqa: F401
from foresight_g1.scripts.check_approach import CHECKPOINT, PROJECT_ROOT


TASK_ID = "ForesightG1-StepUp-v1"

# Typical size of the new height inputs, used to scale them.
GROUND_HEIGHT_STD_M = 0.05


def newest_model(*folders: str) -> Path | None:
    """Newest saved model in these folders of logs/, by default in all of them."""
    models = [
        path
        for folder in folders or ("step_up", "moving_step_up", "sensor_step_up")
        for path in (PROJECT_ROOT / "logs" / folder).glob("*/model_*.pt")
    ]
    return max(models, key=lambda path: path.stat().st_mtime, default=None)


def parse_args(
    description: str,
    checkpoint: Path | None,
    iterations: int,
    output: Path,
    num_envs: int = 4096,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint)
    parser.add_argument("--resume", type=Path, help="continue one of this task's models")
    parser.add_argument("--iterations", type=int, default=iterations)
    parser.add_argument("--num-envs", type=int, default=num_envs)
    parser.add_argument(
        "--flat-fraction",
        type=float,
        help="share of robots that practise flat walking (default: the task's own)",
    )
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=output)
    args = parser.parse_args()
    if args.resume is None and args.checkpoint is None:
        parser.error("no model to start from, use --checkpoint")
    if args.flat_fraction is not None and not 0.0 <= args.flat_fraction < 1.0:
        parser.error("--flat-fraction must be at least 0 and below 1")
    return args


def widen_network(
    old: dict, new: dict, new_input_std: float = GROUND_HEIGHT_STD_M
) -> dict:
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
    pad("obs_normalizer._std", new_input_std)
    pad("obs_normalizer._var", new_input_std**2)
    return widened


def load_networks(runner, path: Path, device: str, new_input_std: float) -> None:
    """Load an earlier model into the actor and critic, adding any new inputs."""
    saved = torch.load(path, map_location=device, weights_only=False)
    for network, key in (
        (runner.alg.actor, "actor_state_dict"),
        (runner.alg.critic, "critic_state_dict"),
    ):
        weights = widen_network(saved[key], network.state_dict(), new_input_std)
        network.load_state_dict(weights)


def shrink_random_movements(runner, last_share: float, iterations: int) -> None:
    """Lower the limit for every joint's random movements after each update."""
    size = runner.alg.actor.distribution.std_param
    first_size = size.detach().clone()
    update = runner.alg.update
    updates = 0

    def update_and_shrink():
        nonlocal updates
        losses = update()
        updates += 1
        done = min(updates / iterations, 1.0)
        limit = first_size * (1.0 - done * (1.0 - last_share))
        with torch.no_grad():
            size.copy_(torch.minimum(size, limit))
        return losses

    runner.alg.update = update_and_shrink


def train(
    task_id: str,
    args: argparse.Namespace,
    new_input_std: float,
    change_cfg: Callable[[ManagerBasedRlEnvCfg], None] | None = None,
    wrapper: type[RslRlVecEnvWrapper] = RslRlVecEnvWrapper,
    last_random_share: float | None = None,
) -> None:
    """Train a task.

    With `last_random_share`, the random movements that G1 tries out shrink steadily
    to this share of their size at the start.
    """
    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    start_from = args.resume or args.checkpoint
    if not start_from.exists():
        raise FileNotFoundError(f"Checkpoint not found: {start_from}")

    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    if args.flat_fraction is not None:
        env_cfg.commands["twist"].flat_fraction = args.flat_fraction
    if change_cfg is not None:
        change_cfg(env_cfg)

    agent_cfg = load_rl_cfg(task_id)
    agent_cfg.seed = args.seed
    agent_cfg.logger = "tensorboard"
    agent_cfg.experiment_name = args.output.name
    agent_cfg.save_interval = args.save_interval
    # Start gently, so early updates do not wipe out what G1 can already do. The
    # adaptive schedule raises the rate again when it is safe.
    agent_cfg.algorithm.learning_rate = 1.0e-4

    log_dir = args.output / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    env = wrapper(
        ManagerBasedRlEnv(cfg=env_cfg, device=device),
        clip_actions=agent_cfg.clip_actions,
    )
    # The runner edits the dictionary it is given, so log an untouched copy.
    agent_dict = asdict(agent_cfg)
    runner = load_runner_cls(task_id)(
        env, copy.deepcopy(agent_dict), str(log_dir), device
    )
    if args.resume:
        runner.load(str(args.resume), map_location=device)
    else:
        load_networks(runner, args.checkpoint, device, new_input_std)

    if last_random_share is not None:
        shrink_random_movements(runner, last_random_share, args.iterations)

    dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
    dump_yaml(log_dir / "params" / "agent.yaml", agent_dict)
    print(f"[INFO] Starting from {start_from}")
    print(f"[INFO] Logging to {log_dir}")

    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    env.close()

    last = runner.current_learning_iteration
    print(f"\nFinal model: {log_dir / f'model_{last}.pt'}")


def main() -> None:
    args = parse_args(
        description=__doc__.splitlines()[0],
        checkpoint=CHECKPOINT,
        iterations=300,
        output=PROJECT_ROOT / "logs" / "step_up",
    )
    train(TASK_ID, args, new_input_std=GROUND_HEIGHT_STD_M)


if __name__ == "__main__":
    main()
