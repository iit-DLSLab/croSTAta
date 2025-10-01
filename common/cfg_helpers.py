import argparse
import os
import random
import re
import sys
from dataclasses import is_dataclass
from typing import Any, Dict, TypeVar

import hydra
from omegaconf import DictConfig, OmegaConf

T = TypeVar("T")


# Helper function to convert any lists to tuples for immutability
def convert_lists_to_tuples(config: Dict[str, Any]) -> Dict[str, Any]:
    """Convert all lists in a dictionary to tuples recursively."""
    for key, value in config.items():
        if isinstance(value, list):
            config[key] = tuple(value)
        elif isinstance(value, dict):
            config[key] = convert_lists_to_tuples(value)
    return config


def get_checkpoint_path(
    log_path: str, run_dir: str = ".*", checkpoint: str = ".*", other_dirs: list[str] = None, sort_alpha: bool = True
) -> str:
    """Get path to the model checkpoint in input directory.

    The checkpoint file is resolved as: ``<log_path>/<run_dir>/<*other_dirs>/<checkpoint>``, where the
    :attr:`other_dirs` are intermediate folder names to concatenate. These cannot be regex expressions.

    If :attr:`run_dir` and :attr:`checkpoint` are regex expressions then the most recent (highest alphabetical order)
    run and checkpoint are selected. To disable this behavior, set the flag :attr:`sort_alpha` to False.

    Args:
        log_path: The log directory path to find models in.
        run_dir: The regex expression for the name of the directory containing the run. Defaults to the most
            recent directory created inside :attr:`log_path`.
        other_dirs: The intermediate directories between the run directory and the checkpoint file. Defaults to
            None, which implies that checkpoint file is directly under the run directory.
        checkpoint: The regex expression for the model checkpoint file. Defaults to the most recent
            torch-model saved in the :attr:`run_dir` directory.
        sort_alpha: Whether to sort the runs by alphabetical order. Defaults to True.
            If False, the folders in :attr:`run_dir` are sorted by the last modified time.

    Returns:
        The path to the model checkpoint.

    Raises:
        ValueError: When no runs are found in the input directory.
        ValueError: When no checkpoints are found in the input directory.

    """
    # check if runs present in directory
    try:
        # find all runs in the directory that math the regex expression
        runs = [run.path for run in os.scandir(log_path) if run.is_dir() and re.match(run_dir, run.name)]
        # sort matched runs by alphabetical order (latest run should be last)
        if sort_alpha:
            runs.sort()
        else:
            runs = sorted(runs, key=os.path.getmtime)
        # create last run file path
        if other_dirs is not None:
            run_path = os.path.join(runs[-1], *other_dirs)
        else:
            run_path = runs[-1]
    except IndexError:
        raise ValueError(f"No runs present in the directory: '{log_path}' match: '{run_dir}'.")

    # list all model checkpoints in the directory
    model_checkpoints = [f for f in os.listdir(run_path) if re.match(checkpoint, f)]
    # check if any checkpoints are present
    if len(model_checkpoints) == 0:
        raise ValueError(f"No checkpoints in the directory: '{run_path}' match '{checkpoint}'.")
    # sort alphabetically while ensuring that *_10 comes after *_9
    model_checkpoints.sort(key=lambda m: int(re.search(r"_(\d+)_", m).group(1)))
    # get latest matched checkpoint file
    checkpoint_file = model_checkpoints[-1]

    return os.path.join(run_path, checkpoint_file)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an RL agent with Stable-Baselines3.")
    parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
    parser.add_argument("--trajectory", action="store_true", default=False, help="Record trajectories during training.")
    parser.add_argument("--log_interval", type=int, default=10, help="Every many steps log training stats.")
    parser.add_argument("--val_interval", type=int, default=100, help="Every many steps record run validation.")
    parser.add_argument(
        "--val_episodes", type=int, default=20, help="How many simulation episodes to run in validation."
    )
    parser.add_argument(
        "--num_workers", type=int, default=0, help="Number of subprocesses to sample from a dataloader."
    )
    parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
    parser.add_argument("--rollout_steps", type=int, default=None, help="Number of env steps to collect per rollout.")
    parser.add_argument(
        "--n_epochs", type=int, default=None, help="Number of epoch/iterations to execute on a batch/rollout."
    )
    parser.add_argument("--batch_size", type=int, default=None, help="Number of samples per batch/rollout.")
    parser.add_argument(
        "--num_mini_batch", type=int, default=None, help="Number mini-batches/updates during a batch/rollout."
    )
    parser.add_argument(
        "--gradient_accumulation_steps", type=int, default=None, help="Number of steps of accumulation per mini-batch."
    )
    parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--agent", type=str, default=None, help="Name of the agent.")
    parser.add_argument("--envsim", type=str, default="maniskill", help="Simulation environment.")
    parser.add_argument("--wandb", action="store_true", default=None, help="Enable logging for wandb.")
    parser.add_argument("--device", type=str, default=None, help="Device to allocate the model on.")
    parser.add_argument("--tensorboard", action="store_true", default=None, help="Enable logging for tensorboard.")
    parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
    parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
    parser.add_argument("--save_interval", type=int, default=20000, help="Every many steps you want to save.")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume training from a checkpoint.")
    parser.add_argument("--noise", action="store_true", default=False, help="Introduce noise effects.")
    parser.add_argument("--experiment_name", type=str, default=None, help="Name of the experiment.")
    parser.add_argument(
        "--sim_device",
        type=str,
        default=None,
        help="Device to run the simulation on. If not specified it defaults to `device`",
    )
    parser.add_argument(
        "--wandb_run",
        type=str,
        default=None,
        help="Id of the wandb run to load when `resume`=True. If -1: will use the last run id.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Saved model checkpoint path. If `None` will load the last checkpoint in given `experiment_name` folder.",
    )
    parser.add_argument(
        "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
    )
    parser.add_argument("--teleop_device", type=str, default="keyboard", help="Device for interacting with environment")
    parser.add_argument("--teleop_sensitivity", type=float, default=1.0, help="Sensitivity factor.")

    # parse user-provided arguments
    args_cli, hydra_args = parser.parse_known_args()
    if args_cli.video:  # enable cameras to record video
        args_cli.enable_cameras = True
    if args_cli.seed == -1:  # randomization seed
        args_cli.seed = random.randint(0, 10000)
        print(f"SEED {args_cli.seed}")

    # clear out sys.argv for Hydra
    sys.argv = (
        [sys.argv[0]]
        + hydra_args
        + ["hydra.run.dir=.", "hydra.output_subdir=null", "hydra/job_logging=disabled", "hydra/hydra_logging=disabled"]
    )  # disable hydra logging

    return args_cli


def get_cfg(args_cli: argparse.Namespace) -> Dict[str, Any] | T:
    agent_cfg = {}

    current_dir = os.path.dirname(os.path.abspath(__file__))
    abs_config_path = os.path.normpath(os.path.join(current_dir, "../configs/agents"))

    @hydra.main(config_path=abs_config_path, config_name=args_cli.agent, version_base="1.3")
    def hydra_load_config(_cfg: DictConfig, _agent_cfg=None) -> None:
        nonlocal agent_cfg

        if len(args_cli.agent.split("/")) > 1:  # clean dict
            for i in range(len(args_cli.agent.split("/")) - 1):
                _cfg = OmegaConf.select(_cfg, args_cli.agent.split("/")[i])
        _agent_cfg = OmegaConf.to_container(_cfg, resolve=True)
        _agent_cfg["seed"] = args_cli.seed if args_cli.seed is not None else _agent_cfg["seed"]
        args_cli.seed = _agent_cfg["seed"] if args_cli.seed is None else args_cli.seed
        _agent_cfg["device"] = args_cli.device if args_cli.device is not None else _agent_cfg["device"]
        args_cli.device = _agent_cfg["device"] if args_cli.device is None else args_cli.device
        _agent_cfg["preprocessor_kwargs"]["task"] = (
            _agent_cfg["env_cfg"]["task"]
            if ("env_cfg" in _agent_cfg and "task" in _agent_cfg["env_cfg"])
            else args_cli.task
        )
        if _agent_cfg["policy_kwargs"] is not None:
            _agent_cfg["policy_kwargs"]["noise"] = args_cli.noise

        if args_cli.n_epochs is not None:
            _agent_cfg["n_epochs"] = args_cli.n_epochs
        if args_cli.batch_size is not None:
            _agent_cfg["batch_size"] = args_cli.batch_size
        if args_cli.num_mini_batch is not None:
            _agent_cfg["num_mini_batch"] = args_cli.num_mini_batch
        if args_cli.gradient_accumulation_steps is not None:
            _agent_cfg["gradient_accumulation_steps"] = args_cli.gradient_accumulation_steps

        agent_cfg = convert_lists_to_tuples(_agent_cfg)

    hydra_load_config()

    # If a config class is provided, instantiate it
    if getattr(args_cli, "config_class", None) is not None:
        config_class = args_cli.config_class
        if is_dataclass(config_class):
            expected_params = set(config_class.__dataclass_fields__.keys())
            filtered_config = {k: v for k, v in agent_cfg.items() if k in expected_params}
            agent_cfg = filtered_config
        agent_cfg = config_class(**agent_cfg)

    return agent_cfg
