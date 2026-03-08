"""Script to run inference/testing with a trained RL agent using Stable Baselines3."""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import gymnasium as gym

from algos import *  # noqa: F401,F403
from common.cfg_helpers import get_args, get_cfg
from common.utils import get_checkpoint_path


def main(args_cli, env_cfg, agent_cfg):
    if args_cli.envsim == "maniskill":
        import mani_skill.envs  # noqa: F401,F403
    from common.envs.sb3_env_wrapper import Sb3EnvStdWrapper, process_sb3_cfg

    def create_env():
        env = gym.make(args_cli.task, max_episode_steps=100, **env_cfg)
        env.unwrapped.max_episode_length = 100

        # Env specific's wrappers
        if args_cli.envsim == "maniskill":
            from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

            from common.envs.maniskill_wrapper import (
                FlattenActionSpaceWrapper,
                ManiSkillEnvStdWrapper,
            )

            env = ManiSkillVectorEnv(env, auto_reset=False, ignore_terminations=False, record_metrics=True)
            env = FlattenActionSpaceWrapper(env)
            env = ManiSkillEnvStdWrapper(env)

        env.reset()

        # SB3 wrapper env specific to data space (common between different data sources)
        env = Sb3EnvStdWrapper(env, backand_device=args_cli.device)
        return env

    # Load the trained model
    checkpoint_path = (
        args_cli.checkpoint
        if args_cli.checkpoint
        else get_checkpoint_path(
            os.path.join(
                "save",
                (
                    f"{args_cli.task}_{args_cli.experiment_name}"
                    if args_cli.task and args_cli.experiment_name
                    else args_cli.task or args_cli.experiment_name or ""
                ),
            ),
            ".*",
            "model_.*.zip",
        )
    )
    if not checkpoint_path:
        raise ValueError("No checkpoint found! Please specify a valid checkpoint path.")
    args_cli.checkpoint = checkpoint_path

    # Create and wrap the environment
    env = create_env()

    # Load the trained agent
    print(f"Loading model from {checkpoint_path}")
    agent_cfg = process_sb3_cfg(agent_cfg)
    agent = eval(agent_cfg.pop("agent_class")).load(checkpoint_path, env, overwrite_policy_arguments=False, **agent_cfg)

    # Run (official) evaluation
    # for s in [1, 2, 3]:  # Seeds used for trajectory analysis: recovery PegInsertionSide 88(2); success UnitreeG1TransportBox 88(7); fail TweoRobotStackCube 88(6); recovery StackCube 88(22); 
        # agent.set_random_seed(s)
    success, mean_reward, mean_length = agent.predict_episodes(env=env, n_eval_episodes=args_cli.val_episodes, deterministic=True)
        # Print results
        # print(f"Seed: {s:.2f}")
    print(f"success_rate: {success:.2f}")
    print(f"mean_reward: {mean_reward:.2f}")
    print(f"mean_episode_length: {mean_length:.2f}")

    env.close()


if __name__ == "__main__":
    args_cli = get_args()

    if args_cli.envsim == "maniskill":
        from mani_skill import Pose
        agent_cfg = get_cfg(args_cli)
        env_cfg = {"obs_mode":"state+rgb",
                   "control_mode":"pd_joint_delta_pos", "sim_backend": args_cli.sim_device,
                   "num_envs": args_cli.num_envs, "render_mode": "rgb_array" if args_cli.video else "rgb_array"}
        if args_cli.task == "StackCube-v1":
            env_cfg["sensor_configs"] = {"base_camera": {"width": 640, "height": 480},
                                         "hand_camera": {"fov": 2.3707963267948966, "pose": Pose.create_from_pq(p=[0., -0.01, 0.], q=[0.9848, 0., -0.1736, 0.]), "width": 640, "height": 480}}
        elif args_cli.task == "PegInsertionSide-v1":
            env_cfg["sensor_configs"] = {"base_camera": {"fov": 1.1707963267948966, "pose": Pose.create_from_pq(p=[0.0000, -0.4000, 0.02500], q=[0.6980, 0.1133, -0.1133, 0.6980]), "width": 640, "height": 480},
                                        "hand_camera": {"fov": 2.3707963267948966, "pose": Pose.create_from_pq(p=[0., -0.01, 0.], q=[0.9848, 0., -0.1736, 0.]), "width": 640, "height": 480}}
        elif args_cli.task == "TwoRobotStackCube-v1":
            env_cfg["sensor_configs"] = {"base_camera": {"width": 640, "height": 480}}
        elif args_cli.task == "UnitreeG1TransportBox-v1":
            env_cfg["sensor_configs"] = {"base_camera": {"width": 640, "height": 480}, "head_camera": {"width": 640, "height": 480}}
        else:
            env_cfg["sensor_configs"] = {"base_camera": {"width": 640, "height": 480}, "hand_camera": {"width": 640, "height": 480}}

    # launch script
    main(args_cli, env_cfg, agent_cfg)
