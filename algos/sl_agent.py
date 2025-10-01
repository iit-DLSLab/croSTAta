from typing import (
    Any,
    ClassVar,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import torch
from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin
from gymnasium import spaces
from imitation.algorithms import base
from imitation.data import types
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.vec_env import VecEnv

from algos.arch.lstm_policy import LSTMPolicy
from algos.arch.tcn_policy import TCNPolicy
from algos.arch.transformer_policy import TransformerPolicy
from algos.base.demonstration_algorithm import DemonstrationAlgorithm
from common.callbacks import BaseCallback
from common.datasets.lerobot_preprocessor import (  # noqa: F401,F403
    Lerobot_2_Agent,
    LerobotPreprocessor,
)
from common.envs.gym_preprocessor import Gym_2_Agent, GymPreprocessor  # noqa: F401,F403
from common.envs.maniskill_preprocessor import Maniskill_2_Agent  # noqa: F401,F403
from common.inference_agent import InferenceInterface
from common.utils import create_spaces_from_cfg

SelfSL = TypeVar("SelfSL", bound="SL")


class SL(DemonstrationAlgorithm, InferenceInterface):
    """Supervised Learning (SL) generic implementation where the loss is demanded to the policy"""

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        "TransformerPolicy": TransformerPolicy,
        "LSTMPolicy": LSTMPolicy,
        "TCNPolicy": TCNPolicy,
    }

    def __init__(
        self,
        policy: Optional[BasePolicy],
        env: Optional[Union[GymEnv, str]] = None,
        ds_input_shapes: Optional[Dict[str, Any]] = None,
        ds_output_shapes: Optional[Dict[str, Any]] = None,
        learning_rate: Union[float, Schedule] = 3e-4,
        lr_scheduler: Optional[str] = None,
        lr_warmup_fraction: Optional[float] = None,
        lr_linear_end_value: Optional[float] = 0,
        lr_linear_end_fraction: Optional[float] = 0.05,
        batch_size: int = 32,
        n_epochs: int = 32,
        demo_data_loader: Optional[torch.utils.data.DataLoader] = None,
        val_data_loader: Optional[torch.utils.data.DataLoader] = None,
        demonstrations: Optional[base.AnyTransitions] = None,
        val_demonstrations: Optional[base.AnyTransitions] = None,
        ent_coef: float = 1e-3,
        l2_coef: float = 0.0,
        weight_decay: float = 0.0,
        gradient_accumulation_steps: int = 1,
        mixed_precision: Optional[str] = None,
        max_grad_norm: Optional[float] = None,
        preprocessor_class: Union[Type[GymPreprocessor], Type[LerobotPreprocessor]] = None,
        preprocessor_kwargs: Optional[Dict[str, Any]] = None,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[str, torch.device] = "auto",
        _init_setup_model: bool = True,
    ):
        """
        Builds BC.

        :param policy: a Stable Baselines3 policy; if unspecified,
            defaults to `FeedForward32Policy`.
        :param env: The environment to learn from (if registered in Gym, can be str)
        :param learning_rate: The learning rate, it can be a function
            of the current progress remaining (from 1 to 0)
        :param batch_size: The number of samples in each batch of expert data.
        :param n_epochs:
        :param demonstrations: Demonstrations from an expert (optional). Transitions
            expressed directly as a `types.TransitionsMinimal` object, a sequence
            of trajectories, or an iterable of transition batches (mappings from
            keywords to arrays containing observations, etc).
        :param val_demonstrations: validation demonstrations (optional).
        :param ent_coef: scaling applied to the policy's entropy regularization.
        :param l2_coef: scaling applied to the policy's L2 regularization.
        :param tensorboard_log: the log location for tensorboard (if None, no logging)
        :param policy_kwargs: additional arguments to be passed to the policy on creation
        :param verbose: Verbosity level: 0 for no output, 1 for info messages (such as device or wrappers used),
            2 for debug messages
        :param seed: Seed for the pseudo random generators
        :param device: name/identity of device to place policy on.

        Raises:
            ValueError: If `weight_decay` is specified in `optimizer_kwargs` (use the
                parameter `l2_coef` instead)
        """
        self.demo_data_loader: Optional[Iterable[types.TransitionMapping]] = demo_data_loader
        self.val_data_loader: Optional[Iterable[types.TransitionMapping]] = val_data_loader
        self.batch_size = batch_size
        self.num_envs = batch_size
        self.n_epochs = n_epochs
        self.max_grad_norm = max_grad_norm
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.mixed_precision = mixed_precision
        self.preprocessor_class = preprocessor_class
        self.preprocessor_kwargs = preprocessor_kwargs
        self.ds_input_shapes = ds_input_shapes
        self.ds_output_shapes = ds_output_shapes

        super().__init__(
            policy=policy,
            env=env,
            learning_rate=learning_rate,
            lr_scheduler=lr_scheduler,
            lr_warmup_fraction=lr_warmup_fraction,
            lr_linear_end_value=lr_linear_end_value,
            lr_linear_end_fraction=lr_linear_end_fraction,
            demonstrations=demonstrations,
            val_demonstrations=val_demonstrations,
            n_epochs=n_epochs,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            seed=seed,
            _init_setup_model=_init_setup_model,
            supported_action_spaces=(
                spaces.Box,
                spaces.Discrete,
                spaces.MultiDiscrete,
                spaces.MultiBinary,
            ),
        )

    def _setup_model(self) -> None:
        self._setup_lr_schedule()
        if self.device.type == torch.device("cuda").type:
            torch.backends.cuda.matmul.allow_tf32 = True

        if self.demo_data_loader is None and self.demonstrations is not None:
            self.set_demonstrations(self.demonstrations, self.val_demonstrations)

        ds_observation_space, ds_action_space = create_spaces_from_cfg(self.ds_input_shapes, self.ds_output_shapes)

        if self.preprocessor_class is not None:
            self.preprocessor = (
                eval(self.preprocessor_class) if isinstance(self.preprocessor_class, str) else self.preprocessor_class
            )(
                observation_space=self.env.observation_space if self.env is not None else ds_observation_space,
                action_space=self.env.action_space if self.env is not None else ds_action_space,
                device=self.device,
                **self.preprocessor_kwargs,
            )
            self.observation_space = self.preprocessor.proc_observation_space
            self.action_space = self.preprocessor.proc_action_space
        else:
            self.observation_space = ds_observation_space
            self.action_space = ds_action_space
        self.set_random_seed(self.seed)  # after action_space definition

        self.policy = self.policy_class(
            self.observation_space,
            self.action_space,
            self.lr,
            **self.policy_kwargs,
        ).to(self.device)

        # Setup Accelerate support
        assert (
            self.batch_size % self.gradient_accumulation_steps == 0
            or self.batch_size / self.gradient_accumulation_steps < 1
        ), "The batch size should be divisible by the number of gradient accumulation steps."
        self.accelerator = Accelerator(
            gradient_accumulation_plugin=GradientAccumulationPlugin(
                sync_with_dataloader=self.batch_size / self.gradient_accumulation_steps >= 1,
                num_steps=self.gradient_accumulation_steps,
            ),
            mixed_precision=self.mixed_precision,
            cpu=torch.device("cpu") == self.device,
        )
        self.policy, self.demo_data_loader, self.policy.optimizer = self.accelerator.prepare(
            self.policy, self.demo_data_loader, self.policy.optimizer
        )

    def process_obs(self, *args, **kwargs):
        return self.preprocessor(*args, **kwargs) if self.preprocessor else (*args, *kwargs)

    def process_out_actions(self, *args, **kwargs):
        return self.preprocessor.forward_post(*args, **kwargs) if self.preprocessor else (*args, *kwargs)

    def predict_rollout(self, env: VecEnv, callback: Optional[BaseCallback], n_episodes: int) -> Tuple[float, int]:
        """
        Collect a single rollout for prediction/evaluation.

        :param env: The evaluation environment
        :param callback: Callback that will be called at each step
        :param n_episodes: number of episodes to execute
        :return: Tuple of (episode_reward, episode_length)
        """
        last_obs = self.process_obs(observations=env.reset())
        if callback is not None:
            callback.on_rollout_start()

        # Initialize tracking variables for each environment
        num_envs = env.num_envs
        episodes_completed = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        sum_rewards = torch.zeros(num_envs, device=self.device)
        sum_lengths = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        successes = torch.zeros(num_envs, device=self.device)
        current_rewards = torch.zeros(num_envs, device=self.device)
        current_lengths = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        last_episode_starts = torch.zeros((num_envs, 1), device=self.device)

        while not (episodes_completed >= n_episodes).all():

            with torch.no_grad():
                actions = self.policy.predict_batch(last_obs)
                # if current_lengths<=15:  # for analysis
                #     actions = actions*0

                actions = self.process_out_actions(actions)

            obs, rewards, dones, infos = env.step(actions)
            obs = self.process_obs(observations=obs)

            # Update episode tracking for each environment
            current_rewards += rewards
            current_lengths += 1

            # Update cumulative statistics for completed episodes
            completed_mask = dones & (episodes_completed < n_episodes)
            sum_rewards += completed_mask * current_rewards
            sum_lengths += completed_mask * current_lengths
            successes += dones * infos["success"].to(dones.device)
            episodes_completed += completed_mask

            if torch.any(dones):
                if hasattr(self.policy, "reset_memory"):
                    self.policy.reset_memory(dones)

            # Reset current episode trackers where episodes are done
            current_rewards *= ~dones
            current_lengths *= ~dones

            if callback is not None:
                callback.update_locals(locals())
                if not callback.on_step():
                    break

            last_obs = obs
            last_episode_starts = dones

        mean_rewards = (sum_rewards / n_episodes).cpu().mean()
        mean_lengths = (sum_lengths.float() / n_episodes).cpu().mean()
        mean_success = (successes / n_episodes).cpu().mean()

        return mean_success, mean_rewards, mean_lengths

    def train(self, batch):
        """Train on a single batch of demonstrations.

        Args:
            batch: Dictionary containing 'obs' and 'acts' keys

        Returns:
            N/A
        """
        self.logger.clear()
        self.logger.start_timer("s/batch")
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)

        with self.accelerator.accumulate(self.policy):
            obs, actions = self.process_obs(observations=batch["obs"], actions=batch["actions"])
            # Run the batch and compute loss
            loss_dict = self.policy.compute_loss(obs, actions)

            self.accelerator.backward(sum(loss_dict.values()))

            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                self.policy.optimizer.zero_grad()
                self._n_updates += 1

        # Logging
        self.logger.record("train/n_updates", self._n_updates)
        for k, v in loss_dict.items():
            self.logger.record(f"train/{k}", float(v) if v is not None else None)

        self.logger.stop_timer("s/batch", div=len(batch["obs"]))

    def test(self, batch, init_logs=True):
        """Train on a single batch of demonstrations.

        Args:
            batch: Dictionary containing 'obs' and 'acts' keys

        Returns:
            N/A
        """
        if init_logs:
            self.logger.clear()

        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        obs, actions = self.process_obs(observations=batch["obs"], actions=batch["actions"])
        # Run the batch and compute loss
        with torch.no_grad():
            loss_dict = self.policy.compute_loss(obs, actions)
        # Logging
        for k, v in loss_dict.items():
            self.logger.record(f"test/{k}", float(v) if v is not None else None)

    def learn(
        self: SelfSL,
        total_timesteps: int = None,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        val_interval: int = 100,
        tb_log_name: str = "PPO",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfSL:
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            val_interval=val_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _get_torch_save_params(self) -> Tuple[List[str], List[str]]:
        state_dicts = ["policy", "policy.optimizer", "preprocessor"]

        return state_dicts, []

    def _excluded_save_params(self) -> List[str]:
        return [
            "demo_data_loader",
            "val_data_loader",
            "demonstrations",
            "observation_space",
            "action_space",
        ] + super()._excluded_save_params()
