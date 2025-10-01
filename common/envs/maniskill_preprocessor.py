import numpy as np
import torch
from gymnasium import spaces

from common.envs.gym_preprocessor import Gym_2_Agent


class Maniskill_2_Agent(Gym_2_Agent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        if self.task == "UnitreeG1TransportBox-v1":
            self.proc_observation_space = spaces.Dict(
                {
                    "privileged": spaces.Box(low=-1, high=1, shape=(27,), dtype=np.float32),
                    "state": spaces.Box(low=-10, high=10, shape=(25,), dtype=np.float32),
                    "images": spaces.Box(low=-1, high=1, shape=(2, 3, 94, 94), dtype=np.float32),
                }
            )
        elif self.task == "StackCube-v1":
            self.proc_observation_space = spaces.Dict(
                {
                    "privileged": spaces.Box(low=-1, high=1, shape=(30,), dtype=np.float32),
                    "state": spaces.Box(low=-10, high=10, shape=(9,), dtype=np.float32),
                    "images": spaces.Box(low=-1, high=1, shape=(2, 3, 94, 94), dtype=np.float32),
                }
            )
        elif self.task == "PegInsertionSide-v1":
            self.proc_observation_space = spaces.Dict(
                {
                    "privileged": spaces.Box(low=-1, high=1, shape=(27,), dtype=np.float32),
                    "state": spaces.Box(low=-10, high=10, shape=(9,), dtype=np.float32),
                    "images": spaces.Box(low=-1, high=1, shape=(2, 3, 94, 94), dtype=np.float32),
                }
            )
        elif self.task == "TwoRobotStackCube-v1":
            self.proc_observation_space = spaces.Dict(
                {
                    "privileged": spaces.Box(low=-1, high=1, shape=(40,), dtype=np.float32),
                    "state": spaces.Box(low=-10, high=10, shape=(18,), dtype=np.float32),
                    "images": spaces.Box(low=-1, high=1, shape=(1, 3, 94, 94), dtype=np.float32),
                }
            )

    def forward(self, observations=None):
        assert isinstance(observations, dict), "Processing implemented only for `Dict` observations"
        norm_obs = self.normalize_observations(self.preprocess_observations(observations))

        # Truncate taking only the firsts elements which are the joint positions as requested by the policy
        norm_obs["privileged"] = norm_obs["state"][..., -self.proc_observation_space["privileged"].shape[-1] :]
        if self.task == "TwoRobotStackCube-v1":
            norm_obs["state"] = torch.cat([norm_obs["state"][..., :9], norm_obs["state"][..., 18 : 18 + 9]], -1)
        else:
            norm_obs["state"] = norm_obs["state"][..., : self.proc_observation_space["state"].shape[-1]]
        norm_obs["images"] = torch.stack([norm_obs["images"][k] for k in norm_obs["images"]], dim=-4)

        return norm_obs
