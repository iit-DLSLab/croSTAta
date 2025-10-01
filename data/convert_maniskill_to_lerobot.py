"""
Convert ManiSkill demonstration datasets to LeRobot format.

This script converts ManiSkill HDF5 trajectory datasets to the LeRobot standard format,
which uses Parquet files for trajectory data and MP4 files for video observations.

Usage:
    python convert_maniskill_to_lerobot.py \
        --input-dir /path/to/maniskill/dataset \
        --output-dir /path/to/lerobot/dataset \
        --env-id PickCube-v1 \
        --fps 30 \
        --video-backend cv2
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm


class ManiSkillToLeRobotConverter:
    """Converts ManiSkill datasets to LeRobot format."""

    def __init__(
        self,
        input_dir: Path,
        output_dir: Path,
        env_id: str,
        fps: int = 10,
        video_backend: str = "cv2",
        chunk_size: int = 1000,
        image_size: Tuple[int, int] = (480, 640),
        compress_videos: bool = True,
        video_codec: str = "libx264",
        replay_with_obs: bool = False,
        obs_mode: str = "rgb",
        camera_names: List[str] = None,
        target_control_mode: str = None,
        max_episodes: int = None,
        filter_static_steps_flag: bool = False,
        clip_actions: bool = False,
        static_threshold: float = 1e-3,
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.env_id = env_id
        self.fps = fps
        self.video_backend = video_backend
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.compress_videos = compress_videos
        self.video_codec = video_codec
        self.replay_with_obs = replay_with_obs
        self.obs_mode = obs_mode
        self.clip_actions = clip_actions
        self.target_control_mode = target_control_mode  # Control mode to use during replay
        self.filter_static_steps_flag = filter_static_steps_flag
        self.static_threshold = static_threshold
        self.max_episodes = max_episodes  # Maximum number of episodes to convert
        self.camera_names = camera_names or ["base_camera", "wrist_camera"]

        # Global frame index for continuous indexing across episodes
        self.global_frame_index = 0
        self.avg = []

        # Storage for state dimension names
        self._state_names = []

        # Storage for created video keys - CRITICAL: These are the keys that will be in info.json
        self._video_keys = set()

        # Create output directory structure
        self.data_dir = self.output_dir / "data"
        self.video_dir = self.output_dir / "videos"
        self.meta_dir = self.output_dir / "meta"

        for dir_path in [self.data_dir, self.video_dir, self.meta_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

    def load_maniskill_dataset(self) -> Tuple[Dict, List[Dict]]:
        """Load ManiSkill HDF5 dataset and JSON metadata."""
        # Find HDF5 and JSON files
        h5_files = list(self.input_dir.glob("*.h5"))
        if not h5_files:
            raise FileNotFoundError(f"No .h5 files found in {self.input_dir}")

        print(f"Found {len(h5_files)} H5 files: {[f.name for f in h5_files]}")

        all_episodes = []
        merged_metadata = None
        total_episodes_count = 0

        # Load trajectory data and metadata from all H5 files
        trajectories = []

        for h5_file in h5_files:
            json_file = h5_file.with_suffix(".json")

            if not json_file.exists():
                raise FileNotFoundError(f"JSON metadata file not found: {json_file}")

            print(f"Loading metadata from {json_file.name}")

            # Load metadata for this H5 file
            with open(json_file) as f:
                file_metadata = json.load(f)

            # Initialize merged_metadata with the first file's metadata
            if merged_metadata is None:
                merged_metadata = file_metadata.copy()
                # Keep env_info and other global settings from first file
                # But reset episodes list as we'll aggregate from all files
                merged_metadata["episodes"] = []

            # Add episodes from this file to the aggregated list
            file_episodes = file_metadata.get("episodes", [])

            # Update episode IDs to be globally unique across all files
            for episode in file_episodes:
                # Update episode_id to be globally unique
                original_episode_id = episode["episode_id"]
                new_episode_id = total_episodes_count
                episode["episode_id"] = new_episode_id
                episode["source_h5_file"] = h5_file.name  # Track which file this came from
                episode["original_episode_id"] = original_episode_id  # Keep original ID for reference

                all_episodes.append(episode)
                total_episodes_count += 1

            print(f"  Added {len(file_episodes)} episodes from {h5_file.name}")

            # Load trajectories from this H5 file
            with h5py.File(h5_file, "r") as f:
                for episode_info in file_episodes:
                    original_episode_id = episode_info["original_episode_id"]
                    traj_key = f"traj_{original_episode_id}"

                    if traj_key in f:
                        traj_data = self._load_h5_group_recursive(f[traj_key])
                        traj_data["obs"] = {}  # kill this field to not finish RAM
                        # Use the updated episode_info with new episode_id
                        updated_episode_info = next(
                            ep
                            for ep in all_episodes
                            if ep["original_episode_id"] == original_episode_id and ep["source_h5_file"] == h5_file.name
                        )
                        traj_data["episode_info"] = updated_episode_info
                        trajectories.append(traj_data)

        # Update the merged metadata with aggregated information
        merged_metadata["episodes"] = all_episodes

        # Update any global counts if they exist in the metadata
        if "total_episodes" in merged_metadata:
            merged_metadata["total_episodes"] = total_episodes_count

        # Update any total steps count if present
        total_steps = sum(episode.get("elapsed_steps", 0) for episode in all_episodes)
        if "total_steps" in merged_metadata:
            merged_metadata["total_steps"] = total_steps

        # Add information about the source files
        merged_metadata["source_h5_files"] = [f.name for f in h5_files]
        merged_metadata["num_source_files"] = len(h5_files)

        print(f"Successfully loaded {total_episodes_count} episodes from {len(h5_files)} H5 files")
        print(f"Total steps across all episodes: {total_steps}")

        return merged_metadata, trajectories

    def _load_h5_group_recursive(self, group: h5py.Group) -> Dict:
        """Recursively load HDF5 group data."""
        data = {}
        for key in group.keys():
            try:
                if isinstance(group[key], h5py.Dataset):
                    data[key] = group[key][:]
                elif isinstance(group[key], h5py.Group):
                    data[key] = self._load_h5_group_recursive(group[key])
            except Exception as e:
                print(f"Warning: Could not load key '{key}': {e}")
                continue
        return data

    def _flatten_nested_dict(self, nested_dict: Dict, prefix: str = "") -> Dict:
        """Flatten nested dictionary structure from ManiSkill observations."""
        flattened = {}

        for key, value in nested_dict.items():
            new_key = f"{prefix}.{key}" if prefix else key

            if isinstance(value, dict):
                # Recursively flatten nested dictionaries
                flattened.update(self._flatten_nested_dict(value, new_key))
            else:
                flattened[new_key] = value

        return flattened

    def extract_observations_from_env_states(self, env_states: Dict, debug: bool, frame_indices: List[int]) -> Dict:
        """Extract observations from ManiSkill env_states when obs_mode='none'."""
        observations = {}

        if debug:
            print(f"Debug - env_states keys: {list(env_states.keys())}")

        # Flatten the env_states structure
        flat_states = self._flatten_nested_dict(env_states)

        if debug:
            print(f"Debug - Flattened env_states keys: {list(flat_states.keys())}")

        # Collect all state components and their names
        all_state_components = []
        all_state_names = []

        for state_key, state_values in flat_states.items():
            if state_values is None:
                continue

            # Convert to numpy array if it's not already
            if not isinstance(state_values, np.ndarray):
                state_values = np.array(state_values)

            # Skip empty arrays
            if state_values.size == 0:
                continue

            if debug:
                print(f"  Processing env_state {state_key}: shape {state_values.shape}, dtype {state_values.dtype}")

            # Adjust time dimension
            processed_values = self._adjust_time_dimension(state_values, frame_indices)

            # Parse and add components based on state type
            if "articulations" in state_key.lower() and "panda" in state_key.lower():
                # Parse robot articulation state
                components, names = self._parse_panda_articulation_state(processed_values, debug)
                all_state_components.extend(components)
                all_state_names.extend(names)

            elif any(keyword in state_key.lower() for keyword in ["actors", "objects"]):
                # Parse object states
                components, names = self._parse_object_state(processed_values, state_key, debug)
                all_state_components.extend(components)
                all_state_names.extend(names)
            else:
                # Generic state - add with descriptive names
                state_name = state_key.replace(".", "_").replace("-", "_")
                for i in range(processed_values.shape[1]):
                    all_state_components.append(processed_values[:, i : i + 1])
                    all_state_names.append(f"{state_name}_dim_{i}")

                if debug:
                    print(f"    Added generic state {state_name}: {processed_values.shape[1]} dimensions")

        # Concatenate all state components into single observation.state
        if all_state_components:
            full_state = np.concatenate(all_state_components, axis=1)
            observations["observation.state"] = full_state.tolist()

            # Store the names for later use in schema generation
            self._state_names = all_state_names

            if debug:
                print(f"  Created observation.state with shape {full_state.shape}")
                print(f"  State dimension names: {all_state_names}")

        return observations

    def _parse_panda_articulation_state(
        self, state_values: np.ndarray, debug: bool
    ) -> Tuple[List[np.ndarray], List[str]]:
        """Parse Panda robot articulation state into components with meaningful names.

        Based on the actual ManiSkill state structure:
        state[0:3]     = root position (x, y, z)
        state[3:7]     = root orientation quaternion (x, y, z, w)
        state[7:10]    = root linear velocity (vx, vy, vz)
        state[10:13]   = root angular velocity (wx, wy, wz)
        state[13:13+max_dof] = joint positions (qpos)
        state[13+max_dof:13+2*max_dof] = joint velocities (qvel)
        """
        components = []
        names = []

        total_dims = state_values.shape[1]

        if debug:
            print(f"    Parsing Panda articulation with {total_dims} dimensions")

        # Root position (dimensions 0-2)
        if total_dims >= 3:
            root_pos = state_values[:, 0:3]
            for i, pos_name in enumerate(["root_pos_x", "root_pos_y", "root_pos_z"]):
                components.append(root_pos[:, i : i + 1])
                names.append(f"robot_{pos_name}")

            if debug:
                print("      -> Root position: 3 dims")

        # Root orientation quaternion (dimensions 3-6)
        if total_dims >= 7:
            root_quat = state_values[:, 3:7]
            for i, quat_name in enumerate(["root_quat_x", "root_quat_y", "root_quat_z", "root_quat_w"]):
                components.append(root_quat[:, i : i + 1])
                names.append(f"robot_{quat_name}")

            if debug:
                print("      -> Root orientation: 4 dims")

        # Root linear velocity (dimensions 7-9)
        if total_dims >= 10:
            root_lin_vel = state_values[:, 7:10]
            for i, vel_name in enumerate(["root_vel_x", "root_vel_y", "root_vel_z"]):
                components.append(root_lin_vel[:, i : i + 1])
                names.append(f"robot_{vel_name}")

            if debug:
                print("      -> Root linear velocity: 3 dims")

        # Root angular velocity (dimensions 10-12)
        if total_dims >= 13:
            root_ang_vel = state_values[:, 10:13]
            for i, avel_name in enumerate(["root_ang_vel_x", "root_ang_vel_y", "root_ang_vel_z"]):
                components.append(root_ang_vel[:, i : i + 1])
                names.append(f"robot_{avel_name}")

            if debug:
                print("      -> Root angular velocity: 3 dims")

        # Calculate max_dof from remaining dimensions
        # state[13:13+max_dof] = qpos, state[13+max_dof:13+2*max_dof] = qvel
        remaining_dims = total_dims - 13
        if remaining_dims > 0:
            max_dof = remaining_dims // 2  # Since we have qpos + qvel

            if debug:
                print(f"      -> Calculated max_dof: {max_dof} (from {remaining_dims} remaining dims)")

            # Joint positions (qpos) - dimensions 13 to 13+max_dof
            if total_dims >= 13 + max_dof:
                joint_positions = state_values[:, 13 : 13 + max_dof]

                # For Panda: typically 7 arm joints + 2 gripper fingers = 9 DOF
                joint_names = []
                if max_dof >= 7:
                    # Arm joints
                    joint_names.extend(
                        [
                            "panda_joint1_pos",
                            "panda_joint2_pos",
                            "panda_joint3_pos",
                            "panda_joint4_pos",
                            "panda_joint5_pos",
                            "panda_joint6_pos",
                            "panda_joint7_pos",
                        ]
                    )
                    # Gripper joints
                    for i in range(7, max_dof):
                        joint_names.append(f"gripper_finger_{i - 6}_pos")
                else:
                    # Generic joint names if less than 7 DOF
                    joint_names = [f"joint_{i}_pos" for i in range(max_dof)]

                for i, joint_name in enumerate(joint_names):
                    components.append(joint_positions[:, i : i + 1])
                    names.append(f"robot_{joint_name}")

                if debug:
                    print(f"      -> Joint positions (qpos): {max_dof} dims")

            # Joint velocities (qvel) - dimensions 13+max_dof to 13+2*max_dof
            if total_dims >= 13 + 2 * max_dof:
                joint_velocities = state_values[:, 13 + max_dof : 13 + 2 * max_dof]

                # Corresponding velocity names
                joint_vel_names = []
                if max_dof >= 7:
                    # Arm joint velocities
                    joint_vel_names.extend(
                        [
                            "panda_joint1_vel",
                            "panda_joint2_vel",
                            "panda_joint3_vel",
                            "panda_joint4_vel",
                            "panda_joint5_vel",
                            "panda_joint6_vel",
                            "panda_joint7_vel",
                        ]
                    )
                    # Gripper velocities
                    for i in range(7, max_dof):
                        joint_vel_names.append(f"gripper_finger_{i - 6}_vel")
                else:
                    # Generic velocity names
                    joint_vel_names = [f"joint_{i}_vel" for i in range(max_dof)]

                for i, joint_vel_name in enumerate(joint_vel_names):
                    components.append(joint_velocities[:, i : i + 1])
                    names.append(f"robot_{joint_vel_name}")

                if debug:
                    print(f"      -> Joint velocities (qvel): {max_dof} dims")

        # Handle any remaining dimensions (shouldn't happen with correct parsing)
        expected_total = 13 + 2 * max_dof if "max_dof" in locals() else 13
        if total_dims > expected_total:
            remaining_state = state_values[:, expected_total:]
            for i in range(remaining_state.shape[1]):
                components.append(remaining_state[:, i : i + 1])
                names.append(f"robot_unknown_state_{i}")

            if debug:
                print(f"      -> Unknown additional state: {remaining_state.shape[1]} dims")

        return components, names

    def _parse_object_state(
        self, state_values: np.ndarray, state_key: str, debug: bool
    ) -> Tuple[List[np.ndarray], List[str]]:
        """Parse object state into components with meaningful names."""
        components = []
        names = []

        # Extract object name from key
        object_name = state_key.split(".")[-1].replace("-", "_")

        # Typical object state: [pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w, vel_x, vel_y, vel_z, ang_vel_x, ang_vel_y, ang_vel_z]
        total_dims = state_values.shape[1]

        if total_dims >= 3:
            # Position (first 3 dimensions)
            position = state_values[:, :3]
            for i, pos_name in enumerate(["pos_x", "pos_y", "pos_z"]):
                components.append(position[:, i : i + 1])
                names.append(f"obj_{object_name}_{pos_name}")

        if total_dims >= 7:
            # Quaternion (dimensions 3-6)
            quaternion = state_values[:, 3:7]
            for i, quat_name in enumerate(["quat_x", "quat_y", "quat_z", "quat_w"]):
                components.append(quaternion[:, i : i + 1])
                names.append(f"obj_{object_name}_{quat_name}")

        if total_dims >= 10:
            # Linear velocity (dimensions 7-9)
            lin_vel = state_values[:, 7:10]
            for i, vel_name in enumerate(["vel_x", "vel_y", "vel_z"]):
                components.append(lin_vel[:, i : i + 1])
                names.append(f"obj_{object_name}_{vel_name}")

        if total_dims >= 13:
            # Angular velocity (dimensions 10-12)
            ang_vel = state_values[:, 10:13]
            for i, avel_name in enumerate(["ang_vel_x", "ang_vel_y", "ang_vel_z"]):
                components.append(ang_vel[:, i : i + 1])
                names.append(f"obj_{object_name}_{avel_name}")

        # Any remaining dimensions
        if total_dims > 13:
            remaining = state_values[:, 13:]
            for i in range(remaining.shape[1]):
                components.append(remaining[:, i : i + 1])
                names.append(f"obj_{object_name}_extra_{i}")

        if debug:
            print(f"    Added object {object_name}: {total_dims} dims -> {len(components)} components")

        return components, names

    def _adjust_time_dimension(self, state_values: np.ndarray, frame_indices: List[int]) -> np.ndarray:
        """Adjust state values to match the trajectory length."""
        if state_values.ndim == 1:
            # Single timestep data - expand to match trajectory length
            state_values = np.tile(state_values.reshape(1, -1), (len(frame_indices), 1))
        elif state_values.ndim == 2 and state_values.shape[0] != len(frame_indices):
            # Adjust length to match trajectory
            target_length = len(frame_indices)
            if state_values.shape[0] > target_length:
                state_values = state_values[:target_length]
            elif state_values.shape[0] < target_length:
                # Pad by repeating the last observation
                last_obs = state_values[-1:] if state_values.shape[0] > 0 else np.zeros((1, state_values.shape[1]))
                padding_needed = target_length - state_values.shape[0]
                padding = np.tile(last_obs, (padding_needed, 1))
                state_values = np.vstack([state_values, padding])

        return state_values

    def replay_trajectory(  # noqa: C901
        self, trajectory: Dict, debug: bool, frame_indices: List[int], episode_idx
    ) -> Tuple[Dict, Optional[np.ndarray]]:
        """Replay trajectory in ManiSkill environment to generate visual observations and convert actions."""

        try:
            import gymnasium as gym
            import mani_skill  # noqa: F401,F403
            import mani_skill.trajectory.utils as trajectory_utils
            import torch
            from mani_skill.utils import common
            from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper

            if debug:
                print("    Setting up ManiSkill environment for replay...")
                if self.target_control_mode:
                    print(f"    Using target control_mode: '{self.target_control_mode}'")

            # Get episode info from trajectory
            episode_info = trajectory["episode_info"]

            # Create environment with visual observations and optionally different control mode
            env_kwargs = episode_info.get("env_kwargs", {}).copy()
            ori_env_kwargs = env_kwargs.copy()

            # Use target control mode if specified, otherwise keep original
            ori_control_mode = env_kwargs.get("control_mode", "pd_joint_pos")
            if self.target_control_mode:
                env_kwargs["control_mode"] = self.target_control_mode

            env = gym.make(
                self.env_id,
                obs_mode=self.obs_mode,
                sensor_configs={"base_camera": {"width": 640, "height": 480}},
                # sensor_configs={"base_camera": {"width": 640, "height": 480}, "head_camera": {"width": 640, "height": 480}},
                # sensor_configs={"base_camera": {"width": 640, "height": 480}}, "hand_camera": {"fov": 2.3707963267948966, "pose": Pose.create_from_pq(p=[0., -0.01, 0.], q=[0.9848, 0., -0.1736, 0.]), "width": 640, "height": 480}},
                render_mode="rgb_array",
                **env_kwargs,
            )

            # Handle dict action spaces
            if isinstance(env.action_space, gym.spaces.Dict):
                env = FlattenActionSpaceWrapper(env)

            # Create original environment for action conversion if needed
            ori_env = None
            if self.target_control_mode and self.target_control_mode != ori_control_mode:
                ori_env = gym.make(self.env_id, **ori_env_kwargs)
                if isinstance(ori_env.action_space, gym.spaces.Dict):
                    ori_env = FlattenActionSpaceWrapper(ori_env)

            # Reset environment with specific parameters
            reset_kwargs = trajectory["episode_info"].get("reset_kwargs", {})
            if "episode_seed" in trajectory["episode_info"]:
                reset_kwargs["seed"] = trajectory["episode_info"]["episode_seed"]
            obs, _ = env.reset(**reset_kwargs)
            if ori_env:
                ori_env.reset(**reset_kwargs)

            # Get env_states and convert to list of dicts
            env_states = trajectory["env_states"]
            env_states_list = trajectory_utils.dict_to_list_of_dicts(env_states)

            if debug:
                print(f"    Environment control_mode: {env_kwargs.get('control_mode', ori_control_mode)}")
                print(f"    Action space: {env.action_space}")
                print(f"    Observation space: {env.observation_space}")
                print(f"    Action space shape: {env.action_space.shape}")

            # Collect visual observations and converted actions
            collected_images = {}
            collected_state_observations = []
            converted_actions = []

            # Get original actions
            ori_actions = trajectory["actions"]

            # Action conversion and replay logic
            if self.target_control_mode is None or ori_control_mode == self.target_control_mode:
                # No conversion needed
                converted_actions = ori_actions.tolist()
                if debug:
                    print("    No action conversion needed, using original actions")

                # Standard replay for visual observation collection
                for i, frame_idx in enumerate(frame_indices):
                    if i < len(env_states_list):
                        # Set environment state
                        env_state = env_states_list[i]

                        # Fix actor names by removing _0 suffix if present
                        for k, v in {k: v for k, v in env_state["actors"].items()}.items():
                            if "_0" in k:
                                del env_state["actors"][k]
                                env_state["actors"][k.replace("_0", "")] = v

                        env.unwrapped.set_state_dict(env_state)

                        # Get current observation
                        current_obs = env.unwrapped.get_obs()

                        # Extract images from observation
                        if isinstance(current_obs, dict):

                            state_obs = {}
                            if "state" in current_obs:
                                state_obs["state"] = current_obs["state"][0].numpy().tolist()
                            collected_state_observations.append(state_obs)

                            if debug and i == 0:
                                print(f"    Structured observation keys: {list(state_obs.keys())}")

                            for obs_key, obs_value in current_obs.get("sensor_data", {}).items():
                                if (
                                    "image" in obs_key.lower()
                                    or "rgb" in obs_key.lower()
                                    or "camera" in obs_key.lower()
                                ):
                                    if isinstance(obs_value, dict) and "rgb" in obs_value:
                                        obs_value = obs_value["rgb"].cpu().numpy()
                                        if isinstance(obs_value, np.ndarray) and obs_value.ndim >= 2:
                                            if obs_key not in collected_images:
                                                collected_images[obs_key] = []
                                            collected_images[obs_key].append(obs_value)

                                            if debug and i == 0:
                                                print(
                                                    f"    Found image observation: {obs_key} with shape {obs_value.shape}"
                                                )

            else:
                # Manual action conversion step-by-step to collect converted actions
                if debug:
                    print(f"    Converting actions from {ori_control_mode} to {self.target_control_mode}")

                try:
                    # Import the specific conversion functions we need
                    from mani_skill.trajectory.utils.actions.conversion import (
                        qpos_to_pd_joint_delta_pos,
                        qpos_to_pd_joint_target_delta_pos,
                        qpos_to_pd_joint_vel,
                    )

                    ori_controller = ori_env.agent.controller
                    controller = env.agent.controller

                    converted_actions = []
                    conversion_success = True

                    for t in range(len(ori_actions)):
                        ori_action = ori_actions[t]
                        ori_action_dict = ori_controller.to_action_dict(ori_action)
                        output_action_dict = ori_action_dict.copy()

                        # Step original environment
                        ori_env.step(ori_action)

                        # Convert arm action based on target control mode
                        try:
                            if self.target_control_mode == "pd_joint_delta_pos":
                                arm_action = qpos_to_pd_joint_delta_pos(
                                    controller.controllers["arm"], ori_action_dict["arm"]
                                )
                            elif self.target_control_mode == "pd_joint_target_delta_pos":
                                arm_action = qpos_to_pd_joint_target_delta_pos(
                                    controller.controllers["arm"], ori_action_dict["arm"]
                                )
                            elif self.target_control_mode == "pd_joint_vel":
                                arm_action = qpos_to_pd_joint_vel(controller.controllers["arm"], ori_action_dict["arm"])
                            else:
                                if "ee" in self.target_control_mode:
                                    # For end-effector control modes, this is more complex
                                    # We would need to implement the IK conversion here
                                    raise NotImplementedError(
                                        f"End-effector control mode conversion not implemented in this method. "
                                        f"Use ManiSkill's official replay_trajectory.py for {self.target_control_mode}"
                                    )
                                raise NotImplementedError(
                                    f"Does not support converting {ori_control_mode} to {self.target_control_mode}"
                                )

                            # Clip action to valid range
                            if np.max(np.abs(arm_action)) > 1 + 1e-3:
                                if debug:  # Only warn for first few actions
                                    print(f"    Warning: Arm action clipped at step {t}: {arm_action}")
                                conversion_success = False
                            arm_action = np.clip(arm_action, -1, 1)
                            output_action_dict["arm"] = arm_action

                            # Convert back to flat action
                            output_action = controller.from_action_dict(
                                common.to_tensor(output_action_dict, device=env.device)
                            )

                            # Convert to numpy and store
                            if isinstance(output_action, torch.Tensor):
                                output_action = output_action.cpu().numpy()
                            converted_actions.append(output_action)

                            # Step target environment and collect observations
                            obs, _, _, _, info = env.step(output_action)

                            # Extract images from observation
                            if isinstance(obs, dict):
                                for obs_key, obs_value in obs.get("sensor_data", obs).items():
                                    if (
                                        "image" in obs_key.lower()
                                        or "rgb" in obs_key.lower()
                                        or "camera" in obs_key.lower()
                                    ):
                                        if isinstance(obs_value, dict) and "rgb" in obs_value:
                                            obs_value = obs_value["rgb"].cpu().numpy()
                                            if isinstance(obs_value, np.ndarray) and obs_value.ndim >= 2:
                                                if obs_key not in collected_images:
                                                    collected_images[obs_key] = []
                                                collected_images[obs_key].append(obs_value)

                        except Exception as e:
                            if debug:
                                print(f"    Error converting action at step {t}: {e}")
                            # Fallback to original action for this step
                            converted_actions.append(ori_action)
                            conversion_success = False

                    # Convert to numpy array
                    converted_actions = np.array(converted_actions)

                    if debug:
                        if conversion_success:
                            print("    ✅ Action conversion successful")
                        else:
                            print("    ⚠️ Action conversion completed with some warnings/clipping")
                        print(f"    Converted actions shape: {converted_actions.shape}")

                except Exception as e:
                    print(f"❌ ERROR: Action conversion failed for episode {episode_idx}")
                    print(f"Target control mode: {self.target_control_mode}")
                    print(f"Original control mode: {ori_control_mode}")
                    print(f"Error details: {e}")
                    if debug:
                        import traceback

                        traceback.print_exc()

                    # Fallback to original actions
                    converted_actions = ori_actions
                    print("    Using original actions as fallback")

            collected_obs = {}
            if collected_state_observations:
                # Convert list of dicts to dict of arrays
                for key in collected_state_observations[0].keys():
                    values = [obs[key] for obs in collected_state_observations]
                    collected_obs[f"observation.{key}"] = np.array(values).tolist()

            # Convert collected images to videos using your existing methods
            for camera_key, image_list in collected_images.items():
                if len(image_list) == len(frame_indices):
                    # Convert to numpy array
                    image_array = np.array(image_list)

                    # Create video key
                    if len(collected_images) == 1:
                        video_key = "observation.image"  # Single camera case
                    else:
                        # Multiple cameras - use observation.images.{camera_name} format
                        clean_camera_name = camera_key.replace(".", "_").replace("-", "_")
                        video_key = f"observation.images.{clean_camera_name}"

                    # Create video file using your existing method
                    success = self._create_video_file(image_array[:, 0], episode_idx, video_key)

                    if success:
                        # Track video keys that were actually created
                        self._video_keys.add(video_key)
                        if debug:
                            print(f"    ✅ Created video for {camera_key}: {video_key} with shape {image_array.shape}")
                    elif debug:
                        print(f"    ❌ Failed to create video for {camera_key}: {video_key}")
                elif debug:
                    print(f"    Warning: {camera_key} has {len(image_list)} images but expected {len(frame_indices)}")

            env.close()
            if ori_env:
                ori_env.close()

            if debug:
                if not collected_images:
                    print("    Warning: No image observations found in environment")
                if converted_actions is not None:
                    print(f"    Final converted actions shape: {np.array(converted_actions).shape}")

            # Return converted actions, removing batch dimension if present
            if isinstance(converted_actions, np.ndarray) and converted_actions.ndim > 2:
                converted_actions = converted_actions[:, 0]  # Remove batch dimension

            return (
                collected_obs,
                collected_images,
                np.array(converted_actions) if converted_actions is not None else None,
            )

        except ImportError:
            if debug:
                print("    Warning: ManiSkill not installed, cannot generate visual observations")
                print("    Install with: pip install mani-skill")
        except Exception as e:
            if debug:
                print(f"    Warning: Could not replay trajectory for visual observations: {e}")
                import traceback

                traceback.print_exc()

        return {}, None, None

    def _create_video_file_with_check(self, images: np.ndarray, episode_idx: int, video_key: str) -> bool:
        """Create MP4 video file with success checking."""
        # Create video directory for this camera
        camera_dir = self.video_dir / "chunk-000" / video_key
        camera_dir.mkdir(parents=True, exist_ok=True)

        # Video file path
        video_path = camera_dir / f"episode_{episode_idx:06d}.mp4"

        # Write video file
        success = self._write_video_file_with_check(images, video_path)

        if success and episode_idx == 0:
            print(f"    Created video file: {video_path}")
            print("    Video will be loaded dynamically by LeRobot, not stored in Parquet")

        return success

    def convert_observations(self, obs_data: Dict, frame_indices: List[int], episode_idx: int) -> Dict:
        """Convert ManiSkill observations to LeRobot format.

        CRITICAL: This method should NEVER return image/video data for Parquet files.
        Image/video data should only exist as MP4 files in the videos directory.
        """
        converted_obs = {}

        # Flatten nested observation structure
        flat_obs = self._flatten_nested_dict(obs_data)

        for obs_key, obs_values in flat_obs.items():
            if obs_values is None:
                continue

            # Convert to numpy array if it's not already
            if not isinstance(obs_values, np.ndarray):
                obs_values = np.array(obs_values)

            # Skip empty arrays
            if obs_values.size == 0:
                continue

            if "image" in obs_key.lower() or "rgb" in obs_key.lower() or "camera" in obs_key.lower():
                # Handle image observations - create video files but DON'T add to Parquet
                # Ensure we have the right shape for images (T, H, W, C) or (T, H, W)
                if obs_values.ndim >= 3:
                    # Create video key - FIXED: Use proper LeRobot format
                    clean_obs_key = obs_key.replace(".", "_").replace("-", "_")

                    # Check if this is the only image observation
                    image_obs_count = sum(
                        1
                        for k in flat_obs.keys()
                        if "image" in k.lower() or "rgb" in k.lower() or "camera" in k.lower()
                    )

                    if image_obs_count == 1:
                        video_key = "observation.image"  # Single camera case like pusht
                    else:
                        video_key = f"observation.images.{clean_obs_key}"  # Multiple cameras

                    # Create video file but DON'T add to converted_obs
                    self._create_video_file(obs_values, episode_idx, video_key)

                    # CRITICAL: Track video keys that were actually created
                    self._video_keys.add(video_key)
            else:
                # Handle non-image observations (states, etc.) - these go in Parquet
                if obs_values.ndim == 1:
                    # Single timestep data - expand to match trajectory length
                    obs_values = np.tile(obs_values.reshape(1, -1), (len(frame_indices), 1))
                elif obs_values.ndim == 2 and obs_values.shape[0] != len(frame_indices):
                    # If the number of observations doesn't match trajectory length, handle appropriately
                    if obs_values.shape[0] == 1:
                        # Single observation, repeat for all frames
                        obs_values = np.tile(obs_values, (len(frame_indices), 1))
                    else:
                        # Take first N observations to match trajectory length or pad if needed
                        target_length = len(frame_indices)
                        if obs_values.shape[0] > target_length:
                            obs_values = obs_values[:target_length]
                        elif obs_values.shape[0] < target_length:
                            # Pad by repeating the last observation
                            last_obs = (
                                obs_values[-1:] if obs_values.shape[0] > 0 else np.zeros((1, obs_values.shape[1]))
                            )
                            padding_needed = target_length - obs_values.shape[0]
                            padding = np.tile(last_obs, (padding_needed, 1))
                            obs_values = np.vstack([obs_values, padding])

                obs_key_formatted = f"observation.{obs_key.replace('.', '_')}"
                converted_obs[obs_key_formatted] = obs_values.tolist()

        return converted_obs

    def _create_video_file(self, images: np.ndarray, episode_idx: int, video_key: str) -> None:
        """Create MP4 video file. Video observations are NOT stored in Parquet - LeRobot loads them separately."""
        success = self._create_video_file_with_check(images, episode_idx, video_key)
        return success

    def _write_video_file_with_check(self, images: np.ndarray, video_path: Path) -> bool:
        """Write images as MP4 video file with success checking."""
        if len(images) == 0:
            print(f"Warning: No images to write for {video_path}")
            return False

        print(f"Writing video with {len(images)} frames to {video_path}")
        print(f"Image shape: {images.shape}, dtype: {images.dtype}")

        # Ensure images are in correct format
        if images.dtype != np.uint8:
            # Normalize to 0-255 range
            if images.max() <= 1.0:
                images = (images * 255).astype(np.uint8)
            else:
                images = np.clip(images, 0, 255).astype(np.uint8)

        # Handle different image shapes
        if images.ndim == 3:
            # Single channel or time-first format: (T, H, W) -> add channel dimension
            if images.shape[2] < 10:  # Likely (T, H, W)
                images = np.expand_dims(images, axis=-1)
                images = np.repeat(images, 3, axis=-1)  # Convert to RGB
        elif images.ndim == 4:
            # Standard format (T, H, W, C)
            if images.shape[-1] == 1:
                # Grayscale -> RGB
                images = np.repeat(images, 3, axis=-1)
            elif images.shape[-1] == 4:
                # RGBA -> RGB
                images = images[:, :, :, :3]

        # Resize images if needed
        target_height, target_width = self.image_size
        if images.shape[1:3] != (target_height, target_width):
            resized_images = []
            for img in images:
                resized = cv2.resize(img, (target_width, target_height))
                if len(resized.shape) == 2:
                    resized = np.expand_dims(resized, axis=-1)
                    resized = np.repeat(resized, 3, axis=-1)
                resized_images.append(resized)
            images = np.array(resized_images)

        # Ensure we have the right format: (T, H, W, 3)
        if images.shape[-1] != 3:
            print(f"Warning: Unexpected image format {images.shape}, attempting to convert")
            if images.shape[-1] == 1:
                images = np.repeat(images, 3, axis=-1)
            else:
                images = images[:, :, :, :3]

        # Try direct ffmpeg approach first
        if self._write_video_with_ffmpeg(images, video_path):
            return True

        # Fallback to OpenCV approach
        if self._write_video_with_opencv(images, video_path):
            return True

        # Final fallback to image sequence
        print(f"      All video writing methods failed for {video_path}")
        self._create_image_sequence_fallback(images, video_path)
        return False  # Still return False since we couldn't create a proper video

    def _write_video_with_ffmpeg(self, images: np.ndarray, video_path: Path) -> bool:
        """Write video using ffmpeg directly via subprocess."""
        try:
            import subprocess

            height, width = images.shape[1:3]

            # Prepare ffmpeg command
            cmd = [
                "ffmpeg",
                "-y",  # overwrite output
                "-f",
                "rawvideo",  # input format
                "-vcodec",
                "rawvideo",
                "-s",
                f"{width}x{height}",  # size
                "-pix_fmt",
                "rgb24",  # pixel format
                "-r",
                str(self.fps),  # frame rate
                "-i",
                "-",  # read from stdin
                "-an",  # no audio
                "-vcodec",
                "libx264",  # output codec
                "-preset",
                "medium",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                str(video_path),
            ]

            print("      Trying direct ffmpeg approach...")

            # Start ffmpeg process
            process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            # Write frames to ffmpeg
            for i, frame in enumerate(images):
                # Ensure RGB format for ffmpeg
                if frame.shape[2] == 3:
                    frame_bytes = frame.tobytes()
                    process.stdin.write(frame_bytes)
                else:
                    print(f"      Warning: Frame {i} has unexpected shape {frame.shape}")
                    break

            # Close stdin and wait for process to complete
            process.stdin.flush()
            process.stdin.close()
            stdout, stderr = process.communicate(timeout=60)

            if process.returncode == 0 and video_path.exists():
                print(f"      Successfully wrote video with ffmpeg: {video_path}")
                return True
            else:
                print(f"      ffmpeg failed with return code {process.returncode}")
                if stderr:
                    print(f"      ffmpeg stderr: {stderr.decode()}")
                return False

        except Exception as e:
            if str(e) == "flush of closed file":
                return True
            print(f"      ffmpeg direct approach failed: {e}")
            return False

    def _write_video_with_opencv(self, images: np.ndarray, video_path: Path) -> bool:
        """Write video using OpenCV with multiple fallbacks."""
        try:
            height, width = images.shape[1:3]

            # Try different formats and codecs
            format_codec_combinations = [
                (".avi", "MJPG"),
                (".avi", "XVID"),
                (".avi", "mp4v"),
                (".mov", "mp4v"),
                (".mkv", "XVID"),
            ]

            for ext, codec in format_codec_combinations:
                try:
                    temp_path = video_path.with_suffix(ext)
                    fourcc = cv2.VideoWriter_fourcc(*codec)
                    out = cv2.VideoWriter(str(temp_path), fourcc, self.fps, (width, height))

                    if not out.isOpened():
                        print(f"      Could not open writer for {ext} with {codec}")
                        continue

                    # Try to write all frames
                    frames_written = 0
                    for img in images:
                        if len(img.shape) == 3 and img.shape[2] == 3:
                            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        else:
                            img_bgr = img

                        success = out.write(img_bgr)
                        if success:
                            frames_written += 1
                        else:
                            break

                    out.release()

                    if frames_written == len(images):
                        print(f"      Successfully wrote {ext} with {codec}: {temp_path}")

                        # Try to convert to MP4 if needed
                        if ext != ".mp4":
                            if self._convert_avi_to_mp4(temp_path, video_path):
                                temp_path.unlink()  # Remove temp file
                                return True
                            else:
                                # Keep the working format
                                final_path = video_path.with_suffix(ext)
                                if final_path != temp_path:
                                    temp_path.rename(final_path)
                                return True
                        else:
                            return True
                    else:
                        print(f"      Only wrote {frames_written}/{len(images)} frames with {codec}")
                        if temp_path.exists():
                            temp_path.unlink()

                except Exception as e:
                    print(f"      Error with {ext}/{codec}: {e}")
                    continue

            return False

        except Exception as e:
            print(f"      OpenCV video writing failed: {e}")
            return False

    def _convert_avi_to_mp4(self, avi_path: Path, mp4_path: Path) -> bool:
        """Convert AVI to MP4 using ffmpeg if available."""
        try:
            import subprocess

            # Try to convert using ffmpeg
            cmd = [
                "ffmpeg",
                "-y",  # -y to overwrite output file
                "-i",
                str(avi_path),  # input file
                "-c:v",
                "libx264",  # video codec
                "-preset",
                "medium",  # encoding preset
                "-crf",
                "23",  # quality (lower = better)
                "-pix_fmt",
                "yuv420p",  # pixel format for compatibility
                str(mp4_path),  # output file
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

            if result.returncode == 0 and mp4_path.exists():
                print(f"      Successfully converted to MP4: {mp4_path}")
                return True
            else:
                print(f"      ffmpeg conversion failed: {result.stderr}")
                return False

        except (subprocess.TimeoutExpired, FileNotFoundError, Exception) as e:
            print(f"      ffmpeg not available or failed: {e}")
            return False

    def _create_image_sequence_fallback(self, images: np.ndarray, video_path: Path):
        """Create individual image files as fallback when video writing fails."""
        try:
            # Create directory for image sequence
            image_dir = video_path.parent / f"{video_path.stem}_frames"
            image_dir.mkdir(exist_ok=True)

            for i, img in enumerate(images):
                if len(img.shape) == 3 and img.shape[2] == 3:
                    # Convert RGB to BGR for OpenCV
                    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                else:
                    img_bgr = img

                frame_path = image_dir / f"frame_{i:06d}.png"
                success = cv2.imwrite(str(frame_path), img_bgr)
                if not success:
                    print(f"        Failed to write frame {i} as PNG")

            print(f"      Created image sequence fallback in {image_dir}")

        except Exception as e:
            print(f"      Error creating image sequence fallback: {e}")

    def filter_static_steps(self, trajectory: Dict, debug: bool, mse_threshold: float) -> Tuple[Dict, List[int]]:
        """
        Filter out static steps where qpos is very similar to action (excluding gripper).

        Args:
            trajectory: The trajectory data
            debug: Debugging flag
            mse_threshold: MSE threshold for considering a step as static (default: 1e-3)

        Returns:
            Filtered trajectory and list of kept frame indices
        """
        actions = trajectory["actions"]
        env_states = trajectory["env_states"]

        # Extract qpos from env_states (excluding gripper: :-2)
        if "articulations" in env_states and "panda_wristcam" in env_states["articulations"]:
            # Use the format you specified: trajectory["env_states"]["articulations"]["panda_wristcam"][step,-18:-11]
            panda_states = env_states["articulations"]["panda_wristcam"]

            if panda_states.ndim == 1:
                # Single timestep, expand
                panda_states = panda_states.reshape(1, -1)

            # Extract qpos (last 18 dimensions, but exclude last 2 for gripper)
            qpos_sequence = panda_states[:, -18:-11]  # This should give us joint positions without gripper

            if debug:
                print(f"    Extracted qpos shape: {qpos_sequence.shape}")
                print(f"    Actions shape: {actions.shape}")
        else:
            if debug:
                print("    Warning: Could not find panda_wristcam in articulations, skipping filtering")
            return trajectory, list(range(len(actions)))

        # Extract actions excluding gripper (:-1)
        actions_no_gripper = qpos_sequence[:-1] + actions[:, :-1]

        if debug:
            print(f"    Actions without gripper shape: {actions_no_gripper.shape}")
            print(f"    qpos shape: {qpos_sequence.shape}")

        # Ensure we have matching dimensions
        min_length = min(len(qpos_sequence), len(actions_no_gripper))
        qpos_sequence = qpos_sequence[:min_length]
        actions_no_gripper = actions_no_gripper[:min_length]

        # Compute MSE for each step
        mse_per_step = np.mean((qpos_sequence - actions_no_gripper) ** 2, axis=1)

        # Filter steps where MSE is above threshold (keep dynamic steps)
        dynamic_mask = mse_per_step > mse_threshold
        kept_indices = np.where(dynamic_mask)[0].tolist()

        if debug:
            print(f"    MSE range: {mse_per_step.min():.6f} - {mse_per_step.max():.6f}")
            print(f"    Filtering steps with MSE > {mse_threshold}: {np.sum(dynamic_mask)}/{len(mse_per_step)}")

        # If we're filtering out too many steps, warn and keep at least some
        if len(kept_indices) < max(10, len(actions) * 0.1):  # Keep at least 10 steps or 10% of trajectory
            print(f"    Warning: Too many steps filtered out ({len(kept_indices)}/{len(actions)})")

        if not kept_indices:
            print("    Warning: No dynamic steps found")

        # Filter trajectory data
        filtered_trajectory = {}
        for key, value in trajectory.items():
            if key == "actions":
                filtered_trajectory[key] = value[kept_indices]
            elif key == "env_states":
                # Filter env_states recursively
                filtered_trajectory[key] = self._filter_env_states(value, kept_indices)
            elif key in ["obs", "rewards", "terminated", "truncated", "success"]:
                if value is not None and hasattr(value, "__len__") and len(value) == len(actions):
                    if isinstance(value, np.ndarray):
                        filtered_trajectory[key] = value[kept_indices]
                    elif isinstance(value, dict):
                        filtered_trajectory[key] = self._filter_obs_dict(value, kept_indices)
                    else:
                        filtered_trajectory[key] = value
                else:
                    filtered_trajectory[key] = value
            else:
                # Keep episode_info and other metadata as-is
                filtered_trajectory[key] = value

        return filtered_trajectory, kept_indices

    def _filter_env_states(self, env_states: Dict, kept_indices: List[int]) -> Dict:
        """Recursively filter env_states dictionary."""
        filtered_states = {}

        for key, value in env_states.items():
            if isinstance(value, dict):
                filtered_states[key] = self._filter_env_states(value, kept_indices)
            elif isinstance(value, np.ndarray):
                filtered_states[key] = value[kept_indices]
            else:
                raise Exception("Not handled case.")
                filtered_states[key] = value

        return filtered_states

    def _filter_obs_dict(self, obs_dict: Dict, kept_indices: List[int]) -> Dict:
        """Filter observation dictionary."""
        filtered_obs = {}

        for key, value in obs_dict.items():
            if isinstance(value, np.ndarray) and value.ndim >= 1:
                try:
                    if len(value) == len(kept_indices) + len(
                        [i for i in range(max(kept_indices) + 1) if i not in kept_indices]
                    ):
                        filtered_obs[key] = value[kept_indices]
                    else:
                        filtered_obs[key] = value
                except IndexError:
                    filtered_obs[key] = value
            else:
                filtered_obs[key] = value

        return filtered_obs

    def convert_episode_to_lerobot(self, trajectory: Dict, episode_idx: int) -> pd.DataFrame:
        """Convert a single ManiSkill episode to LeRobot format."""
        debug = episode_idx == 0
        # FILTER STATIC STEPS FIRST
        if self.filter_static_steps_flag:
            filtered_trajectory, kept_frame_indices = self.filter_static_steps(trajectory, debug, self.static_threshold)
        else:
            filtered_trajectory = trajectory
            # kept_frame_indices = list(range(len(filtered_trajectory["actions"])))

        # episode_info = filtered_trajectory["episode_info"]
        actions = filtered_trajectory["actions"]
        episode_length = len(actions)
        frame_indices = list(range(episode_length))

        # Debug information
        if debug:  # Print debug info for first episode
            print(f"Debug - Episode {episode_idx} structure (after filtering):")
            print(f"  Original length: {len(trajectory['actions'])}")
            print(f"  Filtered length: {len(actions)}")
            print(f"  Keys in trajectory: {list(filtered_trajectory.keys())}")
            print(f"  Actions shape: {actions.shape}")
            # ... rest of debug info remains the same

        # Convert observations
        observations = {}
        if "obs" in filtered_trajectory and filtered_trajectory["obs"] is not None:
            if isinstance(filtered_trajectory["obs"], dict) and len(filtered_trajectory["obs"]) > 0:
                observations = self.convert_observations(filtered_trajectory["obs"], frame_indices, episode_idx)
            elif isinstance(filtered_trajectory["obs"], np.ndarray) and filtered_trajectory["obs"].size > 0:
                observations = self.convert_observations(
                    {"state": filtered_trajectory["obs"]}, frame_indices, episode_idx
                )

        # Optionally generate visual observations by replaying the environment
        converted_actions = None
        if self.replay_with_obs or self.target_control_mode:
            if "env_states" in filtered_trajectory:
                if debug:
                    print(f"  Replaying environment to generate visual observations with obs_mode='{self.obs_mode}'...")
                    if self.target_control_mode:
                        print(f"  Converting actions to control_mode='{self.target_control_mode}'...")
                # Create videos and optionally get converted actions - USE ORIGINAL TRAJECTORY for replay
                observations, _, converted_actions = self.replay_trajectory(
                    filtered_trajectory, debug, frame_indices, episode_idx
                )
            else:
                raise Exception("No env state available to execute obs replay.")

        # If no observations, try to extract from filtered env_states
        if not observations and "env_states" in filtered_trajectory:
            observations = self.extract_observations_from_env_states(
                filtered_trajectory["env_states"], debug, frame_indices
            )

        # Use converted actions if available, otherwise use filtered actions
        if converted_actions is not None:
            actions = converted_actions
            if debug:
                print(f"  Using converted actions with shape: {actions.shape}")
                print(f"  Action sample: {actions[0] if len(actions) > 0 else 'None'}")
        else:
            if self.target_control_mode:
                print(f"❌ ERROR: No converted actions available for target control mode '{self.target_control_mode}'")
            actions = filtered_trajectory["actions"]

        # Create timestamps
        timestamps = [i / self.fps for i in range(episode_length)]

        if self.clip_actions:
            actions = np.clip(actions, a_min=-1, a_max=1)
        # Build episode data - CRITICAL: Only non-video data goes here
        episode_data = {
            "episode_index": [episode_idx] * episode_length,
            "frame_index": frame_indices,
            "timestamp": timestamps,
            "action": actions.tolist(),
            "next.done": [False] * (episode_length - 1) + [True],  # Last frame is done
            "task_index": [0] * episode_length,  # All episodes belong to task 0
            "index": list(range(self.global_frame_index, self.global_frame_index + episode_length)),
        }

        # Update global frame index
        self.global_frame_index += episode_length

        # Add observations (these should NOT include video data)
        episode_data.update(observations)

        # Add optional fields if available
        if "terminated" in trajectory:
            episode_data["terminated"] = filtered_trajectory["terminated"].tolist()
            self.avg.append(np.sum(filtered_trajectory["terminated"]))
        if "truncated" in trajectory:
            episode_data["truncated"] = filtered_trajectory["truncated"].tolist()
        if "success" in trajectory:
            episode_data["success"] = filtered_trajectory["success"].tolist()
        if "rewards" in trajectory:
            episode_data["reward"] = filtered_trajectory["rewards"].tolist()
        episode_data["expert_mask"] = (
            filtered_trajectory["expert_mask"].tolist()
            if "expert_mask" in trajectory
            else np.ones_like(filtered_trajectory["truncated"], dtype=bool).tolist()
        )

        return pd.DataFrame(episode_data)

    # METADATA AND STATISTICS

    def create_metadata_files(self, metadata: Dict, total_episodes: int, total_frames: int, sample_data: Dict = None):
        """Create LeRobot metadata files."""

        # CRITICAL: Use the video keys that were actually created during conversion
        video_keys = sorted(list(self._video_keys))

        print(f"Video keys that will be in info.json: {video_keys}")

        # Count videos
        total_videos = 0
        for chunk_dir in self.video_dir.glob("chunk-*"):
            if chunk_dir.is_dir():
                for video_key in video_keys:
                    video_dir = chunk_dir / video_key
                    if video_dir.exists() and video_dir.is_dir():
                        video_files = list(video_dir.glob("*.mp4"))
                        total_videos += len(video_files)

        print(f"Found {total_videos} video files across {len(video_keys)} video keys")

        # FIXED: Infer features schema from actual converted data, not original sample
        features_schema = self._infer_features_schema_from_converted_data(sample_data, metadata)

        # Add video features to schema even though they're not in Parquet
        for video_key in video_keys:
            features_schema[video_key] = {
                "dtype": "video",
                "shape": list(self.image_size) + [3],
                # [height, width, channels]
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": float(self.fps),
                    "video.codec": self.video_codec,
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }

        # Create info.json
        info = {
            "codebase_version": "v2.0",
            "robot_type": "panda",
            "total_episodes": total_episodes,
            "total_frames": total_frames,
            "total_tasks": 1,
            "total_videos": total_videos,
            "total_chunks": 1,
            "chunks_size": self.chunk_size,
            "fps": self.fps,
            "splits": {"train": f"0:{total_episodes}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "video_keys": video_keys,  # CRITICAL: This must match the actual video keys created
            "features": features_schema,
            "encoding": {
                "pil_kwargs": {"format": "png", "quality": 100},
                "video_kwargs": {"vcodec": self.video_codec, "pix_fmt": "yuv420p", "g": 2, "crf": 18},
            },
        }

        with open(self.meta_dir / "info.json", "w") as f:
            json.dump(info, f, indent=4)

        # Create tasks.jsonl
        task_description = metadata.get("env_info", {}).get("env_id", self.env_id)
        tasks_data = [{"task_index": 0, "task": task_description}]

        with open(self.meta_dir / "tasks.jsonl", "w") as f:
            for task in tasks_data:
                f.write(json.dumps(task) + "\n")

        # Create episodes.jsonl
        episodes_data = []
        for i in range(total_episodes):
            episode_length = metadata["episodes"][i]["elapsed_steps"]
            episode_info = {
                "episode_index": i,
                "task_index": 0,
                "length": episode_length,
                "timestamp": f"2024-01-{i + 1:02d}T00:00:00.000000",
            }
            episodes_data.append(episode_info)

        with open(self.meta_dir / "episodes.jsonl", "w") as f:
            for episode in episodes_data:
                f.write(json.dumps(episode) + "\n")

        # Compute and save statistics
        print("Computing dataset statistics...")
        stats = self._compute_dataset_statistics()

        with open(self.meta_dir / "stats.json", "w") as f:
            json.dump(stats, f, indent=4)

        # Create README.md
        readme_content = f"""# {self.env_id} Dataset

This dataset was converted from ManiSkill format to LeRobot format.

## Dataset Information
- Environment: {self.env_id}
- Total Episodes: {total_episodes}
- Total Frames: {total_frames}
- FPS: {self.fps}
- Video Keys: {video_keys}
- Target Control Mode: {self.target_control_mode or 'Original'}

## Original ManiSkill Metadata
{json.dumps(metadata.get('env_info', {}), indent=2)}
"""

        with open(self.output_dir / "README.md", "w") as f:
            f.write(readme_content)

    def _infer_features_schema_from_converted_data(self, sample_data: Dict = None, metadata: Dict = None) -> Dict:
        """Infer the features schema from actual converted data in Parquet files."""
        features = {}

        # Load actual converted data from the first Parquet file
        parquet_files = list(self.data_dir.rglob("episode_000000.parquet"))
        if parquet_files:
            df = pd.read_parquet(parquet_files[0])
            actual_sample = df.iloc[0].to_dict()
            print("Debug - Loading schema from actual converted Parquet data")
            print(f"Debug - Actual sample keys: {list(actual_sample.keys())}")
        else:
            # Fallback to original sample
            actual_sample = sample_data
            print("Debug - No Parquet files found, using original sample data")

        if actual_sample:
            for key, value in actual_sample.items():
                # Skip video/image keys - they should not be in Parquet files
                if "image" in key.lower() or "video" in key.lower() or key.startswith("observation.images."):
                    continue

                if key == "action":
                    # FIXED: Infer action schema from actual converted actions
                    if isinstance(value, np.ndarray):
                        action_array = value
                    elif isinstance(value, list):
                        action_array = np.array(value)
                    else:
                        action_array = np.array([value])

                    action_dim = len(action_array)
                    print(f"Debug - Actual action dimension: {action_dim}")
                    print(f"Debug - Target control mode: {self.target_control_mode}")

                    # Create action names based on actual dimensions and target control mode
                    action_names = self._get_action_names_for_control_mode(action_dim, self.target_control_mode)

                    features[key] = {"dtype": "float32", "shape": [action_dim], "names": {"motors": action_names}}

                    print(f"Debug - Action schema: shape=[{action_dim}], names={action_names}")

                elif key.startswith("observation."):
                    # State observation
                    if isinstance(value, (list, np.ndarray)):
                        if isinstance(value, list):
                            obs_dim = len(value)
                        else:
                            obs_dim = len(value) if value.ndim == 1 else value.shape[-1]

                        # Use meaningful names if available
                        if (
                            key == "observation.state"
                            and hasattr(self, "_state_names")
                            and len(self._state_names) == obs_dim
                        ):
                            names = self._state_names
                        else:
                            names = [f"state_{i}" for i in range(obs_dim)]

                        features[key] = {"dtype": "float32", "shape": [obs_dim], "names": names}
                    else:
                        features[key] = {"dtype": "float32", "shape": [1], "names": ["value"]}

                elif key in ["episode_index", "frame_index", "task_index", "index"]:
                    features[key] = {"dtype": "int64", "shape": [1], "names": None}

                elif key == "timestamp":
                    features[key] = {"dtype": "float32", "shape": [1], "names": None}

                elif key in ["next.done", "next.success", "terminated", "truncated", "success"]:
                    features[key] = {"dtype": "bool", "shape": [1], "names": None}

                elif key in ["next.reward", "reward"]:
                    features[key] = {"dtype": "float32", "shape": [1], "names": None}

                else:
                    # Handle any other fields generically
                    if isinstance(value, (int, np.integer)):
                        features[key] = {"dtype": "int64", "shape": [1], "names": None}
                    elif isinstance(value, (float, np.floating)):
                        features[key] = {"dtype": "float32", "shape": [1], "names": None}
                    elif isinstance(value, (bool, np.bool_)):
                        features[key] = {"dtype": "bool", "shape": [1], "names": None}

        # Add default required fields if missing
        required_fields = {
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
        }

        for field, schema in required_fields.items():
            if field not in features:
                features[field] = schema

        print(f"Debug - Final features schema keys (excluding video): {list(features.keys())}")
        return features

    def _get_action_names_for_control_mode(self, action_dim: int, control_mode: str = None) -> List[str]:
        """Get meaningful action names based on control mode and actual action dimensions."""

        if control_mode == "pd_joint_pos" and action_dim >= 8:
            # Absolute joint positions for Panda (7 joints + gripper, possibly with extra dimensions)
            action_names = [
                "panda_joint1_pos",  # Shoulder pan joint position
                "panda_joint2_pos",  # Shoulder lift joint position
                "panda_joint3_pos",  # Elbow joint position
                "panda_joint4_pos",  # Wrist 1 joint position
                "panda_joint5_pos",  # Wrist 2 joint position
                "panda_joint6_pos",  # Wrist 3 joint position
                "panda_joint7_pos",  # Wrist 4 joint position
                "gripper_pos",  # Gripper position
            ]
            # Add extra dimensions if present
            for i in range(8, action_dim):
                action_names.append(f"extra_action_{i}")

        elif control_mode == "pd_joint_delta_pos" and action_dim >= 8:
            # Joint position deltas for Panda
            action_names = [
                "panda_joint1_delta",  # Shoulder pan joint delta
                "panda_joint2_delta",  # Shoulder lift joint delta
                "panda_joint3_delta",  # Elbow joint delta
                "panda_joint4_delta",  # Wrist 1 joint delta
                "panda_joint5_delta",  # Wrist 2 joint delta
                "panda_joint6_delta",  # Wrist 3 joint delta
                "panda_joint7_delta",  # Wrist 4 joint delta
                "gripper_pos",  # Gripper position
            ]
            # Add extra dimensions if present
            for i in range(8, action_dim):
                action_names.append(f"extra_action_{i}")

        elif action_dim == 7:
            # Most likely pd_ee_delta_pose (6-DOF end-effector + gripper)
            action_names = [
                "ee_delta_pos_x",  # End-effector delta position X
                "ee_delta_pos_y",  # End-effector delta position Y
                "ee_delta_pos_z",  # End-effector delta position Z
                "ee_delta_rot_x",  # End-effector delta rotation X
                "ee_delta_rot_y",  # End-effector delta rotation Y
                "ee_delta_rot_z",  # End-effector delta rotation Z
                "gripper_pos",  # Gripper position
            ]

        elif action_dim == 4:
            # pd_ee_delta_pos (3-DOF position + gripper)
            action_names = [
                "ee_delta_pos_x",  # End-effector delta position X
                "ee_delta_pos_y",  # End-effector delta position Y
                "ee_delta_pos_z",  # End-effector delta position Z
                "gripper_pos",  # Gripper position
            ]

        else:
            # Fallback to generic names
            action_names = [f"action_{i}" for i in range(action_dim)]

        return action_names

    def _infer_features_schema(self, sample_data: Dict = None) -> Dict:
        """Infer the features schema for LeRobot format from actual data.

        CRITICAL: This should NOT include video features - those are added separately.
        """
        features = {}

        if sample_data is None:
            # Load first episode to infer schema
            parquet_files = list(self.data_dir.rglob("episode_000000.parquet"))
            if parquet_files:
                df = pd.read_parquet(parquet_files[0])
                sample_data = df.iloc[0].to_dict()
                print(f"Debug - Sample data keys for schema inference: {list(sample_data.keys())}")

        if sample_data:
            for key, value in sample_data.items():
                # Skip video/image keys - they should not be in Parquet files
                if "image" in key.lower() or "video" in key.lower() or key.startswith("observation.images."):
                    continue

                print(f"Debug - Processing schema for {key}: {type(value)}, value: {str(value)[:100]}")

                if key == "action":
                    if isinstance(value, list):
                        action_dim = len(value)
                        features[key] = {
                            "dtype": "float32",
                            "shape": [action_dim],
                            "names": {"motors": [f"motor_{i}" for i in range(action_dim)]},
                        }
                    else:
                        features[key] = {"dtype": "float32", "shape": [1], "names": {"motors": ["motor_0"]}}

                elif key.startswith("observation."):
                    # State observation
                    if isinstance(value, list):
                        obs_dim = len(value)

                        # Use meaningful names if available
                        if (
                            key == "observation.state"
                            and hasattr(self, "_state_names")
                            and len(self._state_names) == obs_dim
                        ):
                            names = self._state_names
                        else:
                            # Create meaningful names based on observation type
                            if "state" in key.lower():
                                names = [f"state_{i}" for i in range(obs_dim)]
                            elif "joint" in key.lower():
                                names = [f"joint_{i}" for i in range(obs_dim)]
                            elif "pos" in key.lower():
                                names = (
                                    ["x", "y", "z"][:obs_dim] if obs_dim <= 3 else [f"pos_{i}" for i in range(obs_dim)]
                                )
                            elif "quat" in key.lower():
                                names = (
                                    ["qx", "qy", "qz", "qw"][:obs_dim]
                                    if obs_dim <= 4
                                    else [f"quat_{i}" for i in range(obs_dim)]
                                )
                            else:
                                names = [f"dim_{i}" for i in range(obs_dim)]

                        features[key] = {"dtype": "float32", "shape": [obs_dim], "names": names}
                    else:
                        features[key] = {"dtype": "float32", "shape": [1], "names": ["value"]}

                elif key in ["episode_index", "frame_index", "task_index", "index"]:
                    features[key] = {"dtype": "int64", "shape": [1], "names": None}

                elif key == "timestamp":
                    features[key] = {"dtype": "float32", "shape": [1], "names": None}

                elif key in ["next.done", "next.success", "terminated", "truncated", "success"]:
                    features[key] = {"dtype": "bool", "shape": [1], "names": None}

                elif key in ["next.reward", "reward"]:
                    features[key] = {"dtype": "float32", "shape": [1], "names": None}

                else:
                    # Handle any other fields generically
                    if isinstance(value, (int, np.integer)):
                        features[key] = {"dtype": "int64", "shape": [1], "names": None}
                    elif isinstance(value, (float, np.floating)):
                        features[key] = {"dtype": "float32", "shape": [1], "names": None}
                    elif isinstance(value, (bool, np.bool_)):
                        features[key] = {"dtype": "bool", "shape": [1], "names": None}
                    elif isinstance(value, list):
                        # Infer from first element
                        if len(value) > 0:
                            first_elem = value[0]
                            if isinstance(first_elem, (int, np.integer)):
                                dtype = "int64"
                            elif isinstance(first_elem, (float, np.floating)):
                                dtype = "float32"
                            elif isinstance(first_elem, (bool, np.bool_)):
                                dtype = "bool"
                            else:
                                dtype = "float32"  # default

                            features[key] = {
                                "dtype": dtype,
                                "shape": [len(value)],
                                "names": [f"dim_{i}" for i in range(len(value))],
                            }

        # Add default required fields if missing
        required_fields = {
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
        }

        for field, schema in required_fields.items():
            if field not in features:
                features[field] = schema

        print(f"Debug - Final features schema keys (excluding video): {list(features.keys())}")
        return features

    def _compute_dataset_statistics(self) -> Dict:
        """Compute statistics for all numeric fields in the dataset."""
        stats = {}  # FIXED: Remove the outer "stats" key

        # Find all parquet files
        parquet_files = list(self.data_dir.rglob("*.parquet"))

        if not parquet_files:
            return stats

        # Collect all numeric data
        numeric_data = {}

        # Sample a subset of files for efficiency (but ensure we get good statistics)
        sample_files = parquet_files[:]

        print(f"Computing statistics from {len(sample_files)} sample files...")

        for parquet_file in tqdm(sample_files, desc="Computing statistics"):
            df = pd.read_parquet(parquet_file)

            for column in df.columns:
                # Skip index and boolean columns
                if column in ["episode_index", "frame_index", "task_index", "index"]:
                    continue
                if column in ["next.done", "terminated", "truncated", "success", "next.success"]:
                    continue

                values = df[column].values

                # Handle different column types
                if column in ["action", "observation.state"]:  # noqa: SIM114
                    # Handle array columns (actions, observations)
                    if len(values) > 0 and isinstance(values[0], np.ndarray):
                        # Stack all arrays into a 2D array
                        stacked_values = np.stack([v for v in values if v is not None])
                        if stacked_values.size > 0:
                            if column not in numeric_data:
                                numeric_data[column] = []
                            numeric_data[column].append(stacked_values)

                elif column.startswith("observation.") and not column.startswith("observation.images"):
                    # Handle other observation arrays
                    if len(values) > 0 and isinstance(values[0], np.ndarray):
                        stacked_values = np.stack([v for v in values if v is not None])
                        if stacked_values.size > 0:
                            if column not in numeric_data:
                                numeric_data[column] = []
                            numeric_data[column].append(stacked_values)

                elif column in ["timestamp", "reward", "next.reward"]:
                    # Handle scalar numeric columns
                    clean_values = np.array([v for v in values if v is not None and not pd.isna(v)])
                    if clean_values.size > 0:
                        if column not in numeric_data:
                            numeric_data[column] = []
                        numeric_data[column].append(clean_values.reshape(-1, 1))  # Make 2D for consistency

        # Compute statistics for each field
        for field, data_list in numeric_data.items():
            if not data_list:
                continue

            print(f"Computing stats for {field}...")

            # Concatenate all data
            all_data = np.concatenate(data_list, axis=0)

            if all_data.ndim == 1:
                all_data = all_data.reshape(-1, 1)

            # Compute stats per dimension
            stats[field] = {
                "mean": np.mean(all_data, axis=0).tolist(),
                "std": np.std(all_data, axis=0).tolist(),
                "min": np.min(all_data, axis=0).tolist(),
                "max": np.max(all_data, axis=0).tolist(),
            }

            print(f"  {field}: shape {all_data.shape}, dims {len(stats[field]['mean'])}")

        print(f"Statistics computed for {len(stats)} fields: {list(stats.keys())}")
        return stats

    def convert(self):
        """Main conversion method."""
        print(f"Converting ManiSkill dataset from {self.input_dir} to LeRobot format at {self.output_dir}")

        # Load ManiSkill data
        print("Loading ManiSkill dataset...")
        metadata, trajectories = self.load_maniskill_dataset()

        print(f"Found {len(trajectories)} episodes")

        # Limit number of episodes if specified
        if self.max_episodes is not None:
            original_count = len(trajectories)
            trajectories = trajectories[: self.max_episodes]
            print(f"Limited to {len(trajectories)} episodes (was {original_count})")

        # Reset global frame index
        self.global_frame_index = 0

        # Convert episodes
        total_frames = 0
        current_chunk = 0
        chunk_dir = self.data_dir / f"chunk-{current_chunk:03d}"
        chunk_dir.mkdir(exist_ok=True)

        sample_episode_data = None

        for episode_idx, trajectory in enumerate(tqdm(trajectories, desc="Converting episodes")):
            # Convert episode
            episode_df = self.convert_episode_to_lerobot(trajectory, episode_idx)
            metadata["episodes"][episode_idx]["elapsed_steps"] = len(episode_df)
            total_frames += len(episode_df)

            # Save sample data from first episode for schema inference
            if episode_idx == 0:
                sample_episode_data = episode_df.iloc[0].to_dict()

            # Save episode as parquet
            episode_file = chunk_dir / f"episode_{episode_idx:06d}.parquet"
            episode_df.to_parquet(episode_file, index=False)

            # Create new chunk if needed
            if (episode_idx + 1) % self.chunk_size == 0:
                current_chunk += 1
                chunk_dir = self.data_dir / f"chunk-{current_chunk:03d}"
                chunk_dir.mkdir(exist_ok=True)

        # Create metadata files
        print("Creating metadata files...")
        self.create_metadata_files(metadata, len(trajectories), total_frames, sample_episode_data)

        print(f"Conversion complete! Dataset saved to {self.output_dir}")
        print(f"Total episodes converted: {len(trajectories)}")
        print(f"Total frames: {total_frames}")
        print(f"Video keys created: {sorted(list(self._video_keys))}")
        if self.max_episodes:
            print(f"Episode limit applied: {self.max_episodes}")
        if self.target_control_mode:
            print(f"Target control mode: {self.target_control_mode}")


def main():
    parser = argparse.ArgumentParser(description="Convert ManiSkill dataset to LeRobot format")
    parser.add_argument("--input-dir", type=str, required=True, help="Path to ManiSkill dataset directory")
    parser.add_argument("--output-dir", type=str, required=True, help="Path to output LeRobot dataset directory")
    parser.add_argument("--env-id", type=str, required=True, help="ManiSkill environment ID")
    parser.add_argument("--fps", type=int, default=20, help="Video FPS for output videos")
    parser.add_argument(
        "--video-backend", type=str, default="cv2", choices=["cv2", "imageio"], help="Video processing backend"
    )
    parser.add_argument("--chunk-size", type=int, default=1000, help="Number of episodes per chunk directory")
    parser.add_argument("--image-size", type=str, default="480x640", help="Image size for videos (height*width)")
    parser.add_argument("--video-codec", type=str, default="libx264", help="Video codec for compression")
    parser.add_argument(
        "--replay-with-obs", action="store_true", help="Replay environment to generate visual observations"
    )
    parser.add_argument(
        "--obs-mode", type=str, default="rgb", help="Observation mode for replay (if --replay-with-obs is used)"
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to convert (default: convert all episodes)",
    )
    parser.add_argument(
        "--target-control-mode",
        type=str,
        default=None,
        choices=["pd_joint_pos", "pd_ee_delta_pose", "pd_ee_delta_pos", "pd_joint_delta_pos"],
        help="Target control mode for action conversion during replay",
    )
    parser.add_argument(
        "--camera-names",
        type=str,
        nargs="+",
        default=["base_camera", "wrist_camera"],
        help="Camera names to create observations for",
    )
    parser.add_argument("--clip-actions", action="store_true", help="Clip action in [-1,1]")
    parser.add_argument(
        "--filter-static-steps",
        action="store_true",
        help="Filter out static steps where qpos ≈ action (for absolute control modes)",
    )  # DEPRECATED
    parser.add_argument(
        "--static-threshold",
        type=float,
        default=0.00005,
        help="MSE threshold for filtering static steps (default: 1e-3)",
    )  # DEPRECATED

    args = parser.parse_args()

    # Parse image size
    height, width = map(int, args.image_size.split("x"))
    image_size = (height, width)

    # Create converter
    converter = ManiSkillToLeRobotConverter(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        env_id=args.env_id,
        fps=args.fps,
        video_backend=args.video_backend,
        chunk_size=args.chunk_size,
        image_size=image_size,
        video_codec=args.video_codec,
        replay_with_obs=args.replay_with_obs,
        obs_mode=args.obs_mode,
        camera_names=args.camera_names,
        filter_static_steps_flag=args.filter_static_steps,
        static_threshold=args.static_threshold,
        target_control_mode=args.target_control_mode,
        clip_actions=args.clip_actions,
        max_episodes=args.max_episodes,
    )

    # Run conversion
    converter.convert()


if __name__ == "__main__":
    main()
