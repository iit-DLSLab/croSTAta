import inspect
import re
from types import SimpleNamespace
from typing import Any, Callable, Dict, ItemsView, KeysView, List, ValuesView

import numpy as np
import torch
from gymnasium import spaces

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}


def create_spaces_from_cfg(input_shape, output_shape):
    # Create action space
    action_space = spaces.Box(
        low=-100,
        high=100,
        shape=output_shape["action"] if "action" in output_shape else output_shape["actions"],
        dtype=np.float32,
    )

    # Create observation space
    image_spaces, state_spaces = {}, {}
    obs_wrapper, img_wrapper = False, False
    for key, shape in input_shape.items():
        parts = key.split(".")
        if parts[0] == "observation":
            obs_wrapper = True
            parts.pop(0)
        if parts[0] == "images":
            img_wrapper = True
            parts.pop(0)
            image_spaces[parts[-1]] = spaces.Box(low=0, high=255, shape=shape, dtype=np.uint8)
        if "image" in parts[0]:
            image_spaces[parts[-1]] = spaces.Box(low=0, high=255, shape=shape, dtype=np.uint8)
        elif parts[0] == "state" or parts[0] == "privileged":
            state_spaces[parts[-1]] = spaces.Box(low=-10, high=10, shape=shape, dtype=np.float32)

    # Build the nested spaces correctly
    obs_dict = state_spaces
    if img_wrapper:
        obs_dict["images"] = spaces.Dict(image_spaces)
    else:
        obs_dict.update(image_spaces)
    if obs_wrapper:
        observation_space = spaces.Dict({"observation": spaces.Dict(obs_dict)})
    else:
        observation_space = spaces.Dict(obs_dict)

    return observation_space, action_space


def extract_shapes_from_space(space):
    """Extract shapes from a gym space object."""
    shapes = {}

    if isinstance(space, spaces.Dict):
        for key, subspace in space.spaces.items():
            if isinstance(subspace, spaces.Box):
                shapes[key] = list(subspace.shape)
            elif isinstance(subspace, spaces.Dict):
                # Handle nested dict spaces
                subshapes = extract_shapes_from_space(subspace)
                for subkey, subshape in subshapes.items():
                    shapes[f"{key}.{subkey}"] = subshape
    elif isinstance(space, spaces.Box):
        shapes[""] = list(space.shape)  # Use empty key for non-dict spaces

    return shapes


def dict_to_obj(d: dict) -> SimpleNamespace:
    """Recursively converts a dictionary to a SimpleNamespace for attribute access."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_obj(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [dict_to_obj(i) for i in d]
    return d


class DictObj(dict):
    """Hybrid class supporting both dict and attribute access."""

    def __init__(self, data: Dict | List):
        if isinstance(data, dict):
            for key, value in data.items():
                setattr(self, key, self._wrap(value))
        elif isinstance(data, list):
            # Only wrap lists of dicts/lists
            if all(isinstance(item, (dict, list)) for item in data):
                for index, item in enumerate(data):
                    setattr(self, str(index), self._wrap(item))
            else:
                # Leave lists of non-dict/non-list types unchanged
                self.__dict__ = data
        else:
            raise ValueError("DictObj requires a dict or list")

    def _wrap(self, value: Any) -> Any:
        """Recursively wrap dicts and lists into DictObj."""
        if isinstance(value, dict):
            return DictObj(value)
        elif isinstance(value, list):
            # Only wrap lists of dicts/lists
            if all(isinstance(item, (dict, list)) for item in value):
                return [self._wrap(item) for item in value]
            else:
                return value  # Leave lists of non-dict/non-list types unchanged
        return value

    # Dictionary-like access
    def __getitem__(self, key: str | int) -> Any:
        return getattr(self, str(key) if isinstance(key, int) else key)

    def __setitem__(self, key: str | int, value: Any) -> None:
        setattr(self, str(key) if isinstance(key, int) else key, self._wrap(value))

    def __contains__(self, key: str | int) -> bool:
        return hasattr(self, str(key) if isinstance(key, int) else key)

    # Dictionary methods
    def keys(self) -> KeysView:
        return self.__dict__.keys()

    def items(self) -> ItemsView:
        return self.__dict__.items()

    def values(self) -> ValuesView:
        return self.__dict__.values()

    # Iteration
    def __iter__(self):
        return iter(self.__dict__)

    # Convert to raw Python types
    def as_dict(self) -> Dict | List:
        if isinstance(self.__dict__, dict):
            return {k: self._unwrap(v) for k, v in self.__dict__.items()}
        elif isinstance(self.__dict__, list):
            return [self._unwrap(v) for v in self.__dict__]

    def _unwrap(self, value: Any) -> Any:
        if isinstance(value, DictObj):
            return value.as_dict()
        elif isinstance(value, list):
            return [self._unwrap(item) for item in value]
        return value

    def __repr__(self) -> str:
        return f"DictObj({self.as_dict()})"


def pad_to_dim(x: torch.Tensor, target_dim: int, axis: int = -1, padding_side: str = "right") -> torch.Tensor:
    """
    Pad a tensor to the target dimension with zeros along the specified axis.

    Args:
        x: Input tensor
        target_dim: Target dimension size
        axis: Axis along which to pad
        padding_side: Which side to add padding ('left' or 'right')
    """
    padded_x = x

    if axis < 0:
        axis = x.dim() + axis

    current_dim = x.shape[axis]
    if current_dim < target_dim:
        # Init padding shape with zeros
        pad = [0] * (2 * x.dim())
        # Calculate padding index based on axis
        pad_idx = 2 * (x.dim() - 1 - axis)

        # Apply padding to left or right side based on padding_side parameter
        if padding_side.lower() == "left":
            pad[pad_idx] = target_dim - current_dim  # Left padding
        else:  # Default to right padding
            pad[pad_idx + 1] = target_dim - current_dim  # Right padding

        padded_x = torch.nn.functional.pad(x, pad)

    return padded_x


def pad_tensors(tensor_list):
    """
    Pad a tensors from a list to max shape adding zeros at the beginning.

    Args:
        tensor_list: List of tensors
    """
    if tensor_list is None or (not isinstance(tensor_list, list) and not isinstance(tensor_list, tuple)):
        return tensor_list

    if len(tensor_list) == 1:
        return tensor_list[0]

    # Find max shape for each dimension
    max_shapes = [max(t.shape[dim] for t in tensor_list) for dim in range(len(tensor_list[0].shape))]

    # Pad and concatenate
    padded = []
    for tensor in tensor_list:
        # Calculate padding (reversed order for torch.nn.functional.pad)
        padding = []
        for dim in reversed(range(len(tensor.shape))):
            pad_size = max_shapes[dim] - tensor.shape[dim]
            padding.extend([pad_size, 0])

        padded_tensor = torch.nn.functional.pad(tensor, padding, value=0) if any(p > 0 for p in padding) else tensor
        padded.append(padded_tensor)

    return padded


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Make a boolean mask for the given dimensions.

    Example:
        make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
        make_bool_mask(2, 0, 2) == (True, True, True, True)

    Args:
        dims: The dimensions to make the mask for.

    Returns:
        A tuple of booleans.
    """
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * dim)
        else:
            result.extend([False] * -dim)
    return tuple(result)


def _is_image_space_channels_first(observation_space):
    """
    Check if an image observation space is channels-first.

    Args:
        observation_space: The space to check

    Returns:
        bool: True if channels are first, False otherwise
    """
    smallest_dimension = np.argmin(observation_space.shape).item()
    return smallest_dimension == 0


def _is_image_space(observation_space, check_channels=False, normalized_image=False):
    """
    Check if an observation space is an image space.

    Args:
        observation_space: The space to check
        check_channels: Whether to check the number of channels
        normalized_image: Whether the image is already normalized

    Returns:
        bool: True if the space is an image space
    """
    check_dtype = check_bounds = not normalized_image
    if isinstance(observation_space, spaces.Box) and len(observation_space.shape) == 3:
        # Check the type
        if check_dtype and observation_space.dtype != np.uint8:
            return False

        # Check the value range
        incorrect_bounds = np.any(observation_space.low != 0) or np.any(observation_space.high != 255)
        if check_bounds and incorrect_bounds:
            return False

        # Skip channels check
        if not check_channels:
            return True

        # Check the number of channels
        if _is_image_space_channels_first(observation_space):
            n_channels = observation_space.shape[0]
        else:
            n_channels = observation_space.shape[-1]

        # GrayScale, RGB, RGBD
        return n_channels in [1, 3, 4]

    return False


def print_dict(val, nesting: int = -4, start: bool = True):
    """Outputs a nested dictionary."""
    if isinstance(val, dict):
        if not start:
            print("")
        nesting += 4
        for k in val:
            print(nesting * " ", end="")
            print(k, end=": ")
            print_dict(val[k], nesting, start=False)
    else:
        # deal with functions in print statements
        if callable(val):
            print(callable_to_string(val))
        else:
            print(val)


def callable_to_string(value: Callable) -> str:
    """Converts a callable object to a string.

    Args:
        value: A callable object.

    Raises:
        ValueError: When the input argument is not a callable object.

    Returns:
        A string representation of the callable object.
    """
    # check if callable
    if not callable(value):
        raise ValueError(f"The input argument is not callable: {value}.")
    # check if lambda function
    if value.__name__ == "<lambda>":
        # we resolve the lambda expression by checking the source code and extracting the line with lambda expression
        # we also remove any comments from the line
        lambda_line = inspect.getsourcelines(value)[0][0].strip().split("lambda")[1].strip().split(",")[0]
        lambda_line = re.sub(r"#.*$", "", lambda_line).rstrip()
        return f"lambda {lambda_line}"
    else:
        # get the module and function name
        module_name = value.__module__
        function_name = value.__name__
        # return the string
        return f"{module_name}:{function_name}"
