# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import overload, TYPE_CHECKING

import torch
from tensordict import TensorDictBase, unravel_key
from tensordict.nn import TensorDictModuleBase
from tensordict.utils import NestedKey
from torchrl._utils import _RayServiceMetaClass, logger as torchrl_logger

from torchrl.data.tensor_specs import TensorSpec
from torchrl.envs.transforms.ray_service import RayTransform
from torchrl.envs.transforms.transforms import Transform
from torchrl.envs.transforms.utils import _DeprecatedIODevice, _update_io_device_from_to

if TYPE_CHECKING:
    from torchrl.weight_update import WeightSyncScheme

__all__ = ["ModuleTransform", "RayModuleTransform"]


class RayModuleTransform(RayTransform):
    """Ray-based ModuleTransform for distributed processing.

    This transform creates a Ray actor that wraps a ModuleTransform,
    allowing module execution in a separate Ray worker process.

    Args:
        weight_sync_scheme: Optional weight synchronization scheme for updating
            the module's weights from a parent collector. When provided, the scheme
            is initialized on the receiver side (the Ray actor) and can receive
            weight updates via torch.distributed.
        **kwargs: Additional arguments passed to RayTransform and ModuleTransform.

    Example:
        >>> from torchrl.weight_update import RayModuleTransformScheme
        >>> scheme = RayModuleTransformScheme()
        >>> transform = RayModuleTransform(module=my_module, weight_sync_scheme=scheme)
        >>> # The scheme can then be registered with a collector for weight updates
    """

    def __init__(self, *, weight_sync_scheme=None, **kwargs):
        self._weight_sync_scheme = weight_sync_scheme
        super().__init__(**kwargs)

        # After actor is created, initialize the scheme on the receiver side
        if weight_sync_scheme is not None:
            # Store transform reference in the scheme for sender initialization
            weight_sync_scheme._set_transform(self)

            weight_sync_scheme.init_on_sender()

            # Initialize receiver in the actor
            torchrl_logger.debug(
                "Setting up weight sync scheme on sender -- sender will do the remote call"
            )
            weight_sync_scheme.connect()

    @property
    def in_keys(self):
        return self._ray.get(self._actor._getattr.remote("in_keys"))

    @property
    def out_keys(self):
        return self._ray.get(self._actor._getattr.remote("out_keys"))

    def _create_actor(self, **kwargs):
        import ray

        remote = self._ray.remote(ModuleTransform)
        ray_kwargs = {}
        num_gpus = self._num_gpus
        if num_gpus is not None:
            ray_kwargs["num_gpus"] = num_gpus
        num_cpus = self._num_cpus
        if num_cpus is not None:
            ray_kwargs["num_cpus"] = num_cpus
        actor_name = self._actor_name
        if actor_name is not None:
            ray_kwargs["name"] = actor_name
        if ray_kwargs:
            remote = remote.options(**ray_kwargs)
        actor = remote.remote(**kwargs)
        # wait till the actor is ready
        ray.get(actor._ready.remote())
        return actor

    @overload
    def update_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        ...

    @overload
    def update_weights(self, params: TensorDictBase) -> None:
        ...

    def update_weights(self, *args, **kwargs) -> None:
        import ray

        if self._update_weights_method == "tensordict":
            try:
                td = kwargs.get("params", args[0])
            except IndexError:
                raise ValueError("params must be provided")
            return ray.get(self._actor._update_weights_tensordict.remote(params=td))
        elif self._update_weights_method == "state_dict":
            try:
                state_dict = kwargs.get("state_dict", args[0])
            except IndexError:
                raise ValueError("state_dict must be provided")
            return ray.get(
                self._actor._update_weights_state_dict.remote(state_dict=state_dict)
            )
        else:
            raise ValueError(
                f"Invalid update_weights_method: {self._update_weights_method}"
            )


class ModuleTransform(Transform, metaclass=_RayServiceMetaClass):
    """A transform that wraps a module.

    Keyword Args:
        module (TensorDictModuleBase): The module to wrap. Exclusive with `module_factory`. At least one of `module` or `module_factory` must be provided.
        module_factory (Callable[[], TensorDictModuleBase]): The factory to create the module. Exclusive with `module`. At least one of `module` or `module_factory` must be provided.
        no_grad (bool, optional): Whether to use gradient computation. Default is `False`.
        inverse (bool, optional): Whether to use the inverse of the module. Default is `False`.
        device (torch.device, optional): Device used to place the wrapped module at
            construction time. Until v0.17 this value is also the explicit
            input/output tensordict placement policy: incoming tensordicts are
            moved to this device for the call (TensorDict ``.to()`` copy-back).
            A later ``.to(device)`` updates this policy to the same destination;
            a dtype-only ``.to()`` does not. :attr:`ModuleTransform.device`
            returns this value and will be removed in v0.17. Defaults to `None`
            (the module is left where it is and incoming tensordicts are not
            moved).
        use_ray_service (bool, optional): Whether to use Ray service. Default is `False`.
        num_gpus (int, optional): The number of GPUs to use if using Ray. Default is `None`.
        num_cpus (int, optional): The number of CPUs to use if using Ray. Default is `None`.
        actor_name (str, optional): The name of the actor to use. Default is `None`. If an actor name is provided and
            an actor with this name already exists, the existing actor will be used.
        observation_spec_transform (TensorSpec or Callable[[TensorSpec], TensorSpec]): either a new spec for the observation
            after it has been transformed by the module, or a function that modifies the existing spec.
            When set, the module also runs at reset if every key it reads is
            in the reset output, so the observations it adds exist from the
            first step. Only the outputs present in the transformed
            observation spec are written at reset, so reward and done outputs
            never are. A module that reads step-only keys such as ``"reward"``
            still runs only after steps. With :class:`RayModuleTransform`
            nothing is written at reset, since the actor has no parent env. Defaults to None (specs unchanged, and the
            module only runs after steps).
        done_spec_transform (TensorSpec or Callable[[TensorSpec], TensorSpec]): either a new spec for the done
            after it has been transformed by the module, or a function that modifies the existing spec.
            Defaults to `None` (done specs remain unchanged).
        reward_spec_transform (TensorSpec or Callable[[TensorSpec], TensorSpec]): either a new spec for the reward
            after it has been transformed by the module, or a function that modifies the existing spec.
            Defaults to `None` (reward specs remain unchanged).
        state_spec_transform (TensorSpec or Callable[[TensorSpec], TensorSpec]): either a new spec for the state
            after it has been transformed by the module, or a function that modifies the existing spec.
            Defaults to `None` (state specs remain unchanged).
        action_spec_transform (TensorSpec or Callable[[TensorSpec], TensorSpec]): either a new spec for the action
            after it has been transformed by the module, or a function that modifies the existing spec.
            Defaults to `None` (action specs remain unchanged).

    .. warning::
        :attr:`ModuleTransform.device` is deprecated and will be removed in v0.17.
        It is an explicit input/output tensordict placement policy, not the
        location of the wrapped module. Setting it moves incoming tensordicts to
        that device for the call (TensorDict ``.to()`` copy-back). The
        constructor ``device=`` argument places the module at initialization and,
        until v0.17, also sets this I/O policy. A later ``.to(device)`` updates
        the policy to that destination.
    """

    _RayServiceClass = RayModuleTransform
    device = _DeprecatedIODevice()

    def __init__(
        self,
        *,
        module: TensorDictModuleBase | None = None,
        module_factory: Callable[[], TensorDictModuleBase] | None = None,
        no_grad: bool = False,
        inverse: bool = False,
        device: torch.device | None = None,
        use_ray_service: bool = False,  # noqa
        actor_name: str | None = None,  # noqa
        num_gpus: int | None = None,
        num_cpus: int | None = None,
        observation_spec_transform: TensorSpec
        | Callable[[TensorSpec], TensorSpec]
        | None = None,
        action_spec_transform: TensorSpec
        | Callable[[TensorSpec], TensorSpec]
        | None = None,
        reward_spec_transform: TensorSpec
        | Callable[[TensorSpec], TensorSpec]
        | None = None,
        done_spec_transform: TensorSpec
        | Callable[[TensorSpec], TensorSpec]
        | None = None,
        state_spec_transform: TensorSpec
        | Callable[[TensorSpec], TensorSpec]
        | None = None,
    ):
        super().__init__()
        if module is None and module_factory is None:
            raise ValueError(
                "At least one of `module` or `module_factory` must be provided."
            )
        if module is not None and module_factory is not None:
            raise ValueError(
                "Only one of `module` or `module_factory` must be provided."
            )
        self.module = module if module is not None else module_factory()
        if device is not None:
            # Place the module and keep device as the explicit I/O policy until v0.17.
            self.module = self.module.to(device)
            self._io_device = torch.device(device)
        self.no_grad = no_grad
        self.inverse = inverse
        self.observation_spec_transform = observation_spec_transform
        self.action_spec_transform = action_spec_transform
        self.reward_spec_transform = reward_spec_transform
        self.done_spec_transform = done_spec_transform
        self.state_spec_transform = state_spec_transform

    def to(self, *args, **kwargs):
        # Follow an explicit to(device) with the retained constructor I/O policy.
        result = super().to(*args, **kwargs)
        _update_io_device_from_to(result, *args, **kwargs)
        return result

    @property
    def in_keys(self) -> list[str]:
        return self._in_keys()

    def _in_keys(self):
        return self.module.in_keys if not self.inverse else []

    @in_keys.setter
    def in_keys(self, value: list[str] | None):
        if value is not None:
            raise RuntimeError(f"in_keys {value} cannot be set for ModuleTransform")

    @property
    def out_keys(self) -> list[str]:
        return self._out_keys()

    def _out_keys(self):
        return self.module.out_keys if not self.inverse else []

    @property
    def in_keys_inv(self) -> list[str]:
        return self._in_keys_inv()

    def _in_keys_inv(self):
        return self.module.out_keys if self.inverse else []

    @in_keys_inv.setter
    def in_keys_inv(self, value: list[str]):
        if value is not None:
            raise RuntimeError(f"in_keys_inv {value} cannot be set for ModuleTransform")

    @property
    def out_keys_inv(self) -> list[str]:
        return self._out_keys_inv()

    def _out_keys_inv(self):
        return self.module.in_keys if self.inverse else []

    @out_keys_inv.setter
    def out_keys_inv(self, value: list[str] | None):
        if value is not None:
            raise RuntimeError(
                f"out_keys_inv {value} cannot be set for ModuleTransform"
            )

    @out_keys.setter
    def out_keys(self, value: list[str] | None):
        if value is not None:
            raise RuntimeError(f"out_keys {value} cannot be set for ModuleTransform")

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return self._call(tensordict)

    def _call(self, tensordict: TensorDictBase) -> TensorDictBase:
        if self.inverse:
            return tensordict
        io_device = getattr(self, "_io_device", None)
        with torch.no_grad() if self.no_grad else nullcontext():
            with (
                tensordict.to(io_device)
                if io_device is not None
                else nullcontext(tensordict)
            ) as td:
                return self.module(td)

    def _reset(
        self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
    ) -> TensorDictBase:
        if self.inverse or self.observation_spec_transform is None:
            return tensordict_reset
        keys = self._observation_out_keys()
        available = tensordict_reset.keys(include_nested=True)
        if not keys or any(key not in available for key in self.in_keys):
            return tensordict_reset
        out = self._call(tensordict_reset.select(*self.in_keys))
        for key in keys:
            tensordict_reset.set(key, out.get(key))
        return tensordict_reset

    def _observation_out_keys(self) -> list[NestedKey]:
        """The outputs this transform declares as observations, the only ones written at reset.

        Without a parent env (for example inside the Ray actor of a
        :class:`RayModuleTransform`) the declared observations are unknown, so
        nothing is written at reset.
        """
        parent = self.parent
        if parent is None:
            return []
        observation_keys = set(
            self.transform_observation_spec(parent.full_observation_spec.clone()).keys(
                True, True
            )
        )
        return [
            key
            for key in (unravel_key(key) for key in self.out_keys)
            if key in observation_keys
        ]

    def _inv_call(self, tensordict: TensorDictBase) -> TensorDictBase:
        if not self.inverse:
            return tensordict
        io_device = getattr(self, "_io_device", None)
        with torch.no_grad() if self.no_grad else nullcontext():
            with (
                tensordict.to(io_device)
                if io_device is not None
                else nullcontext(tensordict)
            ) as td:
                return self.module(td)

    def _update_weights_tensordict(self, params: TensorDictBase) -> None:
        params.to_module(self.module, preserve_module_state=False)

    def _update_weights_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state_dict)

    def _init_weight_sync_scheme(self, scheme: WeightSyncScheme, model_id: str) -> None:
        """Initialize weight sync scheme on the receiver side (called in Ray actor).

        This method is called by RayModuleTransform after the actor is created
        to set up the receiver side of the weight synchronization scheme.

        Args:
            scheme: The weight sync scheme instance (e.g., RayModuleTransformScheme).
            model_id: Identifier for the model being synchronized.
        """
        torchrl_logger.debug(f"Initializing weight sync scheme for {model_id=}")
        scheme.init_on_receiver(model_id=model_id, context=self)
        torchrl_logger.debug(f"Setup weight sync scheme for {model_id=}")
        scheme.connect()
        self._weight_sync_scheme = scheme

    def _receive_weights_scheme(self):
        self._weight_sync_scheme.receive()

    def transform_observation_spec(self, observation_spec: TensorSpec) -> TensorSpec:
        if self.observation_spec_transform is not None:
            if isinstance(self.observation_spec_transform, TensorSpec):
                return self.observation_spec_transform
            else:
                return self.observation_spec_transform(observation_spec)
        return observation_spec

    def transform_action_spec(self, action_spec: TensorSpec) -> TensorSpec:
        if self.action_spec_transform is not None:
            if isinstance(self.action_spec_transform, TensorSpec):
                return self.action_spec_transform
            else:
                return self.action_spec_transform(action_spec)
        return action_spec

    def transform_reward_spec(self, reward_spec: TensorSpec) -> TensorSpec:
        if self.reward_spec_transform is not None:
            if isinstance(self.reward_spec_transform, TensorSpec):
                return self.reward_spec_transform
            else:
                return self.reward_spec_transform(reward_spec)
        return reward_spec

    def transform_done_spec(self, done_spec: TensorSpec) -> TensorSpec:
        if self.done_spec_transform is not None:
            if isinstance(self.done_spec_transform, TensorSpec):
                return self.done_spec_transform
            else:
                return self.done_spec_transform(done_spec)
        return done_spec

    def transform_state_spec(self, state_spec: TensorSpec) -> TensorSpec:
        if self.state_spec_transform is not None:
            if isinstance(self.state_spec_transform, TensorSpec):
                return self.state_spec_transform
            else:
                return self.state_spec_transform(state_spec)
        return state_spec
