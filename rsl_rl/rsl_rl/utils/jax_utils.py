####
import jax
import jax.numpy as jnp
from jax import dlpack as jax_dlpack

import flax.linen as fnn
from flax import struct


import optax

import torch
from torch.utils import dlpack as torch_dlpack

from typing import Any, Sequence
####


class SimpleMLPJax(fnn.Module):
    input_dim: int
    output_dim: int
    layer_sizes: Sequence[int] = (256, 256)
    kernel_init: fnn.initializers.Initializer = fnn.initializers.orthogonal()
    flatten: bool = False
    activation: Any = fnn.elu

    @fnn.compact
    def __call__(self, x: jax.Array):
        for lsize in self.layer_sizes:
            x = fnn.Dense(lsize, kernel_init=self.kernel_init)(x)
            x = fnn.elu(x)
        x = fnn.Dense(self.output_dim, kernel_init=self.kernel_init)(x)

        if self.flatten: return x.flatten() 
        else: return x


def j2t(x_jax):
    x_torch = torch_dlpack.from_dlpack(jax_dlpack.to_dlpack(x_jax)) # type: ignore
    return x_torch

def t2j(x_torch):
    x_torch = x_torch.contiguous() # https://github.com/google/jax/issues/8082
    x_jax = jax_dlpack.from_dlpack(torch_dlpack.to_dlpack(x_torch)) # type: ignore
    return x_jax

from typing import Callable, NamedTuple, Optional
import optax

def loss_and_pgrad(loss_fn: Callable,
                   pmap_axis_name: Optional[str],
                   has_aux: bool = False):
    g = jax.value_and_grad(loss_fn, has_aux=has_aux)

    def h(*args, **kwargs):
        value, grad = g(*args, **kwargs)
        return value, jax.lax.pmean(grad, axis_name=pmap_axis_name)

    return g if pmap_axis_name is None else h

def gradient_update_fn(loss_fn: Callable,
                       optimizer: optax.GradientTransformation,
                       pmap_axis_name: Optional[str],
                       has_aux: bool = False):
    """Wrapper of the loss function that apply gradient updates.

    Args:
        loss_fn: The loss function.
        optimizer: The optimizer to apply gradients.
        pmap_axis_name: If relevant, the name of the pmap axis to synchronize
        gradients.
        has_aux: Whether the loss_fn has auxiliary data.

    Returns:
        A function that takes the same argument as the loss function plus the
        optimizer state. The output of this function is the loss, the new parameter,
        and the new optimizer state.
    """
    loss_and_pgrad_fn = loss_and_pgrad(
        loss_fn, pmap_axis_name=pmap_axis_name, has_aux=has_aux)

    @jax.jit
    def f(*args, optimizer_state):
        value, grads = loss_and_pgrad_fn(*args)
        params_update, optimizer_state = optimizer.update(grads, optimizer_state)
        params = optax.apply_updates(args[0], params_update)
        return value, params, optimizer_state

    return f

def ema(new_params, old_params, tau):
    """Update slow-moving average of online network (target network) at rate tau."""
    return optax.incremental_update(new_params, old_params, tau)