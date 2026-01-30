
# from rsl_rl.modules import PlanPrivActorCritic
import jax
import jax.numpy as jnp
# import flax.linen as fnn
# from rsl_rl.utils.jax_utils import j2t, t2j
import torch
import functools
import distrax
from torch2jax import coerce, implements, Torchish, t2j_function, t2j, j2t

# Add ELU activation function
@implements(torch.nn.functional.elu)
def elu(x, alpha=1.0, inplace=False):
    # Can't use `connect` since jax.nn.elu does not have an `inplace` option.
    if inplace:
        assert isinstance(x, Torchish)
        x.value = jax.nn.elu(x.value)
        return x
    else:
        return jax.nn.elu(coerce(x))


class JaxMPC():
    def __init__(self, actor_critic, is_latent=False):
        # Modules
        estimator = t2j(actor_critic.predictor.predictor_v)
        jax_params_model = {k: t2j(v) for k, v in actor_critic.predictor.predictor_v.named_parameters()}
        self.estimator = functools.partial(estimator, state_dict=jax_params_model) # type: ignore

        actor = t2j(actor_critic.actor)
        jax_params_actor = {k: t2j(v) for k, v in actor_critic.actor.named_parameters()}
        self.esti_actor = functools.partial(actor, state_dict=jax_params_actor) # type: ignore

        predictor_d = t2j(actor_critic.predictor.predictor_d)
        jax_params_d = {k: t2j(v) for k, v in actor_critic.predictor.predictor_d.named_parameters()}
        self.dynamics = functools.partial(predictor_d, state_dict=jax_params_d) # type: ignore

        predictor_pi = t2j(actor_critic.predictor.predictor_pi)
        jax_params_pi = {k: t2j(v) for k, v in actor_critic.predictor.predictor_pi.named_parameters()}
        self.pi = functools.partial(predictor_pi, state_dict=jax_params_pi) # type: ignore

        predictor_c = t2j(actor_critic.predictor.predictor_c)
        jax_params_c = {k: t2j(v) for k, v in actor_critic.predictor.predictor_c.named_parameters()}
        self.value = functools.partial(predictor_c, state_dict=jax_params_c) # type: ignore

        predictor_r = t2j(actor_critic.predictor.predictor_r)
        jax_params_r = {k: t2j(v) for k, v in actor_critic.predictor.predictor_r.named_parameters()}
        self.reward = functools.partial(predictor_r, state_dict=jax_params_r) # type: ignore

        self.act_dim = actor_critic.num_actions
        self.num_one_step_obs = actor_critic.num_one_step_obs
        self.state_dim = actor_critic.predictor.state_dim # For now same as num_one_step_obs, may change
        self.hist_size = actor_critic.predictor.hist_size
        self.horizon = 8
        self.gamma = 0.99 # Taken from config

        print("\033[93mWarning: Using Hard Coded Barrier Reward Shaping Of Go1 (compute_reward).\033[0m")

        self.is_latent = is_latent

    @functools.partial(jax.jit, static_argnums=(0,))
    def plan(self, rng, obs):
        """
            Plan for the next action
            TODO: MPC State, iCEM
        """
        state = obs[..., :self.state_dim] # Current state
        return self.mpc(rng, state)

    @functools.partial(jax.vmap, in_axes=(None, None, 0))
    def mpc(self, rng, z0):
        """
            Plan for the next action using MPPI in action space
        """
        N = 6 # Number of iterations
        K = 60 # Number of elite samples
        M = 500 # samples per iteration
        smooth = 0.95 # Smoothing factor
        temp = 0.5 # Temperature for weighting the rewards
        num_pi_traj = 30 # Number of initial trajectories

        def warm_start_mpc(rng_warm):
            # Warm start the mpc using policy rollouts
            # Remember mpc will optimize on actions!
            warm_start = []

            # Create num_pi_traj number of initial z0
            z_k = jnp.repeat(jnp.expand_dims(z0, axis=0), num_pi_traj, axis=0)
            for k in range(0, self.horizon):
                rng_warm, rng_pi = jax.random.split(rng_warm)
                act_k = self.pi(z_k)
                z_kp1 = self.dynamics(jnp.concatenate([z_k, act_k], axis=-1))

                # Add time dimension in middle
                warm_start.append(jnp.expand_dims(act_k, axis=1)) # type: ignore
                z_k = z_kp1
            
            # Shape: (num_pi_traj, horizon, nu)
            warm_start = jnp.concatenate(warm_start, axis=1)

            return warm_start

        rng, rng_warm = jax.random.split(rng)
        # Initialize the mean and std_dev
        actor_trajs = warm_start_mpc(rng_warm)
        actor_mean = jnp.mean(actor_trajs, axis=0) # (horizon, nu)
        mean = actor_mean.copy()
        std_dev = actor_trajs.std(axis=0) # (horizon, nu)

        def rew_k_fn(k: int, z_k: jax.Array, act_k: jax.Array):
            r_k = self.reward(jnp.concatenate([z_k, act_k], axis=-1))
            reward_k = jnp.where((k == self.horizon - 1),
                self.value(z_k),
                r_k)
            
            # # Actor Regularization
            # reward_k -= 0.5 * jnp.sum((act_k - actor_mean[k])**2)

            return (self.gamma**k) * reward_k

        def total_reward(u_sample):
            total_reward = 0.
            z_k = z0
            for k in range(0, self.horizon):
                z_k = self.dynamics(jnp.concatenate([z_k, u_sample[k]], axis=-1))
                total_reward += rew_k_fn(k, z_k, u_sample[k])
            return total_reward

        action_samples = jnp.zeros((num_pi_traj + M, self.horizon, self.act_dim))
        action_samples = action_samples.at[:num_pi_traj].set(actor_trajs)

        for _ in range(N):
            rng, rng_i = jax.random.split(rng)

            samples = jax.random.normal(rng_i, (M, self.horizon, self.act_dim)) * std_dev + mean
            samples = jnp.clip(samples, -1, 1)
            action_samples = action_samples.at[num_pi_traj:].set(samples)

            # Evaluate cost of the samples using vmap
            returns = jax.vmap(total_reward)(action_samples) # (M, 1)

            # Select the top K% samples according to the returns
            elite_idxs = jnp.argsort(returns)[-K:].squeeze(axis=-1) # (K,)
            elite_set = action_samples[elite_idxs] # (K, horizon, nu)

            # MPPI step
            elite_returns = returns[elite_idxs] # (K, 1) # type: ignore
            max_ret = jnp.max(elite_returns)
            score = jnp.exp((elite_returns - max_ret) * temp)
            score = score / jnp.sum(score)
            score_expand = jnp.expand_dims(score, axis=-1) # (K, 1, 1)

            # (horizon, nu)
            _mean = jnp.sum(score_expand * elite_set, axis=0) / (score_expand.sum(axis=0) + 1e-6)
            _std_dev = jnp.sqrt(
                jnp.sum(score_expand * (elite_set - _mean)**2, axis=0) / (score_expand.sum(axis=0) + 1e-6)
            )
            _std_dev = jnp.clip(_std_dev, 0.025, 2)

            # Fit a Gaussian to the elite set with momentum
            mean = (1 - smooth) * mean + smooth * _mean
            std_dev = (1 - smooth) * std_dev + smooth * _std_dev

        mpc_dist = distrax.MultivariateNormalDiag(loc=mean[0], scale_diag=std_dev[0])
        actions = mpc_dist.sample(seed=rng)

        return actions