# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import os
import copy
import torch
import numpy as np
import random
from isaacgym import gymapi
from isaacgym import gymutil
import torch.nn.functional as F

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

def class_to_dict(obj) -> dict:
    if not  hasattr(obj,"__dict__"):
        return obj
    result = {}
    for key in dir(obj):
        if key.startswith("_"):
            continue
        element = []
        val = getattr(obj, key)
        if isinstance(val, list):
            for item in val:
                element.append(class_to_dict(item))
        else:
            element = class_to_dict(val)
        result[key] = element
    return result

def update_class_from_dict(obj, dict):
    for key, val in dict.items():
        attr = getattr(obj, key, None)
        if isinstance(attr, type):
            update_class_from_dict(attr, val)
        else:
            setattr(obj, key, val)
    return

def set_seed(seed):
    if seed == -1:
        seed = np.random.randint(0, 10000)
    print("Setting seed: {}".format(seed))
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def parse_sim_params(args, cfg):
    # code from Isaac Gym Preview 2
    # initialize sim params
    sim_params = gymapi.SimParams()

    # set some values from args
    if args.physics_engine == gymapi.SIM_FLEX:
        if args.device != "cpu":
            print("WARNING: Using Flex with GPU instead of PHYSX!")
    elif args.physics_engine == gymapi.SIM_PHYSX:
        sim_params.physx.use_gpu = args.use_gpu
        sim_params.physx.num_subscenes = args.subscenes
    sim_params.use_gpu_pipeline = args.use_gpu_pipeline

    # if sim options are provided in cfg, parse them and update/override above:
    if "sim" in cfg:
        gymutil.parse_sim_config(cfg["sim"], sim_params)

    # Override num_threads if passed on the command line
    if args.physics_engine == gymapi.SIM_PHYSX and args.num_threads > 0:
        sim_params.physx.num_threads = args.num_threads

    return sim_params

def get_load_path(root, load_run=-1, checkpoint=-1):
    try:
        runs = os.listdir(root)
        #TODO sort by date to handle change of month
        runs.sort()
        if 'exported' in runs: runs.remove('exported')
        last_run = os.path.join(root, runs[-1])
    except:
        raise ValueError("No runs in this directory: " + root)
    if load_run==-1:
        load_run = last_run
    else:
        load_run = os.path.join(root, load_run)

    if checkpoint==-1:
        models = [file for file in os.listdir(load_run) if 'model' in file]
        models.sort(key=lambda m: '{0:0>15}'.format(m))
        model = models[-1]
    else:
        model = "model_{}.pt".format(checkpoint) 

    load_path = os.path.join(load_run, model)
    return load_path

def update_cfg_from_args(env_cfg, cfg_train, args):
    # seed
    if env_cfg is not None:
        # num envs
        if args.num_envs is not None:
            env_cfg.env.num_envs = args.num_envs
        if args.seed is not None:
            env_cfg.seed = args.seed
        if args.use_camera:
            env_cfg.perception.use_camera=True
    if cfg_train is not None:
        if args.seed is not None:
            cfg_train.seed = args.seed
        # alg runner parameters
        if args.max_iterations is not None:
            cfg_train.runner.max_iterations = args.max_iterations
        if args.resume:
            cfg_train.runner.resume = args.resume
        if args.experiment_name is not None:
            cfg_train.runner.experiment_name = args.experiment_name
        if args.run_name is not None:
            cfg_train.runner.run_name = args.run_name
        if args.load_run is not None:
            cfg_train.runner.load_run = args.load_run
        if args.checkpoint is not None:
            cfg_train.runner.checkpoint = args.checkpoint
        if args.use_camera:
            cfg_train.if_depth=True

    return env_cfg, cfg_train

def get_args():
    custom_parameters = [
        {"name": "--task", "type": str, "default": "aliengo", "help": "Resume training or start testing from a checkpoint. Overrides config file if provided."},
        {"name": "--resume", "action": "store_true", "default": False,  "help": "Resume training from a checkpoint"},
        {"name": "--experiment_name", "type": str,  "help": "Name of the experiment to run or load. Overrides config file if provided."},
        {"name": "--run_name", "type": str,  "help": "Name of the run. Overrides config file if provided."},
        {"name": "--load_run", "type": str,  "help": "Name of the run to load when resume=True. If -1: will load the last run. Overrides config file if provided."},
        {"name": "--checkpoint", "type": int,  "help": "Saved model checkpoint number. If -1: will load the last checkpoint. Overrides config file if provided."},
        {"name": "--rl_model", "type": str,  "help": "Saved model checkpoint number. If -1: will load the last checkpoint. Overrides config file if provided."},
        {"name": "--use_camera", "action": "store_true", "default": False,  "help": "Phase 2 of training"},
        {"name": "--headless", "action": "store_true", "default": False, "help": "Force display off at all times"},
        {"name": "--horovod", "action": "store_true", "default": False, "help": "Use horovod for multi-gpu training"},
        {"name": "--rl_device", "type": str, "default": "cuda:0", "help": 'Device used by the RL algorithm, (cpu, gpu, cuda:0, cuda:1 etc..)'},
        {"name": "--num_envs", "type": int, "help": "Number of environments to create. Overrides config file if provided."},
        {"name": "--seed", "type": int, "help": "Random seed. Overrides config file if provided."},
        {"name": "--max_iterations", "type": int, "help": "Maximum number of training iterations. Overrides config file if provided."},
    ]
    # parse arguments
    args = gymutil.parse_arguments(
        description="RL Policy",
        custom_parameters=custom_parameters)

    # name allignment
    # args.sim_device_id = args.compute_device_id
    args.sim_device = args.rl_device
    # print(args.resume)
    # if args.sim_device=='cuda':
    #     args.sim_device += f":{args.sim_device_id}"
    return args

def export_policy_as_jit(actor_critic, path):
    if hasattr(actor_critic, 'estimator'):
        # assumes LSTM: TODO add GRU
        exporter = PolicyExporterHIM(actor_critic)
        exporter.export(path)
    elif hasattr(actor_critic, 'predictor'):
        # assumes Plan
        exporter = PolicyExporterPlan(actor_critic)
        exporter.export(path)
    else: 
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'policy_1.pt')
        model = copy.deepcopy(actor_critic.actor).to('cpu')
        traced_script_module = torch.jit.script(model)
        traced_script_module.save(path)

# class PolicyExporterLSTM(torch.nn.Module):
#     def __init__(self, actor_critic):
#         super().__init__()
#         self.actor = copy.deepcopy(actor_critic.actor)
#         self.is_recurrent = actor_critic.is_recurrent
#         self.memory = copy.deepcopy(actor_critic.memory.rnn)
#         self.memory.cpu()
#         self.hidden_encoder = copy.deepcopy(actor_critic.hidden_encoder)
#         self.register_buffer(f'hidden_state', torch.zeros(self.memory.num_layers, 1, self.memory.hidden_size))
#         self.register_buffer(f'cell_state', torch.zeros(self.memory.num_layers, 1, self.memory.hidden_size))

#     def forward(self, x):
#         out, (h, c) = self.memory(x.unsqueeze(0), (self.hidden_state, self.cell_state))
#         self.hidden_state[:] = h
#         self.cell_state[:] = c
#         latent = self.hidden_encoder(out.squeeze(0))
#         return self.actor(torch.cat((x, latent), dim=1))

#     @torch.jit.export
#     def reset_memory(self):
#         self.hidden_state[:] = 0.
#         self.cell_state[:] = 0.

#     def export(self, path):
#         os.makedirs(path, exist_ok=True)
#         path = os.path.join(path, 'policy_lstm.pt')
#         self.to('cpu')
#         traced_script_module = torch.jit.script(self)
#         traced_script_module.save(path)

class PolicyExporterHIM(torch.nn.Module):
    def __init__(self, actor_critic):
        super().__init__()
        self.actor = copy.deepcopy(actor_critic.actor)
        self.estimator = copy.deepcopy(actor_critic.estimator.encoder)

    def forward(self, obs_history):
        # obs_history = obs_history + torch.randn_like(obs_history) * 0.1
        parts = self.estimator(obs_history)[:, 0:19]
        vel, z = parts[..., :3], parts[..., 3:]
        z = F.normalize(z, dim=-1, p=2.0)
        # # Add noise to the state
        # vel = vel + torch.randn_like(vel) * 0.5
        # z = z + torch.randn_like(z) * 0.5
        return self.actor(torch.cat((obs_history[:, 0:45], vel, z), dim=1))

    def export(self, path):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'policy.pt')
        self.to('cpu')
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)
    
from rsl_rl.modules import PlanningActorCritic

class PolicyExporterPlan(torch.nn.Module):
    def __init__(self, actor_critic: PlanningActorCritic):
        super().__init__()
        self.actor = copy.deepcopy(actor_critic.actor)
        self.predictor_d = copy.deepcopy(actor_critic.predictor.predictor_d)
        self.predictor_pi = copy.deepcopy(actor_critic.predictor.predictor_pi)
        self.predictor_v = copy.deepcopy(actor_critic.predictor.predictor_v)

        self.num_one_step_obs = actor_critic.num_one_step_obs
        self.state_dim = actor_critic.predictor.state_dim
        self.hist_size = actor_critic.predictor.hist_size
        self.horizon = actor_critic.predictor.horizon

    def predictor_dynamics(self, obs_hist):
        x = obs_hist[..., :self.state_dim] # Current state
        u = self.predictor_pi(x)
        return self.predictor_d(torch.cat((x, u), dim=-1))
    
    def rollout_prediction(self, obs_hist):
        # Make predictions for H steps
        output = []

        # Obs history = [current_state, history]
        obs_hist_t = obs_hist
        for _ in range(self.horizon):
            # Next velocity prediction
            v_t = self.predictor_v(obs_hist_t)
            # v_t[:,0] = obs_hist_t[:,0]/2    
            # v_t[:,1] = obs_hist_t[:,1]/2    
            # v_t[:,2] = obs_hist_t[:,2]*4    

            # Next state prediction
            x_tp1 = self.predictor_dynamics(obs_hist_t)

            # Concatenate the new output to the input
            output.append(torch.cat((x_tp1, v_t), dim=-1))
            # output.append(v_t)

            # Add x_tp1 to the history and remove the oldest observation which is the last one
            obs_hist_t = torch.cat((x_tp1, obs_hist_t[..., :(self.hist_size-1)*self.state_dim]), dim=-1)

        # Create ndim same as obs_hist
        output = torch.stack(output, dim=1).reshape(obs_hist.shape[0], -1)
        return output.detach()

    def forward(self, obs_history):
        future = self.rollout_prediction(obs_history)
        actions_mean = self.actor(torch.cat((obs_history[:,:self.num_one_step_obs], future), dim=-1))
        return actions_mean

    def export(self, path):
        self.export_gpu(path)
        self.export_cpu(path)

    def export_cpu(self, path):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'policy_model_cpu.pt')
        self.to('cpu')
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)
    
    def export_gpu(self, path):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'policy_model_cuda.pt')
        self.cuda()
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)

# from rsl_rl.modules import PlanPrivActorCritic
import jax
import jax.numpy as jnp
# import flax.linen as fnn
# from rsl_rl.utils.jax_utils import j2t, t2j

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
    def __init__(self, actor_critic: PlanningActorCritic, is_latent=False):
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
    def plan(self, rng, prev_mean, obs, true_cmd):
        """
            Plan for the next action
            TODO: MPC State, iCEM
        """
        # return self.mpc(rng, prev_mean, obs)
        return self.mpc_cmd_opt(rng, prev_mean, obs, true_cmd)
        # return self.mpc_vel(rng, obs)
        # return self.pi(obs[..., :self.state_dim]), prev_mean

    def state_to_dof_pos(self, state):
        scale_dof_pos = 1.0
        default_dof_pos = jnp.array(
            [0.1, # FL Hip
            0.8, # FL Thigh
            -1.5, # FL Calf

            -0.1, # FR Hip
            0.8, # FR Thigh
            -1.5, # FR Calf

            0.1, # RL Hip
            1, # RL Thigh
            -1.5, # RL Calf

            -0.1, # RR Hip
            1, # RR Thigh
            -1.5] # RR Calf

        )
        scaled_perturb = state[..., 9:9+12]
        dof_pos = (scaled_perturb / scale_dof_pos) + default_dof_pos
        return dof_pos

    def go1_reward_barrier(self, dof_pos: jax.Array):
        ###### Barrier function reward ######
        ## Hard coded for the Go1 robot
        A = 0.00004
        # A = 10
        B = 8
        # B = 30
        reduction_factor = 1.0
        l = reduction_factor * jnp.array(
            [-0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696],
            )
        h = reduction_factor * jnp.array(
            [0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916],
            )

        bf = A * (1 - (jnp.exp(B * (dof_pos - h)) + jnp.exp(B * (l - dof_pos))))

        rew_bf = jnp.sum(bf, axis=-1)
        return rew_bf # Shape: (batch_size,)

    def go1_constraints(self, dof_pos: jax.Array, ang_vel_xy):
        ###### Barrier function constraint ######
        ## Hard coded for the Go1 robot
        A = 0.00004
        B = 1
        reduction_factor = 0.99
        l = reduction_factor * jnp.array(
            [-0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696],
            )
        h = reduction_factor * jnp.array(
            [0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916],
            )

        # Log barrier function
        bf = A * (jnp.exp(B * (dof_pos - h)) + jnp.exp(B * (l - dof_pos)))

        cons_bf = jnp.sum(bf, axis=-1) + 10 * jnp.sum(ang_vel_xy**2, axis=-1) + jnp.sum(dof_pos**2, axis=-1)
        return cons_bf # Shape: (batch_size,)

    @functools.partial(jax.vmap, in_axes=(None, None, 0, 0))
    def mpc(self, rng, prev_mean, obs_hist):
        """
            Plan for the next action using MPPI in action space
        """
        z0 = obs_hist[:self.state_dim] # Current state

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
                act_k += jax.random.normal(rng_pi, act_k.shape) * 0.05
                z_kp1 = self.dynamics(jnp.concatenate([z_k, act_k], axis=-1))
                # z_kp1 += jax.random.normal(rng_pi, z_kp1.shape) * 0.5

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
        # mean = prev_mean.copy()
        # std_dev = actor_trajs.std(axis=0) # (horizon, nu)
        std_dev = jnp.ones_like(actor_mean) * 1 # (horizon, nu)

        def rew_k_fn(k: int, z_k: jax.Array, act_k: jax.Array):
            r_k = self.reward(jnp.concatenate([z_k, act_k], axis=-1))
            r_k += self.go1_reward_barrier(self.state_to_dof_pos(z_k)) # Barrier function reward
            reward_k = jnp.where((k == self.horizon - 1),
                self.value(z_k),
                r_k)

            # # Constraints
            cons_k = self.go1_constraints(self.state_to_dof_pos(z_k))
            reward_k -= cons_k
            
            # Actor Regularization
            reward_k -= 10.0 * jnp.sum((act_k - actor_mean[k])**2)

            return (self.gamma**k) * reward_k

        def total_reward(u_sample):
            total_reward = 0.
            z_k = z0
            for k in range(0, self.horizon):
                z_k = self.dynamics(jnp.concatenate([z_k, u_sample[k]], axis=-1))
                total_reward += rew_k_fn(k, z_k, u_sample[k])
            return total_reward

        # action_samples = jnp.zeros((num_pi_traj + M, self.horizon, self.act_dim))
        # action_samples = action_samples.at[:num_pi_traj].set(actor_trajs)

        action_samples = jnp.empty((1 + num_pi_traj + M, self.horizon, self.act_dim))
        action_samples = action_samples.at[0:1].set(jnp.expand_dims(prev_mean, axis=0))
        action_samples = action_samples.at[1:num_pi_traj+1].set(actor_trajs)

        for _ in range(N):
            rng, rng_i = jax.random.split(rng)

            samples = jax.random.normal(rng_i, (M, self.horizon, self.act_dim)) * std_dev + mean
            # samples = jnp.clip(samples, -1, 1)

            action_samples = action_samples.at[1+num_pi_traj:].set(samples)
            # action_samples = action_samples.at[num_pi_traj:].set(samples)

            # Evaluate cost of the samples using vmap
            returns = jax.vmap(total_reward)(action_samples) # (M + Pi + 1, 1)

            # Select the top K% samples according to the returns
            elite_idxs = jnp.argsort(returns.squeeze(axis=-1), 
                            axis=-1)[-K:] # (K,)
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
            _std_dev = jnp.clip(_std_dev, 0.005, 2.)

            # Fit a Gaussian to the elite set with momentum
            mean = (1 - smooth) * mean + smooth * _mean
            std_dev = (1 - smooth) * std_dev + smooth * _std_dev

        mpc_dist = distrax.MultivariateNormalDiag(loc=mean[0], scale_diag=std_dev[0])
        actions = mpc_dist.sample(seed=rng)

        return actions, mean

    @functools.partial(jax.vmap, in_axes=(None, None, 0, 0, 0))
    def mpc_cmd_opt(self, rng, prev_mean, obs_hist, true_cmd):
        """
            Plan for the next action using MPPI in action space
            Cmd opt
        """
        z0 = obs_hist[:self.state_dim] # Current state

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
                act_k += jax.random.normal(rng_pi, act_k.shape) * 0.05

                z_kp1 = self.dynamics(jnp.concatenate([z_k, act_k], axis=-1))
                # z_kp1 += jax.random.normal(rng_pi, z_kp1.shape) * 0.5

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
        # mean = prev_mean.copy()

        # mean_cmd = z0[:3].copy() # Prev cmd
        mean_cmd = true_cmd.copy() # Prev cmd

        std_dev = jnp.ones_like(actor_mean) * 1 # (horizon, nu)

        std_dev_cmd = jnp.ones_like(mean_cmd) * true_cmd

        weight_cmd = jnp.array([0.8, 0.1, 0.5])
        prev_cmd = z0[:3].copy() # Prev cmd

        def rew_k_fn(k: int, z_k: jax.Array, act_k: jax.Array):
            r_k = self.reward(jnp.concatenate([z_k, act_k], axis=-1))
            r_k += self.go1_reward_barrier(self.state_to_dof_pos(z_k)) # Barrier function reward
            reward_k = jnp.where((k == self.horizon - 1),
                self.value(z_k),
                r_k)

            # Constraints
            cons_k = self.go1_constraints(self.state_to_dof_pos(z_k), z_k[..., 3:5])
            reward_k -= cons_k
            
            # Actor Regularization
            reward_k -= 1.0 * jnp.sum((act_k - actor_mean[k])**2)

            return (self.gamma**k) * reward_k

        def total_reward(u_sample, cmd):
            total_reward = 0.

            z_k = z0.at[:3].set(cmd)

            for k in range(0, self.horizon):
                z_k = self.dynamics(jnp.concatenate([z_k, u_sample[k]], axis=-1))
                total_reward += rew_k_fn(k, z_k, u_sample[k])

            # Add regularization for the command
            total_reward -= jnp.sum(weight_cmd * (cmd - true_cmd)**2)

            # total_reward -= 0.01 * jnp.sum(weight_cmd * (cmd - prev_cmd)**2)

            total_reward -= 0.25 * jnp.sum(weight_cmd * (cmd)**2)

            return total_reward

        action_samples = jnp.empty((1 + num_pi_traj + M, self.horizon, self.act_dim))
        action_samples = action_samples.at[0:1].set(jnp.expand_dims(prev_mean, axis=0))
        action_samples = action_samples.at[1:num_pi_traj+1].set(actor_trajs)

        cmd_samples = jnp.empty((1 + num_pi_traj + M, 3))
        cmd_samples = cmd_samples.at[0:1].set(jnp.expand_dims(z0[:3], axis=0))
        cmd_samples = cmd_samples.at[1:num_pi_traj+1].set(
            jnp.repeat(
                jnp.expand_dims(z0[:3], axis=0), 
                num_pi_traj, axis=0))


        for _ in range(N):
            rng, rng_i = jax.random.split(rng)

            samples = jax.random.normal(rng_i, (M, self.horizon, self.act_dim)) * std_dev + mean
            action_samples = action_samples.at[1+num_pi_traj:].set(samples)

            rng_i, rng_cmd = jax.random.split(rng_i)
            samples_cmd = jax.random.normal(rng_cmd, (M, 3)) * std_dev_cmd + mean_cmd
            samples_cmd = jnp.clip(samples_cmd, -true_cmd, true_cmd)
            cmd_samples = cmd_samples.at[1+num_pi_traj:].set(samples_cmd)
            

            # Evaluate cost of the samples using vmap
            returns = jax.vmap(total_reward, in_axes=(0, 0))(action_samples, cmd_samples) # (M + Pi + 1, 1)

            # Select the top K% samples according to the returns
            elite_idxs = jnp.argsort(returns.squeeze(axis=-1), 
                            axis=-1)[-K:] # (K,)
            
            elite_set = action_samples[elite_idxs] # (K, horizon, nu)
            elite_set_cmd = cmd_samples[elite_idxs] # (K, 3)

            # MPPI step
            elite_returns = returns[elite_idxs] # (K, 1) # type: ignore
            
            max_ret = jnp.max(elite_returns)
            score = jnp.exp((elite_returns - max_ret) * temp)
            score = score / jnp.sum(score)
            score_expand = jnp.expand_dims(score, axis=-1) # (K, 1, 1)

            # (horizon, nu)
            _mean = jnp.sum(score_expand * elite_set, axis=0) / (score_expand.sum(axis=0) + 1e-6)
            _mean_cmd = jnp.sum(score * elite_set_cmd, axis=0) / (score.sum(axis=0) + 1e-6)

            _std_dev = jnp.sqrt(
                jnp.sum(score_expand * (elite_set - _mean)**2, axis=0) / (score_expand.sum(axis=0) + 1e-6)
            )
            _std_dev_cmd = jnp.sqrt(
                jnp.sum(score * (elite_set_cmd - _mean_cmd)**2, axis=0) / (score.sum(axis=0) + 1e-6)
            )
            _std_dev = jnp.clip(_std_dev, 0.005, 2.)
            _std_dev_cmd = jnp.clip(_std_dev_cmd, 0.005, 2.)


            # Fit a Gaussian to the elite set with momentum
            mean = (1 - smooth) * mean + smooth * _mean
            std_dev = (1 - smooth) * std_dev + smooth * _std_dev

            mean_cmd = (1 - smooth) * mean_cmd + smooth * _mean_cmd
            std_dev_cmd = (1 - smooth) * std_dev_cmd + smooth * _std_dev_cmd


        mpc_dist = distrax.MultivariateNormalDiag(loc=mean[0], scale_diag=std_dev[0])
        mpc_dist_cmd = distrax.MultivariateNormalDiag(loc=mean_cmd, scale_diag=std_dev_cmd)

        actions = mpc_dist.sample(seed=rng)
        cmd = mpc_dist_cmd.sample(seed=rng)

        return jnp.concatenate([cmd, actions], axis=-1), mean


    # @functools.partial(jax.vmap, in_axes=(None, None, 0))
    # def mpc_vel(self, rng, obs_hist):
    #     """
    #         Plan for the next action using MPPI in action space
    #     """
    #     z0 = obs_hist[:self.state_dim] # Current state

    #     N = 6 # Number of iterations
    #     K = 30 # Number of elite samples
    #     M = 100 # samples per iteration
    #     smooth = 0.99 # Smoothing factor
    #     temp = 0.5 # Temperature for weighting the rewards
    #     num_pi_traj = 10 # Number of initial trajectories

    #     def warm_start_mpc(rng_warm):
    #         # Warm start the mpc using policy rollouts
    #         # Remember mpc will optimize on actions!
    #         warm_start = []

    #         # Create num_pi_traj number of initial z0
    #         z_k = jnp.repeat(jnp.expand_dims(z0, axis=0), num_pi_traj, axis=0)
    #         obs_hist_k = jnp.repeat(jnp.expand_dims(obs_hist, axis=0), num_pi_traj, axis=0)
    #         for k in range(0, self.horizon):
    #             rng_warm, rng_pi = jax.random.split(rng_warm)
    #             vel_k = self.estimator(obs_hist_k)
    #             act_k = self.pi(jnp.concatenate([z_k, vel_k], axis=-1))
    #             # act_k += jax.random.normal(rng_pi, act_k.shape) * 0.5
    #             z_kp1 = self.dynamics(jnp.concatenate([z_k, act_k], axis=-1))
    #             z_kp1 += jax.random.normal(rng_pi, z_kp1.shape) * 0.5

    #             # Add time dimension in middle
    #             warm_start.append(jnp.expand_dims(act_k, axis=1)) # type: ignore
    #             z_k = z_kp1
    #             obs_hist_k = jnp.concatenate([z_kp1, obs_hist_k[..., :(self.hist_size-1)*self.state_dim]], axis=-1)
            
    #         # Shape: (num_pi_traj, horizon, nu)
    #         warm_start = jnp.concatenate(warm_start, axis=1)

    #         return warm_start

    #     rng, rng_warm = jax.random.split(rng)
    #     # Initialize the mean and std_dev
    #     actor_trajs = warm_start_mpc(rng_warm)
    #     actor_mean = jnp.mean(actor_trajs, axis=0) # (horizon, nu)
    #     mean = actor_mean.copy()
    #     std_dev = actor_trajs.std(axis=0) # (horizon, nu)

    #     def rew_k_fn(k: int, z_k: jax.Array, act_k: jax.Array):
    #         r_k = self.reward(jnp.concatenate([z_k, act_k], axis=-1))
    #         r_k += self.go1_reward_barrier(self.state_to_dof_pos(z_k)) # Barrier function reward
    #         reward_k = jnp.where((k == self.horizon - 1),
    #             self.value(z_k),
    #             r_k)
            
    #         # Actor Regularization
    #         # reward_k -= 0.5 * jnp.sum((act_k - actor_mean[k])**2)

    #         return (self.gamma**k) * reward_k

    #     def total_reward(u_sample):
    #         total_reward = 0.
    #         z_k = z0
    #         for k in range(0, self.horizon):
    #             z_k = self.dynamics(jnp.concatenate([z_k, u_sample[k]], axis=-1))
    #             total_reward += rew_k_fn(k, z_k, u_sample[k])
    #         return total_reward

    #     action_samples = jnp.zeros((num_pi_traj + M, self.horizon, self.act_dim))
    #     action_samples = action_samples.at[:num_pi_traj].set(actor_trajs)

    #     for _ in range(N):
    #         rng, rng_i = jax.random.split(rng)

    #         samples = jax.random.normal(rng_i, (M, self.horizon, self.act_dim)) * std_dev + mean
    #         samples = jnp.clip(samples, -1, 1)
    #         action_samples = action_samples.at[num_pi_traj:].set(samples)

    #         # Evaluate cost of the samples using vmap
    #         returns = jax.vmap(total_reward)(action_samples) # (M, 1)

    #         # Select the top K% samples according to the returns
    #         elite_idxs = jnp.argsort(returns)[-K:].squeeze(axis=-1) # (K,)
    #         elite_set = action_samples[elite_idxs] # (K, horizon, nu)

    #         # MPPI step
    #         elite_returns = returns[elite_idxs] # (K, 1) # type: ignore
    #         max_ret = jnp.max(elite_returns)
    #         score = jnp.exp((elite_returns - max_ret) * temp)
    #         score = score / jnp.sum(score)
    #         score_expand = jnp.expand_dims(score, axis=-1) # (K, 1, 1)

    #         # (horizon, nu)
    #         _mean = jnp.sum(score_expand * elite_set, axis=0) / (score_expand.sum(axis=0) + 1e-6)
    #         _std_dev = jnp.sqrt(
    #             jnp.sum(score_expand * (elite_set - _mean)**2, axis=0) / (score_expand.sum(axis=0) + 1e-6)
    #         )
    #         _std_dev = jnp.clip(_std_dev, 0.005, 2)

    #         # Fit a Gaussian to the elite set with momentum
    #         mean = (1 - smooth) * mean + smooth * _mean
    #         std_dev = (1 - smooth) * std_dev + smooth * _std_dev

    #     mpc_dist = distrax.MultivariateNormalDiag(loc=mean[0], scale_diag=std_dev[0])
    #     actions = mpc_dist.sample(seed=rng)

    #     return actions


# class PolicyExporterPlanBC():
#     def __init__(self, actor_critic: PlanPrivActorCritic):
#         super().__init__()
#         self.predictor = copy.deepcopy(actor_critic.predictor.model)
#         self.predictor_params = copy.deepcopy(actor_critic.predictor.model_params)

#         self.horizon = 5 # actor_critic.predictor.horizon

#     def forward(self, obs_history):
#         raise NotImplementedError

#     def export(self, path):
#         os.makedirs(path, exist_ok=True)
#         path = os.path.join(path, 'policy.pt')
#         self.to('cpu')
#         traced_script_module = torch.jit.script(self)
#         traced_script_module.save(path)


def go1_reward_barrier(dof_pos: torch.Tensor):
    ###### Barrier function reward ######
    ## Hard coded for the Go1 robot
    A = 0.00004
    B = 8
    l = torch.tensor(
        [-0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696, -0.8028, -1.047, -2.696],
            device=dof_pos.device)
    h = torch.tensor(
        [0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916, 0.8028, 4.188, -0.916],
            device=dof_pos.device)

    bf = A * (1 - (torch.exp(B * (dof_pos - h)) + torch.exp(B * (l - dof_pos))))

    rew_bf = torch.sum(bf, dim=1)
    return rew_bf