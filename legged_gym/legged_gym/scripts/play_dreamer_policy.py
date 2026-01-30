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

from legged_gym import LEGGED_GYM_ROOT_DIR
import os
# Tell XLA to use Triton GEMM, this improves steps/sec by ~30% on some GPUs
xla_flags = os.environ.get('XLA_FLAGS', '')
xla_flags += ' --xla_gpu_triton_gemm_any=True'
# xla_flags += ' --xla_gpu_force_compilation_parallelism=1'
os.environ['XLA_FLAGS'] = xla_flags

# Mem fraction
# os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.2'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
# os.environ['CUDA_VISIBLE_DEVICES']="1"
# os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger

import numpy as np
import torch
import pickle
import torch.nn.functional as F


import time

# Metrics:
# 1. # of successful trials on stairs + distance covered + Contact forces (bangs)
# 2. velocity tracking errors (RMS) on Flat + Slope + Rough terrain
# 3. Dyna Model thinks vs what it does

# Ablations:
# 1. Internal models comparison HIMLoco vs TDMPC (Planning) vs Ours (Latent) vs Ours (Full State) vs Ours (Planning) 
# 2. Effect of Horizon

# Gait Improvements (Hardware):
# [x] Walking height increase
# [x] Train with more noise
# [ ] Freq of inference / Repeat action in hardware with LCM at 200Hz
# [ ] CBF in reward (also in planning)

# Future Idea
# [ ] Diffusion gives full state trajectory, and Inverse Dynamics LNN gives control
# # # - Can somehow does latent state planning and diffuser gives full state trajectory


def play(args, x_vel=1.0, y_vel=0.0, yaw_vel=0.0):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # # override some parameters for testing
    # # env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)
    # env_cfg.terrain.num_rows = 3
    # env_cfg.terrain.num_cols = 1
    # env_cfg.terrain.curriculum = True
    # env_cfg.terrain.max_init_terrain_level = 9
    # env_cfg.noise.add_noise = True #False
    # env_cfg.domain_rand.randomize_friction = False
    # env_cfg.domain_rand.push_robots = False
    # env_cfg.domain_rand.disturbance = False
    # env_cfg.domain_rand.randomize_payload_mass = False
    # env_cfg.commands.heading_command = False
    # # env_cfg.terrain.terrain_proportions = [0,0,1,0,0]
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]

    env_cfg.terrain.terrain_proportions = [0.0, 0.0, 0.5, 0.5, .0]
    # env_cfg.terrain.curriculum = False
    # env_cfg.terrain.selected = True
    terrain_name = 'plane'
    if terrain_name == 'plane':
        env_cfg.terrain.terrain_kwargs = {'type':'terrain_utils.sloped_terrain','slope':0.0}
    elif terrain_name == 'stair':
        env_cfg.terrain.terrain_kwargs = {'type':'terrain_utils.pyramid_stairs_terrain','step_width': 0.30,'step_height':-0.15, 'platform_size':3.0}
    elif terrain_name == 'slope':
        env_cfg.terrain.terrain_kwargs = {'type':'terrain_utils.pyramid_sloped_terrain', 'slope': 0.1, 'platform_size':3.}


    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    env.commands[:, 0] = x_vel
    env.commands[:, 1] = y_vel
    env.commands[:, 2] = yaw_vel

    obs, vision_obs = env.get_observations()
    # priv_obs = env.get_privileged_observations()
                      
    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)
    # policy_priv = ppo_runner.get_priv_policy(device=env.device)
    
    dreamer_policy = ppo_runner.alg.actor_critic.predictor.predictor_pi
    dreamer_vision_encoder = ppo_runner.alg.actor_critic.predictor.vision_linear
    dreamer_hist_encoder = ppo_runner.alg.actor_critic.predictor.hist_encoder  
    dreamer_vel_predictor = ppo_runner.alg.actor_critic.predictor.predictor_v  
    # teacher = ppo_runner.alg.actor_critic.predictor.teacher


    for i in range(10*int(env.max_episode_length)):
        env.commands[:, 0] = x_vel
        env.commands[:, 1] = y_vel
        env.commands[:, 2] = yaw_vel
        # print(vision_obs[1].shape)
        # teacher_latent = teacher(vision_obs['scan_dots'])
        vision_latent = dreamer_vision_encoder(vision_obs['depth'])
        # for i>0:
        # print("TEACHER LATENT", teacher_latent)
        print("STUDENT LATENT", vision_latent)
        # print("TEACHER NORM", torch.norm(teacher_latent, p=2))
        # print("STUDENT NORM", torch.norm(vision_latent, p=2))
        # print("MSE", torch.mean((teacher_latent - vision_latent) ** 2))
        # print("COSINE SIMILARITY", F.cosine_similarity(teacher_latent, vision_latent, dim=1)) # Similarity along rows

        print("######################")
        # print_teacher_late
        hist_latent = dreamer_hist_encoder(obs)
        hist_latent = dreamer_hist_encoder(obs)
        v_t = dreamer_vel_predictor(obs)
        x_t = obs[..., :45]
        u_t = dreamer_policy(torch.cat([x_t, hist_latent, v_t, vision_latent],dim=-1))
        obs, vision_obs, priv_obs, rews, dones, infos, _, _ = env.step(u_t.detach())
        # vision_obs[1] = vision_obs[1].unsqueeze(1)
        # vision_obs = vision_obs['scan_dots], visio       

if __name__ == '__main__':
    EXPORT_POLICY = False
    RECORD_FRAMES = False
    print('MAKE FOLDER IF RECORDING!')
    MOVE_CAMERA = False
    FOLLOW_ROBOT = True #True
    args = get_args()
    play(args, x_vel=1.0, y_vel=0.0, yaw_vel=0.0)
