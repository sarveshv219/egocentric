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

import time
import os
from collections import deque
import statistics

from torch.utils.tensorboard import SummaryWriter
import torch

from rsl_rl.algorithms import PlanPPO
from rsl_rl.modules import PlanningActorCritic
from rsl_rl.env import VecEnv


class PlanOnPolicyRunner:

    def __init__(self,
                 env: VecEnv,
                 train_cfg,
                 log_dir=None,
                 device='cpu'):

        self.cfg=train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        # self.depth_size = train_cfg["depth_size"]
        self.depth_size = [1, 1, 58, 87]
        self.if_depth = train_cfg["if_depth"]
        self.learn = self.learn_depth_dreamer if self.if_depth else self.learn_scan
        ## learn_depth_dreamer re-trains entire dreamer again, learn_depth only trains the new encoder
        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs 
        else:
            num_critic_obs = self.env.num_obs
        self.num_actor_obs = self.env.num_obs
        self.num_critic_obs = num_critic_obs
        actor_critic_class = eval(self.cfg["policy_class_name"]) # PlanningActorCritic
        actor_critic: PlanningActorCritic = actor_critic_class( self.env.num_obs,
                                                        num_critic_obs,
                                                        self.env.num_one_step_obs,
                                                        self.env.vision_latent,
                                                        self.env.num_scan_dots,
                                                        self.env.num_actions,self.if_depth,
                                                        **self.policy_cfg).to(self.device)
        alg_class = eval(self.cfg["algorithm_class_name"]) # PlanPPO
        self.alg: PlanPPO = alg_class(actor_critic, device=self.device, **self.alg_cfg)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.num_steps_encoder = 50 #train encoder for these many steps

        # init storage and model
        # if if_depth:
        #     self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [self.env.num_obs], [self.env.depth_size],[self.env.num_privileged_obs], [self.env.num_actions])
        # else:    
        self.alg.init_storage(self.env.num_envs, self.num_steps_per_env, [self.env.num_obs], [self.env.num_scan_dots], [self.depth_size],[self.env.num_privileged_obs], [self.env.num_actions])

        
        # Log
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        _, _ = self.env.reset()

        # Color print warning
        print("\033[93mWarning: Using Barrier Reward Shaping Of Go1 (compute_reward).\033[0m")

    def learn_scan(self, num_learning_iterations, init_at_random_ep_len=False):
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
        obs, vision_obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.alg.actor_critic.train() # switch to train mode (for dropout for example)

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):

                    actions = self.alg.act(obs, vision_obs, critic_obs, False)
                    obs, vision_obs, privileged_obs, rewards, dones, infos, termination_ids, termination_privileged_obs = self.env.step(actions) # type: ignore
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs, vision_obs['scan_dots'], critic_obs, rewards, dones = obs.to(self.device),vision_obs['scan_dots'].to(self.device), critic_obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                    termination_ids = termination_ids.to(self.device)
                    termination_privileged_obs = termination_privileged_obs.to(self.device)

                    next_critic_obs = critic_obs.clone().detach()
                    next_critic_obs[termination_ids] = termination_privileged_obs.clone().detach()

                    barrier_rewards = self.env.compute_barrier_reward() # type: ignore
                    self.alg.process_env_step(rewards, barrier_rewards, dones, infos, next_critic_obs)

                    # self.alg.process_env_step(rewards, dones, infos, next_critic_obs)
                
                    if self.log_dir is not None:
                        # Book keeping
                        if 'episode' in infos:
                            ep_infos.append(infos['episode'])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop
                self.alg.compute_returns(critic_obs)
                
            mean_value_loss, mean_surrogate_loss, mean_pred_pi_loss, mean_pred_dyna_loss, mean_pred_vel_loss, mean_pred_r_loss, mean_pred_val_loss = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it))) # type: ignore
            ep_infos.clear()
        
        self.current_learning_iteration += num_learning_iterations
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration))) # type: ignore

    def learn_depth(self, num_learning_iterations, init_at_random_ep_len=False):
        # self.alg.actor_critic.predictor.update_vision_encoder() #expected that old parameters are loaded, replace scan encoder with depth encoder here.
        # what if continue training in phase 2?

        self.alg.actor_critic.predictor.vision_linear.to(self.device)
        # print(self.alg.actor_critic) 
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
        obs, vision_obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        # print(vision_obs[1].shape)
        teacher = self.alg.actor_critic.predictor.teacher     
        self.alg.actor_critic.predictor.vision_linear.train() # switch to train mode (for dropout for example)
        obs, vision_obs['scan_dots'], vision_obs['depth'], critic_obs = obs.to(self.device), vision_obs['scan_dots'].to(self.device), vision_obs['depth'].to(self.device), critic_obs.to(self.device)

        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            hidden = self.alg.actor_critic.predictor.vision_linear.hidden
            start = time.time()
            teacher_outputs = []
            returns = []
            depth = None
            # print("teacher storage size", teacher_outputs.shape)
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, vision_obs, critic_obs, if_depth=True)
                    obs, vision_obs, critic_obs, rewards, dones, _, _, _ = self.env.step(actions)
                    # returns.append(rewards)
                    # print(rewards)
                    # print(returns)
                    obs, vision_obs['scan_dots'], vision_obs['depth'],critic_obs = obs.to(self.device), vision_obs['scan_dots'].to(self.device), vision_obs['depth'].to(self.device),critic_obs.to(self.device)
                    encoded_scan_dots = teacher(vision_obs['scan_dots'].to(self.device))
                    depth = vision_obs['depth'] if depth is None else torch.cat((depth, vision_obs['depth']), dim=1)
                    teacher_outputs.append(encoded_scan_dots)
                    # print(rewards)
                    cur_reward_sum += rewards
                    cur_episode_length += 1
                    new_ids = (dones > 0).nonzero(as_tuple=False)
                    rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                    lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                    cur_reward_sum[new_ids] = 0
                    cur_episode_length[new_ids] = 0

            teacher_outputs = torch.stack(teacher_outputs, dim=1)  # This will create shape (4096, 4, 32)
            teacher_outputs = teacher_outputs.clone()
            depth = depth.clone()
            # print(depth.shape)
            # print(type(rew[0]))
            # returns = torch.stack(returns)
            # print(returns.shape)

            # print(teacher_outputs)
            if hidden is not None:
                # print(hidden.shape)
                hidden = hidden.clone()
            loss = self.alg.actor_critic.predictor.vision_linear.update(depth, teacher_outputs, hidden)

            # print(rew[0].shape)
            # print("#########")
            # print("ITERATION",it+1)
            # print("MEAN RETURNS", returns.mean()) #should have been mean sum (return)
            # print("Loss", loss)
            # print("#########")

            self.log_depth(locals())
            # print(rewbuffer)
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it))) # type: ignore

        self.current_learning_iteration += num_learning_iterations
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration))) # type: ignore

    def learn_depth_dreamer(self, num_learning_iterations, init_at_random_ep_len=False):
            # self.alg.actor_critic.predictor.update_vision_encoder()
            # what if continue training in phase 2?
            self.alg.actor_critic.predictor.vision_linear.to(self.device)
            # print(self.alg.actor_critic) 
            # initialize writer
            if self.log_dir is not None and self.writer is None:
                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            if init_at_random_ep_len:
                self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
            obs, vision_obs = self.env.get_observations()
            privileged_obs = self.env.get_privileged_observations()
            critic_obs = privileged_obs if privileged_obs is not None else obs
            obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
            # print(vision_obs[1].shape)
            teacher = self.alg.actor_critic.predictor.teacher     
            self.alg.actor_critic.predictor.vision_linear.train() # switch to train mode (for dropout for example)
            obs, vision_obs['scan_dots'], vision_obs['depth'], critic_obs = obs.to(self.device), vision_obs['scan_dots'].to(self.device), vision_obs['depth'].to(self.device), critic_obs.to(self.device)

            rewbuffer = deque(maxlen=100)
            lenbuffer = deque(maxlen=100)
            cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

            tot_iter = self.current_learning_iteration + num_learning_iterations
            for it in range(0, self.num_steps_encoder):
                # print(it)
                hidden = self.alg.actor_critic.predictor.vision_linear.hidden
                start = time.time()
                teacher_outputs = []
                returns = []
                depth = None
                for i in range(self.num_steps_per_env):
                    # print(i)
                    actions = self.alg.actor_critic.act(obs, vision_obs).detach()
                    obs, vision_obs, critic_obs, rewards, dones, _, _, _ = self.env.step(actions)
                    returns.append(rewards)
                    obs, vision_obs['scan_dots'], vision_obs['depth'],critic_obs = obs.to(self.device), vision_obs['scan_dots'].to(self.device), vision_obs['depth'].to(self.device),critic_obs.to(self.device)
                    encoded_scan_dots = teacher(vision_obs['scan_dots'].to(self.device))
                    depth = vision_obs['depth'] if depth is None else torch.cat((depth, vision_obs['depth']), dim=1)
                    # print(teacher_outputs)
                    teacher_outputs.append(encoded_scan_dots)
                    cur_reward_sum += rewards
                    cur_episode_length += 1
                    new_ids = (dones > 0).nonzero(as_tuple=False)
                    rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().detach().numpy().tolist())
                    lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().detach().numpy().tolist())
                    cur_reward_sum[new_ids] = 0
                    cur_episode_length[new_ids] = 0
                teacher_outputs = torch.stack(teacher_outputs, dim=1)  # This will create shape (4096, 4, 32)
                teacher_outputs = teacher_outputs.clone().detach()
                depth = depth.clone().detach()
                if hidden is not None:
                    hidden = hidden.clone().detach()
                loss = self.alg.actor_critic.predictor.vision_linear.update(depth, teacher_outputs, hidden)
                self.log_depth(locals())



            ep_infos = []
            rewbuffer = deque(maxlen=100)
            lenbuffer = deque(maxlen=100)
            cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)


            for it in range(self.num_steps_encoder-self.num_steps_encoder, tot_iter):
                start = time.time()
                hidden = self.alg.actor_critic.predictor.vision_linear.hidden
                with torch.inference_mode():
                    for i in range(self.num_steps_per_env):
                        print(self.num_steps_per_env)
                        print("step", i)
                        actions = self.alg.act(obs, vision_obs, critic_obs, False)
                        obs, vision_obs, privileged_obs, rewards, dones, infos, termination_ids, termination_privileged_obs = self.env.step(actions) # type: ignore
                        critic_obs = privileged_obs if privileged_obs is not None else obs
                        obs, vision_obs['scan_dots'],vision_obs['depth'], critic_obs, rewards, dones = obs.to(self.device),vision_obs['scan_dots'].to(self.device),vision_obs['depth'].to(self.device), critic_obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                        termination_ids = termination_ids.to(self.device)
                        termination_privileged_obs = termination_privileged_obs.to(self.device)
                        next_critic_obs = critic_obs.clone().detach()
                        next_critic_obs[termination_ids] = termination_privileged_obs.clone().detach()
                        barrier_rewards = self.env.compute_barrier_reward() # type: ignore
                        self.alg.process_env_step(rewards, barrier_rewards, dones, infos, next_critic_obs)

                        if 'episode' in infos:
                            ep_infos.append(infos['episode'])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                    self.alg.compute_returns(critic_obs)

                stop = time.time()
                collection_time = stop - start
                
                # Learning step
                start = stop

                if hidden is not None:
                    hidden = hidden.clone().detach()
                self.alg.update_depth_dreamer(hidden)
                stop = time.time()
                learn_time = stop - start
                self.log_depth(locals())

                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it))) # type: ignore

            self.current_learning_iteration += num_learning_iterations
            self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration))) # type: ignore

    def log(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']

        ep_string = f''
        if locs['ep_infos']:
            for key in locs['ep_infos'][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs['ep_infos']:
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar('Episode/' + key, value, locs['it'])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        mean_std = self.alg.actor_critic.std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))

        self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
        self.writer.add_scalar('Loss/surrogate', locs['mean_surrogate_loss'], locs['it'])
    

        self.writer.add_scalar('Loss/Pred Pi Loss', locs['mean_pred_pi_loss'], locs['it'])
        self.writer.add_scalar('Loss/Pred Dyna Loss', locs['mean_pred_dyna_loss'], locs['it'])
        self.writer.add_scalar('Loss/Pred Vel Loss', locs['mean_pred_vel_loss'], locs['it'])
        self.writer.add_scalar('Loss/Pred Rew Loss', locs['mean_pred_r_loss'], locs['it'])
        self.writer.add_scalar('Loss/Pred Val Loss', locs['mean_pred_val_loss'], locs['it'])

        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])
        if len(locs['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)

        str = f" \033[1m Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} \033[0m "

        if len(locs['rewbuffer']) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""

                          f"""{'Pred Pi loss:':>{pad}} {locs['mean_pred_pi_loss']:.4f}\n"""
                          f"""{'Pred Dyna loss:':>{pad}} {locs['mean_pred_dyna_loss']:.4f}\n"""
                          f"""{'Pred Vel loss:':>{pad}} {locs['mean_pred_vel_loss']:.4f}\n"""
                          f"""{'Pred Rew loss:':>{pad}} {locs['mean_pred_r_loss']:.4f}\n"""
                          f"""{'Pred Val loss:':>{pad}} {locs['mean_pred_val_loss']:.4f}\n"""

                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")
        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""

                          f"""{'Pred Pi loss:':>{pad}} {locs['mean_pred_pi_loss']:.4f}\n"""
                          f"""{'Pred Dyna loss:':>{pad}} {locs['mean_pred_dyna_loss']:.4f}\n"""
                          f"""{'Pred Vel loss:':>{pad}} {locs['mean_pred_vel_loss']:.4f}\n"""
                          f"""{'Pred Rew loss:':>{pad}} {locs['mean_pred_r_loss']:.4f}\n"""
                          f"""{'Pred Val loss:':>{pad}} {locs['mean_pred_val_loss']:.4f}\n"""

                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n""")
                        #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
                        #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")

        log_string += ep_string
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               locs['num_learning_iterations'] - locs['it']):.1f}s\n""")
        print(log_string)

    def log_depth(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        str = f" \033[1m Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} \033[0m "
        # print(locs["rewbuffer"])
        if len(locs['rewbuffer']) > 0:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                        #   f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                        #     'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                        #   f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                        #   f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""

                        #   f"""{'Pred Pi loss:':>{pad}} {locs['mean_pred_pi_loss']:.4f}\n"""
                        #   f"""{'Pred Dyna loss:':>{pad}} {locs['mean_pred_dyna_loss']:.4f}\n"""
                        #   f"""{'Pred Vel loss:':>{pad}} {locs['mean_pred_vel_loss']:.4f}\n"""
                        #   f"""{'Pred Rew loss:':>{pad}} {locs['mean_pred_r_loss']:.4f}\n"""
                        #   f"""{'Pred Val loss:':>{pad}} {locs['mean_pred_val_loss']:.4f}\n"""

                        #   f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                        f"""{'Depth Encoder Loss:':>{pad}} {locs['loss']:.2f}\n"""

                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n""")
            print(log_string)

        
    def save(self, path, infos=None):
        torch.save({
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'predictor_optimizer_state_dict': self.alg.actor_critic.predictor.optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
            }, path)

    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path)
        
        # TODO: make a new depth encoder, keep it as None in phase 1 to avoid following ladder
        if self.if_depth:
            if 'predictor.teacher.0.weight' in loaded_dict['model_state_dict']:
                self.alg.actor_critic.predictor.replace_vision_encoder()
                self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])
            else:
                self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])
                self.alg.actor_critic.predictor.replace_vision_encoder()
        else:
            self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])

        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
            self.alg.actor_critic.predictor.optimizer.load_state_dict(loaded_dict['predictor_optimizer_state_dict'])
        self.current_learning_iteration = loaded_dict['iter']
        return loaded_dict['infos']

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
    
