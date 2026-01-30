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

import numpy as np
from .depth_backbones import DepthEncoder 
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from .actor_critic import get_activation

class ScanDotsMLP(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.vision_linear = nn.Sequential(
        nn.Linear(in_features=input_size, out_features=128, bias=True),
        nn.ELU(alpha=1.0),
        nn.Linear(in_features=128, out_features=64, bias=True),
        nn.ELU(alpha=1.0),
        nn.Linear(in_features=64, out_features=output_size, bias=True),
        nn.Tanh()
        )
    
    def forward(self, x):
        return self.vision_linear(x)
    
class depthGRU(nn.Module):
    def __init__(self, input_size, output_size, hidden_size=512, num_layers=1):
        super(depthGRU, self).__init__()
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x, hidden):
        out, hidden = self.gru(x, hidden)
        out = self.fc(out[:, -1, :])
        return out, hidden

# class depthEncoder(nn.Module):
#     pass

class BlackboxPredictor(nn.Module):
    def __init__(self, obs_dim, state_dim, ctrl_dim, vision_latent_size, num_scan_dots, if_depth, depth_size=None, hidden_layers=[512, 256, 128], ensemble_size=5):
        super().__init__()
        # TODO: Implement ensemble
        self.ensemble_size = ensemble_size

        # Hist size
        self.hist_size = int(obs_dim/state_dim)
        self.obs_dim = obs_dim # 6*state_dim
        self.state_dim = state_dim
        self.ctrl_dim = ctrl_dim
        self.hist_latent_size = 32

        #Vision Latent
        # self.vision_gru = nn.GRU(input_size=num_scan_dots, hidden_layers = 512, output_size=512)
        # self.vision_mlp = nn.Sequential(
        #                         nn.Linear(512, vision_latent_size),
        #                         nn.Tanh()
        #                     )
        # self.hidden = None

        ######## VISION LATENT LINEAR ########:scan_dots --> vision_latent
        self.vision_linear = nn.Sequential(
        nn.Linear(in_features=num_scan_dots, out_features=128, bias=True),
        nn.ELU(alpha=1.0),
        nn.Linear(in_features=128, out_features=64, bias=True),
        nn.ELU(alpha=1.0),
        nn.Linear(in_features=64, out_features=vision_latent_size, bias=True),
        nn.Tanh()
        )

        ######## HISTORY ENCODER ########: obs_dim --> hist_latent_size
        self.hist_encoder = nn.Sequential(
        nn.Linear(in_features=obs_dim, out_features=128, bias=True),
        nn.ELU(alpha=1.0),
        nn.Linear(in_features=128, out_features=64, bias=True),
        nn.ELU(alpha=1.0),
        nn.Linear(in_features=64, out_features=self.hist_latent_size, bias=True),
        nn.Tanh()
        )

        ######## DYNAMICS MODEL ########: state+hist+control+velocity+vision_latent --> state
        dyna_layers = []
        dyna_layers.append(nn.Linear(state_dim + self.hist_latent_size + ctrl_dim + vision_latent_size + 3, hidden_layers[0]))
        dyna_layers.append(nn.ELU())
        for l in range(len(hidden_layers)):
            if l == len(hidden_layers) - 1:
                dyna_layers.append(nn.Linear(hidden_layers[l], state_dim))
            else:
                dyna_layers.append(nn.Linear(hidden_layers[l], hidden_layers[l + 1]))
                dyna_layers.append(nn.ELU())
        self.predictor_d = nn.Sequential(*dyna_layers)

        ######## PREDICTOR POLICY ########: state+hist+velocity+vision_latent --> control
        pi_layers = []
        pi_layers.append(nn.Linear(state_dim + self.hist_latent_size+ vision_latent_size+3, hidden_layers[0]))
        # pi_layers.append(nn.Linear(state_dim + 3, hidden_layers[0])) # Add velocity to the input
        pi_layers.append(nn.ELU())
        for l in range(len(hidden_layers)):
            if l == len(hidden_layers) - 1:
                pi_layers.append(nn.Linear(hidden_layers[l], ctrl_dim))
            else:
                pi_layers.append(nn.Linear(hidden_layers[l], hidden_layers[l + 1]))
                pi_layers.append(nn.ELU())
        self.predictor_pi = nn.Sequential(*pi_layers)

        ######## PREDICTOR CRITIC ########: state + hist + velocity + vision_latent_size --> 1
        critic_layers = []
        critic_layers.append(nn.Linear(state_dim + self.hist_latent_size + 3 + vision_latent_size, hidden_layers[0]))
        critic_layers.append(nn.ELU())
        for l in range(len(hidden_layers)):
            if l == len(hidden_layers) - 1:
                critic_layers.append(nn.Linear(hidden_layers[l], 1))
            else:
                critic_layers.append(nn.Linear(hidden_layers[l], hidden_layers[l + 1]))
                critic_layers.append(nn.ELU())
        self.predictor_c = nn.Sequential(*critic_layers)

        ######## REWARD PREDICTOR ########: state+hist+control+vision_latent_size --> 1
        reward_layers = []
        reward_layers.append(nn.Linear(state_dim + self.hist_latent_size + ctrl_dim + 3 + vision_latent_size, hidden_layers[0]))
        reward_layers.append(nn.ELU())
        for l in range(len(hidden_layers)):
            if l == len(hidden_layers) - 1:
                reward_layers.append(nn.Linear(hidden_layers[l], 1))
            else:
                reward_layers.append(nn.Linear(hidden_layers[l], hidden_layers[l + 1]))
                reward_layers.append(nn.ELU())

        self.predictor_r = nn.Sequential(*reward_layers)

        ######## LINEAR VEL MODEL ########: observation --> 3
        vel_layers = []
        vel_layers.append(nn.Linear(obs_dim, hidden_layers[0]))
        vel_layers.append(nn.ELU())
        for l in range(len(hidden_layers)):
            if l == len(hidden_layers) - 1:
                vel_layers.append(nn.Linear(hidden_layers[l], 3)) # 3 for linear velocity
            else:
                vel_layers.append(nn.Linear(hidden_layers[l], hidden_layers[l + 1]))
                vel_layers.append(nn.ELU())
        self.predictor_v = nn.Sequential(*vel_layers)

        # Prediction size
        self.horizon = 1
        self.prediction_size = self.horizon * (state_dim + 3) # State + Linear velocity
        # self.prediction_size = self.horizon * (3) # State + Linear velocity
        # self.prediction_size = self.horizon * (0) # State + Linear velocity

        # Optimizer
        self.learning_rate = 1e-3
        self.max_grad_norm = 10.0
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.i = 0
    # def replace_scan_encoder(self):
    def rollout_prediction(self, obs_hist, vision_obs):
        # Make predictions for H steps
        # print(self.i)
        self.i +=1
        output = []
        # print(vision_obs.shape)
        # print(self.vision_linear)
        vision_latent = self.vision_linear(vision_obs['scan_dots'])
        hist_latent = self.hist_encoder(obs_hist)
        # Obs history = [current_state, history]
        obs_hist_t = obs_hist
        for _ in range(self.horizon):
            # history encoder
            hist_latent = self.hist_encoder(obs_hist_t)

            # Next velocity prediction
            v_t = self.predictor_v(obs_hist_t)

            # Next state prediction
            x_t = obs_hist_t[..., :self.state_dim]

            # print(vision_latent.shape)
            # print(x_t.shape)
            u_t = self.predictor_pi(torch.cat([x_t, hist_latent, v_t, vision_latent],dim=-1))
            # u_t = self.predictor_pi(torch.cat((x_t, v_t), dim=-1)) # Add velocity to the input

            x_tp1 = self.predictor_d(torch.cat((x_t, hist_latent, u_t, v_t, vision_latent), dim=-1))

            # Concatenate the new output to the input
            output.append(torch.cat((x_tp1, v_t), dim=-1))
            # output.append(v_t)

            # Add x_tp1 to the history and remove the oldest observation which is the last one
            obs_hist_t = torch.cat((x_tp1, obs_hist_t[..., :(self.hist_size-1)*self.state_dim]), dim=-1)

        # Create ndim same as obs_hist
        output = torch.stack(output, dim=1).reshape(obs_hist.shape[0], -1)
        return output.detach()
    
    def replace_vision_encoder(self): # will change
        self.teacher = self.vision_linear
        self.vision_linear = DepthEncoder(2, 100)
    
    def update(self, obs_history, obs_vision, next_priv_obs, 
               critic_value, env_reward, actor_actions, lr=None):
        if lr is not None:
            self.learning_rate = lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.learning_rate

        x_t = obs_history[..., :self.state_dim]
        vel_tp1 = next_priv_obs[:, self.state_dim:self.state_dim+3].detach()
        x_tp1 = next_priv_obs.detach()[:, 3:self.state_dim+3]

        # Predicted
        pred_vel_tp1 = self.predictor_v(obs_history)
        hist_latent = self.hist_encoder(obs_history) #
        vision_latent = self.vision_linear(obs_vision) #
        pred_u = self.predictor_pi(torch.cat([x_t, hist_latent, pred_vel_tp1, vision_latent],dim=-1))
        pred_c = self.predictor_c(torch.cat([x_t, hist_latent, pred_vel_tp1, vision_latent],dim=-1))
        pred_x_tp1 = self.predictor_d(torch.cat((x_t, hist_latent, pred_u, pred_vel_tp1, vision_latent), dim=-1))
        pred_r = self.predictor_r(torch.cat((x_t, hist_latent, pred_u, pred_vel_tp1, vision_latent), dim=-1))

        # Loss
        pi_loss = F.mse_loss(pred_u, actor_actions)
        dyna_loss = F.mse_loss(pred_x_tp1, x_tp1)
        vel_loss = F.mse_loss(pred_vel_tp1, vel_tp1)
        crit_loss = F.mse_loss(pred_c, critic_value)
        rew_loss = F.mse_loss(pred_r, env_reward)
        loss = pi_loss + dyna_loss + vel_loss + crit_loss + rew_loss
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return pi_loss.item(), dyna_loss.item(), vel_loss.item(), crit_loss.item(), rew_loss.item()
        # return pi_loss.item(), dyna_loss.item(), vel_loss.item()
        # return pi_loss, dyna_loss, vel_loss.item()
        # return pi_loss, dyna_loss, vel_loss

    def update_depth(self, obs_history, obs_vision, next_priv_obs, 
               critic_value, env_reward, actor_actions, hidden, lr=None):
        if lr is not None:
            self.learning_rate = lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.learning_rate

        # for model in [self.predictor_c, self.predictor_d, self.predictor_pi, self.predictor_r, self.predictor_r, self.predictor_v, self.hist_encoder]
        #     for param in model.parameters():
        #         param.requires_grad = False
        
        x_t = obs_history[..., :self.state_dim]
        vel_tp1 = next_priv_obs[:, self.state_dim:self.state_dim+3].detach()
        x_tp1 = next_priv_obs.detach()[:, 3:self.state_dim+3]

        # print(env_reward.shape)
        # print(obs_vision.shape)
        pred_vel_tp1 = self.predictor_v(obs_history)
        hist_latent = self.hist_encoder(obs_history)
        # vision_latent = self.vision_linear(obs_vision, hidden_state)

        if hidden is None:
            hidden = self.vision_linear.hidden

        batch_size, seq_length, x_dim, y_dim = obs_vision.shape

        cnn_out = []
        for i in range(seq_length):
            cnn_out.append(self.vision_linear.image_compression(obs_vision[:, i:i+1, :, :]))  # Apply CNN on each sequence frame (shape [batch_size, 1, x, y])
        cnn_out = torch.stack(cnn_out, dim=1)  # [batch_size, seq_length, cnn_out]

        # print("###")
        depth_latent, self.hidden = self.vision_linear.gru(cnn_out, hidden)
        vision_latent = self.vision_linear.output_mlp(depth_latent)
        vision_latent = vision_latent.flatten(0, 1)
        # print(vision_latent.shape)


        hist_latent = self.hist_encoder(obs_history)
        pred_u = self.predictor_pi(torch.cat([x_t, hist_latent, pred_vel_tp1, vision_latent],dim=-1))
        pred_c = self.predictor_c(torch.cat([x_t, hist_latent, pred_vel_tp1, vision_latent],dim=-1))
        pred_x_tp1 = self.predictor_d(torch.cat((x_t, hist_latent, pred_u, pred_vel_tp1, vision_latent), dim=-1))
        pred_r = self.predictor_r(torch.cat((x_t, hist_latent, pred_u, pred_vel_tp1, vision_latent), dim=-1))
        
        pi_loss = F.mse_loss(pred_u, actor_actions)
        dyna_loss = F.mse_loss(pred_x_tp1, x_tp1)
        vel_loss = F.mse_loss(pred_vel_tp1, vel_tp1)
        crit_loss = F.mse_loss(pred_c, critic_value)
        rew_loss = F.mse_loss(pred_r, env_reward)
        loss = pi_loss + dyna_loss + vel_loss + crit_loss + rew_loss
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return pi_loss.item(), dyna_loss.item(), vel_loss.item(), crit_loss.item(), rew_loss.item()


class PlanningActorCritic(nn.Module):
    is_recurrent = False
    def __init__(self,  num_obs,
                        num_critic_obs,
                        num_one_step_obs,
                        vision_latent_size,
                        num_scan_dots,
                        num_actions,
                        if_depth,
                        depth_size = None,
                        actor_hidden_dims=[512, 256, 128],
                        critic_hidden_dims=[512, 256, 128],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super(PlanningActorCritic, self).__init__()

        activation = get_activation(activation)
        # activation_critic = get_activation('tanh')
        activation_critic = activation

        self.history_size = int(num_obs/num_one_step_obs)
        self.num_obs = num_obs
        self.num_actions = num_actions
        self.num_one_step_obs = num_one_step_obs
        self.num_scan_dots  = num_scan_dots
        mlp_input_dim_c = num_critic_obs

        self.if_depth = if_depth
        # TODO: debug, run this with HIMestimator
        # Planning Model
        self.predictor = BlackboxPredictor(num_obs, num_one_step_obs, num_actions, vision_latent_size, num_scan_dots, if_depth, depth_size)

        # # TODO: Latent state planner
        # self.num_encoded_obs = 16
        # self.encoder = Encoder(num_obs, self.num_encoded_obs)


        self.scan_dots_encoder = ScanDotsMLP(num_scan_dots, vision_latent_size)
        # Current State + future prediction
        mlp_input_dim_a = num_one_step_obs + self.predictor.prediction_size + vision_latent_size

        # Policy: one_step_obs+[one_step_obs + vel] --> action
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
                # actor_layers.append(nn.Tanh())
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

        # Value function: critic_obs --> 1
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation_critic)
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                critic_layers.append(activation_critic)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")
        print(f'Predictor MLP: {self.predictor}')

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False
        
        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]


    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs_history, vision_obs):
        # print(self.if_depth)
        if self.if_depth:
            with torch.no_grad():
                future = self.predictor.rollout_prediction(obs_history, vision_obs['depth'])
                actor_vision_latent = self.scan_dots_encoder(vision_obs['scan_dots'])
                actor_input = torch.cat((obs_history[:,:self.num_one_step_obs], future, actor_vision_latent), dim=-1)
                mean = self.actor(actor_input)
            self.distribution = Normal(mean, mean*0. + self.std)

        else:
            with torch.no_grad():
                future = self.predictor.rollout_prediction(obs_history, vision_obs)
            actor_vision_latent = self.scan_dots_encoder(vision_obs['scan_dots'])
            # for param in self.scan_dots_encoder.parameters():
            #     print("scan dots encoder", param.data)
            actor_input = torch.cat((obs_history[:,:self.num_one_step_obs], future, actor_vision_latent), dim=-1)
            mean = self.actor(actor_input)
            self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, obs_history, vision_obs, **kwargs):
        self.update_distribution(obs_history, vision_obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, obs_history, vision_obs, observations=None):
        if self.if_depth:
            future = self.predictor.rollout_prediction(obs_history, vision_obs['depth'])
            actor_vision_latent = self.scan_dots_encoder(vision_obs['scan_dots'])
        else:
            future = self.predictor.rollout_prediction(obs_history, vision_obs)
            actor_vision_latent = self.scan_dots_encoder(vision_obs['scan_dots'])
        print(obs_history[:,:self.num_one_step_obs].shape)
        print(future.shape)
        print(actor_vision_latent.shape)


        actions_mean = self.actor(torch.cat((obs_history[:,:self.num_one_step_obs], future, actor_vision_latent), dim=-1))
        # actions_mean = self.actor(obs_history[:,:self.num_one_step_obs])
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value