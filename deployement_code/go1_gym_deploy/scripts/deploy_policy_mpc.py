import glob
import pickle as pkl
import lcm
import isaacgym
import dill as dill_pkl
import sys
from  torch2jax import t2j , j2t
from mpc_model import JaxMPC
import time
sys.path.append(sys.path[0] + '/../..')
from go1_gym_deploy.utils.deployment_runner import DeploymentRunner
from go1_gym_deploy.envs.lcm_agent import LCMAgent
from go1_gym_deploy.utils.cheetah_state_estimator import StateEstimator
from go1_gym_deploy.utils.command_profile import *
import torch 
# import torch.nn.functional as F
import pathlib

lc = lcm.LCM("udpm://239.255.76.67:7667?ttl=255")

def load_and_run_policy(label, experiment_name, max_vel=1.0, max_yaw_vel=1.0):
    # load agent


    with open("parameters_changed.pkl", 'rb') as file:
        pkl_cfg = pkl.load(file)
        print(pkl_cfg.keys())
        cfg = pkl_cfg["Cfg"]
        print(cfg.keys())


    se = StateEstimator(lc)

    control_dt = 0.016
    command_profile = RCControllerProfile(dt=control_dt, state_estimator=se, x_scale=max_vel, y_scale=-1, yaw_scale=max_yaw_vel)

    hardware_agent = LCMAgent(cfg, se, command_profile)
    se.spin()

    from go1_gym_deploy.envs.history_wrapper import HistoryWrapper
    hardware_agent = HistoryWrapper(hardware_agent)

    policy = load_policy()

    # load runner
    root = f"{pathlib.Path(__file__).parent.resolve()}/../../logs/"
    pathlib.Path(root).mkdir(parents=True, exist_ok=True)
    deployment_runner = DeploymentRunner(experiment_name=experiment_name, se=None,
                                         log_root=f"{root}/{experiment_name}")
    deployment_runner.add_control_agent(hardware_agent, "hardware_closed_loop")
    deployment_runner.add_policy(policy)
    deployment_runner.add_command_profile(command_profile)

    #if len(sys.argv) >= 2:
        #max_steps = int(sys.argv[1])
    #else:
    max_steps = 10000000
    print(f'max steps {max_steps}')

    deployment_runner.run(max_steps=max_steps, logging=True)

def load_policy():
    # body = torch.jit.load(logdir + '/checkpoints/body_latest.jit')
    # import os
    # adaptation_module = torch.jit.load(logdir + '/checkpoints/adaptation_module_latest.jit')

    torch_model = torch.load(f"policies/" + sys.argv[1] + ".pt")
    mpc = JaxMPC(torch_model)
    print("policy_cuda_"+sys.argv[1]+".pt")
    
    def policy(obs, info, rng=None):
        #action = model(obs["obs_history"].to('cpu'))
        #action  = model(obs["obs_history"].to('cuda')).to('cpu')
        # t1 = time.time()
        action, velocity  = j2t(mpc.plan(rng,t2j(obs["obs_history"].to('cuda')))),0
        # t2 = time.time()
        # print(f"Time taken for MPC: {t2-t1}")
        #velocity = velocity.to('cpu').detach().numpy()
        action = action.to('cpu')
        # i = 0
        #parts = model.estimator(obs_history)[:, 0:19]
        #vel, z = parts[..., :3], parts[..., 3:]
        #z = F.normalize(z, dim=-1, p=2.0)
        #action =  model.actor(torch.cat((obs_history[:, 0:45], vel, z), dim=1))
        #action = policy(obs["obs_history"].to('cpu'))
        # action = body.forward(torch.cat((obs["obs_history"].to('cpu'), latent), dim=-1))
        # info['latent'] = latent
        return action, velocity

    return policy


if __name__ == '__main__':
    label = "gait-conditioned-agility/pretrain-v0/train"

    experiment_name = "example_experiment"

    load_and_run_policy(label, experiment_name=experiment_name, max_vel=3.5, max_yaw_vel=5.0)
