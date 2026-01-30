## Learning-based Locomotion Control from StochLab
This repository contains learning-based locomotion control research from StochLab
<!-- ## 🔥 News
- [2024-04] Code of HIMLoco is released.
- [2024-04] We release the [paper](https://arxiv.org/abs/2404.14405) of H-Infinity Locomotion Control. Please check the :point_right: [webpage](https://junfeng-long.github.io/HINF/) :point_left: and view our demos! :sparkler:
- [2024-01] HIMLoco is accepted by ICLR 2024.
- [2023-12] We release the [paper](https://arxiv.org/abs/2312.11460) of HIMLoco. Please check the :point_right: [webpage](https://junfeng-long.github.io/HIMLoco/) :point_left: and view our demos! :sparkler: -->



<!-- ## 📚 Getting Started -->

### Installation

We test our codes under the following environment:

- Ubuntu 20.04
- NVIDIA Driver: 525.147.05
- CUDA 12.0
- Python 3.7.16
- PyTorch 1.10.0+cu113
- Isaac Gym: Preview 4

1. Create an environment and install PyTorch:

  - `conda create -n himloco python=3.7.16`
  - `conda activate himloco`
  - `pip3 install torch==1.10.0+cu113 torchvision==0.11.1+cu113 torchaudio==0.10.0+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html`

2. Install Isaac Gym:
  - Download and install Isaac Gym Preview 4 from https://developer.nvidia.com/isaac-gym
  - `cd isaacgym/python && pip install -e .`

3. Clone this repository.

  - `git clone https://github.com/OpenRobotLab/HIMLoco.git`
  - `cd HIMLoco`


4. Install HIMLoco.
  - `cd rsl_rl && pip install -e .`
  - `cd ../legged_gym && pip install -e .`

**Note:** Please use legged_gym and rsl_rl provided in this repo, we have modefications on these repos.

### Usage

1. Train a policy in phase 1:

  - `cd legged_gym/legged_gym/scripts`
  - `python train.py task=go1`
  
2. Train policy in phase 2:

  - `cd legged_gym/legged_gym/scripts`
  - `python train.py --task=go1 --resume --use_camera --load_run='path/to/phase1/policy'`

   
   `--use_camera` makes environment return vision observations as {'scan_dots':tensor, 'depth':tensor}. Otherwise {'scan_dots':tensor, 'depth':None} if `use_camera` not passed and perception.use_camera=False in config

   `--use_camera` triggers `if_depth=True` in runner. `if_depth=True` replaces `learn_scan` function with `learn_depth` function in runner. `learn_depth` trains only depth buffer. If it is desired to re-train entire dreamer again, replace `learn_depth` function with `learn_depth_dreamer` in dreamer

3. Play latest policy:
  - `cd legged_gym/legged_gym/scripts`
  - `python play.py task=go1`

  Add `--use_camera` to if phase 2 policy

  `play_dreamer_policy.py` plays dreamer's cloned policy"


<!-- ## 🔗 Citation

If you find our work helpful, please cite:

```bibtex
@inproceedings{long2023him,
  title={Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response},
  author={Long, Junfeng and Wang, ZiRui and Li, Quanyi and Cao, Liu and Gao, Jiawei and Pang, Jiangmiao},
  booktitle={The Twelfth International Conference on Learning Representations},
  year={2024}
}

@misc{long2024hinf,
  title={Learning H-Infinity Locomotion Control}, 
  author={Junfeng Long and Wenye Yu and Quanyi Li and Zirui Wang and Dahua Lin and Jiangmiao Pang},
  year={2024},
  eprint={2404.14405},
  archivePrefix={arXiv},
}
``` -->

<!-- ## 📄 License
<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/80x15.png" /></a>
<br />
This work is under the <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License</a>. -->


## TODO
- \[x\] Make vision_buff a dictionary instead of list
-\[ \] Keep depth encoder as None in phase 1, to make load_state_dict more modular
- \[ \] Give position and cmd to depth GRU similar to Agarwal et al.
- \[ \] Remove scandots from actor policy
- \[ \] Contrastive Learning on GRU output
- \[ \] Combined phase training

## Acknowledgements
- [legged_gym](https://github.com/leggedrobotics/legged_gym): Our codebase is built upon legged_gym.
- [him_loco]:
- [pip_loco]:
