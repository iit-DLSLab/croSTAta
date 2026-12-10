# State Transition Attention for Temporally-Aware Policy Learning in Robotic Manipulation

This repository contains the implementation code for **State Transition Attention for Temporally-Aware Policy Learning in Robotic Manipulation**. The paper introduces a novel State Transition Sttention mechanism designed to improve robotic manipulation tasks by better capturing temporal dependencies and state transitions in sequential data.

<div align="center">
  <img src="docs/banner.png" alt="CroSTAta Banner" width="600">
</div>


## Structure
### Source code outline
```
<src>
│
├───algos/ : source algorithms class
├───common/ : shared utilities and environments
│   ├───datasets/ : dataset handling and processing
│   └───envs/ : environment wrappers and utilities
├───configs/ : agent-and-environment-specific algorithm configurations
│   └───agents/ : Lerobot (training) and Maniskill (inference) configurations
├───data/ : utils for training datasets
├───docs/ : documentation files
├──(save/ : model checkpoints)
├──(wandb/ : experiment tracking logs)
├───train.py : offline training script
└───predict.py : evaluation and inference script
```

## Installation
```
git clone git@github.com:iit-DLSLab/croSTAta.git
cd croSTAta/
pip install -r requirements.txt
```

## Data

| Task Name | Dataset |
|-----------|---------|
| StackCube-v1 | [ManiSkill_StackCube-v1_recovery](https://huggingface.co/datasets/johnMinelli/ManiSkill_StackCube-v1_recovery) |
| PegInsertionSide-v1 | [ManiSkill_PegInsertionSide-v1_recovery](https://huggingface.co/datasets/johnMinelli/ManiSkill_PegInsertionSide-v1_recovery) |
| TwoRobotStackCube-v1 | [ManiSkill_TwoRobotStackCube-v1_recovery](https://huggingface.co/datasets/johnMinelli/ManiSkill_TwoRobotStackCube-v1_recovery) |
| UnitreeG1TransportBox-v1 | [ManiSkill_UnitreeG1TransportBox-v1_recovery](https://huggingface.co/datasets/johnMinelli/ManiSkill_UnitreeG1TransportBox-v1_recovery) |


## Training
```
train.py --task <env name e.g. PegInsertionSide-v1> --envsim maniskill --num_envs 1 --val_episodes 100 --agent Maniskill/<cfg_file e.g. maniskill_sl_inference_cfg> --device cuda --sim_device cuda (--wandb) (--resume --checkpoint save/<model_name>.zip --wandb_run <id>)
```

## Evaluation
```
predict.py --task PegInsertionSide-v1 --envsim maniskill --num_envs 1 --val_episodes 100 --agent Maniskill/<cfg_file> --device cuda --sim_device cuda --resume --checkpoint save/<model_name>
```
Note: `sl_agent` inference uses by default the policy's method `predict_batch` (batch prediction). This has been used for official evaluation of method and baselines. For efficient inference use the policy's method `predict` (prediction with cache). Results from the two implementation may slightly differ.

## Checkpoints
We provide baseline and method checkpoints for all tasks at [this link](https://huggingface.co/johnMinelli/CroSTAta_evaluation_checkpoints/tree/main).

## Cite

```bibtex
@article{
minelli2026state,
title={State Transition Attention for Temporally-Aware Policy Learning in Robotic Manipulation},
author={Giovanni Minelli and Giulio Turrisi and Lorenzo Amatucci and Victor Barasuol and Claudio Semini},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=TW6LI34rOs},
}
```
