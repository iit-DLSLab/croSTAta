# How to:
## Create
- Follow [ManiSkill](https://github.com/haosulab/ManiSkill/tree/main/scripts/data_generation) scripts to either download or generate trajectories
- Move the files `trajectory.h5` and `trajectory.json` (ideally) in `./data/<task-name>/<data-tag>`
- Execute the conversion script: `python convert_maniskill_to_lerobot.py --input-dir <task-name>/<data-tag> --output-dir trajectories_converted --env-id <task-name> --fps 20 --replay-with-obs --obs-mode state+rgb --clip-actions --target-control-mode pd_joint_delta_pos`
- (opt upload on hf)

```
from huggingface_hub import HfApi

api = HfApi()
api.create_repo(repo_id="<hf_user>/<hf_repo>", repo_type="dataset")
api.upload_folder(folder_path="trajectories_converted", repo_id="<hf_user>/<hf_repo>", repo_type="dataset")
api.create_tag(repo_id="<hf_user>/<hf_repo>", tag="v2.0", repo_type="dataset")
```

## Visualize
HF Trajectories can be visualized with the [LeRobot visualizer](https://huggingface.co/spaces/johnMinelli/visualize_dataset).

## Use
To use the newly generated data modify the file `./configs/agents/Lerobot/<task-name>/lerobot_<agent>_<policy>_cfg.yaml` that you want, writing the field `env_cfg` accordingly to the lerobot dataset `meta/info.json`
