# 对应cmd
# lerobot-train \
#   --dataset.repo_id=${HF_USER}/so101_test \
#   --policy.type=act \
#   --output_dir=outputs/train/act_so101_test \
#   --job_name=act_so101_test \
#   --policy.device=cuda \
#   --wandb.enable=true \
#   --policy.repo_id=${HF_USER}/my_policy

# 	--policy.type=act 此操作将从configuration_act.py(src/lerobot/policies/act/configuration_act.py)加载配置。
# 特别需要注意的是，act策略会自动适配您数据集中已保存的机器人（例如笔记本电脑和手机）的电机状态数量、电机动作指令以及摄像头配置。