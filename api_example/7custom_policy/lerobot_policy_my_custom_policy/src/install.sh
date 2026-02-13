# 06 安装自定义的策略包
cd lerobot_policy_my_custom_policy
pip install -e .

# Or install from PyPI if published
pip install lerobot_policy_my_custom_policy

# 08 测试自定义策略 安装完过后就会自动和lerobot的训练和评估工具自动集成
# 09 训练
lerobot-train \
    --policy.type my_custom_policy \
    --env.type pusht \
    --steps 200000