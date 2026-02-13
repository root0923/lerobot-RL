import os
from transformers import AutoModel, AutoConfig

def download_resnet18():
    # 定义保存路径
    save_directory = r"c:\Users\Lenovo\Desktop\VLA论文\lerobot\models\resnet-18"
    model_name = "microsoft/resnet-18"
    
    print(f"开始下载 {model_name} 到本地路径: {save_directory} ...")
    
    # 确保目录存在
    os.makedirs(save_directory, exist_ok=True)
    
    try:
        # 1. 下载并保存配置文件 (config.json)
        print("正在下载 config.json ...")
        config = AutoConfig.from_pretrained(model_name)
        config.save_pretrained(save_directory)
        
        # 2. 下载并保存模型权重 (pytorch_model.bin 或 model.safetensors)
        print("正在下载模型权重 ...")
        model = AutoModel.from_pretrained(model_name)
        model.save_pretrained(save_directory)
        
        print("下载完成！")
        print(f"所有文件已保存在: {save_directory}")
        print("现在你可以在代码中将 model_name 设置为这个路径了。")
        
    except Exception as e:
        print(f"下载失败: {e}")
        print("请检查网络连接，或者尝试手动从 https://huggingface.co/microsoft/resnet-18/tree/main 下载 config.json 和 pytorch_model.bin 到上述目录。")

if __name__ == "__main__":
    download_resnet18()
