
## 导出当前环境

conda env export > environment.yml

## 复现本地环境
conda create -n myenv python=3.12

conda activate myenv

conda env create -f environment.yml

## 获取API key

在阿里平台申请apikey
https://bailian.console.aliyun.com/cn-beijing/?tab=model#/api-key

在项目路径下创建 .env 文件，内容为 DASHSCOPE_API_KEY=申请的apikey