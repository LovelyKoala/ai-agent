

## 1.复现本地环境
conda create -n myenv python=3.12

conda activate myenv

conda env create -f environment.yml

## 2.获取自己的API key

在阿里平台申请apikey
https://bailian.console.aliyun.com/cn-beijing/?tab=model#/api-key

在项目路径下创建 .env 文件，内容为：DASHSCOPE_API_KEY=申请的apikey

## 3.上传pdf文档

将需要向量化的pdf文件放到项目本地文件夹下，执行一遍build_vector_database()方法，后续使用时不用再执行此方法

若需要添加或更新文档内容，重新再执行一遍build_vector_database()方法
