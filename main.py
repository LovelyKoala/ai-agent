# ===== 1. 读取你上传的所有PDF论文 =====
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
import requests

PERSIST_DIRECTORY = "./medical_knowledge"
EMBEDDINGS_MODULE_NAME = "shibing624/text2vec-base-chinese"
load_dotenv()


def build_vector_database():
    print("🔍 正在查找你上传的PDF文件...")

    # 获取所有PDF文件
    pdf_files = [f for f in os.listdir() if f.endswith('.pdf')]

    # 如果没有PDF，报错并停止
    if len(pdf_files) == 0:
        print("❌ 错误：没有找到任何PDF文件！")
        print("请先在左侧文件夹上传你的医学论文PDF")
        # 停止运行
        raise Exception("请上传PDF后再运行")

    print(f"✅ 找到 {len(pdf_files)} 篇论文：")
    for f in pdf_files:
        print(f"   - {f}")

    # 读取所有PDF
    all_texts = []
    for pdf_file in pdf_files:
        print(f"📖 正在阅读：{pdf_file}")
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        all_texts.append(text)
        print(f"   提取了 {len(text)} 个字符")

    # 把长文本切成小段（500字一段）
    print("✂️ 正在切分文本...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = []
    for text in all_texts:
        chunks.extend(text_splitter.split_text(text))

    print(f"✅ 共切分成 {len(chunks)} 个知识片段")

    # ===== 2. 建立向量知识库 =====
    print("🧠 正在建立知识库（将文字转换成向量）...")
    print("   这一步需要几分钟，请耐心等待...")

    # 用免费的中文向量模型
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDINGS_MODULE_NAME
    )

    # 存入向量数据库
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )

    print("✅ 知识库建立完成！")
    print(f"   共存储 {len(chunks)} 个知识片段，来自 {len(pdf_files)} 篇论文")


# ===== 3. 创建AI医生 =====
# print("🤖 正在加载AI医生模型...")
# print("   第一次加载需要下载模型，约500MB，请等待...")
# 加载医疗问答模型
# qa_model = pipeline("text2text-generation",
#                     model="WangZeJun/simulated-medical-QA",
#                     max_length=300)

# ===== 3. 创建AI医生（用通义千问）=====
def call_qwen(prompt):
    # 通义千问API配置（使用临时免费测试账号）
    # 注意：这只是示例，你需要注册获取自己的API Key
    api_key = os.getenv("DASHSCOPE_API_KEY")
    print("api_key", api_key)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "qwen-turbo",
        "input": {
            "messages": [
                {
                    "role": "system",
                    "content": "你是一位专业的AI医生助手，请基于医学知识回答。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
    }

    response = requests.post(
        "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation",
        headers=headers,
        json=data
    )

    if response.status_code == 200:
        return response.json()["output"]["text"]
    else:
        return f"API调用失败：{response.text}"


def ask_doctor(message, history):
    # 1. 紧急情况检测
    emergency = ["胸痛", "呼吸困难", "无法动弹", "大出血", "昏迷", "120"]
    for word in emergency:
        if word in message:
            return "⚠️ **紧急提醒**：您描述的情况可能危及生命！请立即拨打120或前往急诊！"

    # 2. 从知识库检索相关段落
    print(f"🔎 正在检索：{message}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDINGS_MODULE_NAME
    )
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    similar_docs = vectorstore.similarity_search(message, k=3)

    # 显示检索结果（方便你验证是否用到了论文）
    print(f"找到 {len(similar_docs)} 个相关段落")

    # 组装参考资料
    context = ""
    for i, doc in enumerate(similar_docs):
        preview = doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
        print(f"   资料{i + 1}: {preview}")
        context += f"\n【参考资料{i + 1}】\n{doc.page_content}\n"

    # 3. 让AI基于知识库回答
    prompt = f"""你是一位专业的AI医生助手。请严格依据以下医学参考资料回答患者问题。

【参考资料】
{context}

【患者问题】
{message}

请用通俗易懂的语言回答，分点说明。如果参考资料不足以回答，就说"根据现有资料无法确定，建议咨询医生"。

【回答】"""

    # response = qa_model(prompt)[0]['generated_text']
    response = call_qwen(prompt)
    print("大语言模型返回：", response)

    return response + "\n\n---\n*回答基于您提供的医学文献，仅供参考，具体诊疗请咨询医生*"


def launch_doctor():
    # ===== 4. 启动网页界面 =====
    print("🚀 正在启动网页界面...")

    # 获取论文列表字符串用于显示
    pdf_files = [f for f in os.listdir() if f.endswith('.pdf')]
    paper_list = "\n".join([f"• {f}" for f in pdf_files])

    import gradio as gr
    with gr.Blocks(title="📚 论文增强版AI医生", theme=gr.themes.Default()) as demo:
        gr.Markdown(f"**基于以下 {len(pdf_files)} 篇医学文献的知识库：**\n{paper_list}")
        # 输入框在上
        input_box = gr.Textbox(label="您的症状", lines=5)
        # 输出框在下
        output_box = gr.Textbox(label="诊断建议", lines=10)
        # 提交按钮（可选）
        submit_btn = gr.Button("提交", variant="primary")
        # 点击按钮触发函数
        submit_btn.click(fn=ask_doctor, inputs=input_box, outputs=output_box)

    print("✅ 启动成功！请点击下方网址打开AI医生")
    demo.launch(share=True)


def main():
    print("Hello World")
    # 初始化系统时执行一次即可
    # build_vector_database()
    # 调试请求是否可用
    # ask_doctor("针对心外科手术的麻醉需要注意什么？", "")
    # 启动网络访问服务
    launch_doctor()


if __name__ == "__main__":
    main()
