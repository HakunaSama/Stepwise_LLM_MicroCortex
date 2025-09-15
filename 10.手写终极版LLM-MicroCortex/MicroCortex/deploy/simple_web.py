import streamlit as st
from openai import OpenAI
import time

# 基础配置：修改为你的服务地址、Key 和模型 ID
API_URL = "http://127.0.0.1:8998/v1"
API_KEY = "ollama"
MODEL_ID = "microcortex"

# 初始化客户端
client = OpenAI(api_key=API_KEY, base_url=API_URL)

# 页面配置
st.set_page_config(
    page_title="MicroCortex 聊天助手",
    page_icon="🤖",
    layout="centered"
)

# 自定义样式
st.markdown("""
<style>
/* 整体背景和布局 */
.stApp {
    background-color: #f7f8fa;
}

/* 标题样式 */
.main-header {
    text-align: center;
    padding: 1rem 0;
    margin-bottom: 2rem;
}

/* 聊天容器 */
.chat-container {
    background: white;
    border-radius: 10px;
    padding: 20px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    margin-bottom: 20px;
    max-height: 500px;
    overflow-y: auto;
}

/* 消息气泡 */
.message-row {
    display: flex;
    margin: 10px 0;
}

.message-row.user {
    justify-content: flex-end;
}

.message-row.assistant {
    justify-content: flex-start;
}

.message-bubble {
    max-width: 70%;
    padding: 12px 18px;
    border-radius: 18px;
    word-wrap: break-word;
}

.user-bubble {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    margin-left: auto;
}

.assistant-bubble {
    background: #f1f3f5;
    color: #333;
    margin-right: auto;
}

/* 输入区域样式 */
.stTextInput > div > div > input {
    border-radius: 25px;
    padding: 12px 20px;
    border: 2px solid #e9ecef;
    font-size: 16px;
    transition: border-color 0.3s;
}

.stTextInput > div > div > input:focus {
    border-color: #667eea;
    outline: none;
}

/* 发送按钮样式 */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 25px;
    padding: 10px 24px;
    font-weight: 600;
    transition: transform 0.2s;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
}

/* 滚动条样式 */
.chat-container::-webkit-scrollbar {
    width: 6px;
}

.chat-container::-webkit-scrollbar-thumb {
    background-color: #dee2e6;
    border-radius: 3px;
}

.chat-container::-webkit-scrollbar-thumb:hover {
    background-color: #adb5bd;
}
</style>
""", unsafe_allow_html=True)

# 标题
st.markdown('<h1 class="main-header">🤖 MicroCortex 聊天助手</h1>', unsafe_allow_html=True)

# 初始化会话状态
if "messages" not in st.session_state:
    st.session_state.messages = []

if "input_key" not in st.session_state:
    st.session_state.input_key = 0

# 聊天容器
chat_container = st.container()

# 显示聊天历史
with chat_container:
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)

    for message in st.session_state.messages:
        role = message["role"]
        content = message["content"]

        if role == "user":
            st.markdown(f'''
                <div class="message-row user">
                    <div class="message-bubble user-bubble">
                        {content}
                    </div>
                </div>
            ''', unsafe_allow_html=True)
        else:
            st.markdown(f'''
                <div class="message-row assistant">
                    <div class="message-bubble assistant-bubble">
                        {content}
                    </div>
                </div>
            ''', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# 输入区域
st.markdown("---")
col1, col2 = st.columns([5, 1])

with col1:
    # 使用 form 来实现回车发送
    with st.form(key=f"chat_form_{st.session_state.input_key}", clear_on_submit=True):
        user_input = st.text_input(
            "输入消息",
            placeholder="输入你的消息，按回车发送...",
            label_visibility="collapsed"
        )
        submit = st.form_submit_button("发送", use_container_width=True)

# 处理发送逻辑
if submit and user_input:
    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": user_input})

    # 创建一个占位符来显示加载状态
    with st.spinner("思考中..."):
        try:
            # 调用模型
            response = client.chat.completions.create(
                model=MODEL_ID,
                messages=st.session_state.messages,
                temperature=0.7,
                max_tokens=2000
            )

            assistant_reply = response.choices[0].message.content

            # 添加助手回复
            st.session_state.messages.append({"role": "assistant", "content": assistant_reply})

        except Exception as e:
            error_message = f"抱歉，出现了错误：{str(e)}"
            st.session_state.messages.append({"role": "assistant", "content": error_message})

    # 更新 input_key 以重置表单
    st.session_state.input_key += 1

    # 重新运行以更新界面
    st.rerun()

# 添加清除对话按钮
if st.session_state.messages:
    if st.button("🗑️ 清除对话", help="清除所有聊天记录"):
        st.session_state.messages = []
        st.session_state.input_key += 1
        st.rerun()

# 页脚
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #6c757d; font-size: 14px;">Powered by MicroCortex</p>',
    unsafe_allow_html=True
)