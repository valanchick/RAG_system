from clearml import Task, Logger
import config
from engine import RAGPipeline 
import streamlit as st

st.set_page_config(page_title="RAG chat bot")
st.title("Chat")

@st.cache_resource
def load_ragpipeline():
    rag = RAGPipeline()
    return rag 

@st.cache_resource
def init_clearml():
    try:
        task = Task.init(
            project_name="RAG_project",
            task_name="Chat_session_v1",
            tags=["dev", "docker"],
            reuse_last_task_id=False
        )
        task.connect(config.GEN_PARAMS)
        task.connect({"model_id": config.MODEL_ID})
        return task
    except Exception as e:
        print(f"ClearML init failed: {e}")
        return None

task = init_clearml()
rag = load_ragpipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Задайте вопрос по документам"):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.spinner("Думаю..."):
        response = rag.get_answer(prompt)
        st.chat_message("assistant").markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

        try:
            if task:
                Logger.current_logger().report_text(f"User: {prompt}\nBot: {response}", print_console=False)
        except Exception as e:
            print(f"Logger error: {e}")