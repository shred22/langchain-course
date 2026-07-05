from json import load

from altair import Stream
from dotenv import load_dotenv
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_openai import ChatOpenAI
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import os
from pydantic import SecretStr
from langchain_core.output_parsers import StrOutputParser
import streamlit as st

load_dotenv()

llm = ChatOpenAI(
    model_name="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=SecretStr(os.environ.get("OPENAI_API_KEY")),
)

prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessagePromptTemplate.from_template(
            "You are an expert agile coach. You will be given a topic and you will provide a detailed explanation of the topic in a clear and concise manner."
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        HumanMessagePromptTemplate.from_template("{input}"),
    ]
)

st.markdown("# Agile Coach Chatbot")
input_text = st.text_input("Enter your question for the agile coach:")

chain = prompt | llm | StrOutputParser()

store = {}


def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = StreamlitChatMessageHistory(key="chat_history")
    return store[session_id]


chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

if input_text:
    response = chain_with_history.invoke(
        {"input": input_text}, {"configurable": {"session_id": "session1"}}
    )

    st.markdown("### Agile Coach Response:")
    st.write(f"Response: {response}")
