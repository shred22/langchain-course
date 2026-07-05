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


def setup_llm():
    return ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0.7,
        openai_api_key=SecretStr(os.environ.get("OPENAI_API_KEY")),
    )


def get_prompt():
    return ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(
                "You are an expert fitness coach. You will be given a topic and you will provide a detailed explanation of the topic in a clear and concise manner."
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            HumanMessagePromptTemplate.from_template("{input}"),
        ]
    )


store = {}


def get_Session_history(session_id):
    if session_id not in store:
        store[session_id] = StreamlitChatMessageHistory(key="chat_history")
    return store[session_id]


def __main__():
    llm = setup_llm()
    prompt = get_prompt()

    st.markdown("# Your Personal Fitness Coach Chatbot")
    input_text = st.text_input("Enter your question for the fitness coach:")

    chain = prompt | llm | StrOutputParser()

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_Session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )
    if input_text:
        response = chain_with_history.invoke(
            {"input": input_text}, {"configurable": {"session_id": "session1"}}
        )
        st.write(response)


if __name__ == "__main__":
    __main__()
