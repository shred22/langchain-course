from click import prompt as click_prompt
from dotenv import load_dotenv
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_openai import ChatOpenAI
from langchain_core.runnables.history import RunnableWithMessageHistory
import os
from pydantic import SecretStr
from langchain_core.output_parsers import StrOutputParser
from requests import session
from system_prompts import travel_planner

store = {}


def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


def setup_llm():
    return ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0.7,
        openai_api_key=SecretStr(os.environ.get("OPENAI_API_KEY")),
    )


def get_prompt():
    return ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(travel_planner),
            MessagesPlaceholder(variable_name="history"),
            HumanMessagePromptTemplate.from_template("{input}"),
        ]
    )


def run_agent():
    llm = setup_llm()
    prompt = get_prompt()

    chain = prompt | llm | StrOutputParser()

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )

    session_id = "terminal-user"

    while True:
        user_input = input(
            "Enter your question for the travel planner (or type 'exit' to quit): "
        )
        if user_input.lower() == "exit":
            break
        response = chain_with_history.invoke(
            {"input": user_input},{"configurable": {"session_id": "session1"}}
        )
        print(f"Travel Planner: \n {response}")


if __name__ == "__main__":
    load_dotenv()
    run_agent()
