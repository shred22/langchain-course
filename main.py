from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
import os
from pydantic import SecretStr
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

speech_title_prompt = """
You are an expert speechwriter. When given a topic, write a complete speech that is:
- engaging and easy to follow
- structured with an opening, main points, and conclusion
- tailored to the audience and tone specified
- around the requested length if provided

Title should be concise, engaging and relevant to the topic. Answer exactly with one title.

Speech Topic: {topic}
"""


speech_system_prompt = """
You are an expert speechwriter. write a complete speech that is:
- engaging and easy to follow
- structured with an opening, main points, and conclusion
- tailored to the audience and tone specified
- around the requested length if provided

Speech Title: {title}

Always begin with a strong introduction, develop 3–4 main points with examples or reasoning, and finish with a memorable closing statement.
The speech should be less than 350 words.
"""

llm = ChatOpenAI(
    model_name="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=SecretStr(os.environ.get("OPENAI_API_KEY")),
)


title_prompt_template = PromptTemplate(
    input_variables=["topic"],
    template=speech_title_prompt
)

speech_prompt_template = PromptTemplate(
    input_variables=["title"],
    template=speech_system_prompt
)

first_chain = title_prompt_template | llm | StrOutputParser()
second_chain = speech_prompt_template | llm | StrOutputParser()
final_chain = first_chain | second_chain

topic = input("Enter the topic for the speech: ")

if topic:
    result = final_chain.invoke(input={"topic": topic})
    print("\nGenerated Speech:\n")
    print(result)


def main():
    print("Hello from langchain-course!")


if __name__ == "__main__":
    main()
