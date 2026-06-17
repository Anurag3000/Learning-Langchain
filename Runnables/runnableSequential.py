from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence

load_dotenv("..\\.env")

prompt1=PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=['topic']
)

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')

parser=StrOutputParser()

prompt2=PromptTemplate(
    template="explain the following joke - {text}",
    input_variables=['text']
)

chain=RunnableSequence(prompt1, model, parser, prompt2, model, parser)
print(chain.invoke({"topic":"AI"}))