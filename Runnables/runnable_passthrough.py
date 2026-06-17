from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

from Runnables.runnableParallel import parallel_chain

load_dotenv("..//.env")

prompt1=PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"]
)

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
parser=StrOutputParser()

prompt2=PromptTemplate(
    template="Explain the joke- {text}",
    input_variables=["text"]
)

joke_gen_chain=RunnableSequence(prompt1, model, parser)

parallel_chain=RunnableParallel({
    "joke": RunnablePassthrough(),
    "explaination":RunnableSequence(prompt2, model, parser)
})

final_chain=RunnableSequence(joke_gen_chain, parallel_chain)

# print(final_chain)

print(final_chain.invoke({"topic":"cricket"}))