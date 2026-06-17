from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=250
)

chat_model = ChatHuggingFace(llm=llm)
result = chat_model.invoke("What is the capital of India?")
print(result.content)