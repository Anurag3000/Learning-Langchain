from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')
# result=model.invoke('What is the capital of India')
# print(result.content)


st.header('Reaserach Tool')
user_input=st.text_input("Enter your prompt")

if st.button("Summarize"):
    result=model.invoke(user_input)
    st.write(result.content)