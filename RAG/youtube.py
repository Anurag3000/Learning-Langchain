from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda

from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv("..\\.env")

## Step 1a - Indexing (Document Ingestion)

video_id = "Gfr50f6ZBvo" # only the ID, not full URL
ytt_api = YouTubeTranscriptApi()
try:
    # If you don’t care which language, this returns the “best” one
    fetched_transcript = ytt_api.fetch(video_id=video_id, languages=["en"])

    # Flatten it to plain text
    transcript = " ".join(snippet.text for snippet in fetched_transcript)
    # for snippet in transcript_list:
    #     print(snippet.text)
    # print(fetched_transcript.to_raw_data())

except TranscriptsDisabled:
    print("No captions available for this video.")


## Step 1b - Indexing (Text Splitting)

splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks=splitter.create_documents([transcript])

# print(chunks[100])

## Step 1c & 1d - Indexing (Embedding Generation and Storing in Vector Store)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector_store=FAISS.from_documents(chunks, embeddings)

# print(vector_store.index_to_docstore_id)
# print(vector_store.get_by_ids(['2436bdb8-3f5f-49c6-8915-0c654c888700']))


## Step 2 - Retrieval

retriever=vector_store.as_retriever(search_type="similarity", search_kwargs={"k":4})
# print("RETRIEVER: ")
# print(retriever)
# print(retriever.invoke('What is deepmind'))


## Step 3 - Augmentation

llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
prompt=PromptTemplate(
    template="""
    You are a helpful assistant. Answer ONLY from the provided transcript.
    If the context is insufficient, just say say you dont know.
    {context}
    Question:{question}
    """,
    input_variables=['context', 'question']
)

question          = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs    = retriever.invoke(question)
# print(" ")
# print("RETRIEVED DOCS:")
# print(retrieved_docs)

context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
final_prompt = prompt.invoke({"context": context_text, "question": question})


## Step 4 - Generation

answer = llm.invoke(final_prompt)
# print(answer.content)


## Building a Chain

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})


parser = StrOutputParser()
main_chain = parallel_chain | prompt | llm | parser
print(main_chain.invoke('Can you summarize the video'))
