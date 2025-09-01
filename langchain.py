from dotenv import load_dotenv,find_dotenv
load_dotenv(find_dotenv())

import os
gemini_key=os.getenv("GEMINI_API_KEY")
print("Gemini key is loaded",gemini_key is not None)

import google.generativeai as genai

genai.configure(api_key=gemini_key)
model=genai.GenerativeModel("gemini-1.5-flash")
response=model.generate_content("Write a short story about space travel in one line.")
print(response.text)

from langchain.schema import (
    AIMessage,
    HumanMessage,
    SystemMessage
)
from langchain_google_genai import ChatGoogleGenerativeAI
chat=ChatGoogleGenerativeAI(model="gemini-1.5-flash",temperature=0.3,google_api_key=gemini_key)
message=[
    SystemMessage(content="You are an expert data scientist."),
    HumanMessage(content="Write a python script that trains a neural network on simulated data.")
]
response=chat.invoke(message)
print(response.content)

from langchain import PromptTemplate
llm=genai.GenerativeModel("gemini-1.5-flash")
template="""
You are an expert data scientist with an expertise in building deep learning models.
Explain the concept of {concept} in a couple of lines
"""
prompt=PromptTemplate(
    input_variables=["concept"],
    template=template,
)

prompt
final_prompt = prompt.format(concept="regularization")
llm.generate_content(final_prompt)
from langchain.chains import LLMChain
chain=LLMChain(llm=chat,prompt=prompt)
print(chain.invoke("autoencoder"))
second_prompt=PromptTemplate(
    input_variable=["ml_concept"],
    template="Turn the concept description of {ml_concept} and explain it to me like I'm five",
)
chain_two=LLMChain(llm=chat,prompt=second_prompt)
from langchain.chains import SimpleSequentialChain
overall_chain=SimpleSequentialChain(chains=[chain,chain_two],verbose=True)
explanation=overall_chain.run("autoencoder")
print(explanation)
from langchain.text_splitter import RecursiveCharacterTextSplitter
text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=0,
)
texts=text_splitter.create_documents([explanation])

texts[0].page_content
from sentence_transformers import SentenceTransformer
embeder = SentenceTransformer("all-MiniLM-L6-v2")  
query_result=embeder.encode(texts[0].page_content)
query_result

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "langchain-quickstart"

# Convert list[Document] -> list[str]
texts_only = [doc.page_content for doc in texts]

# Build vectorstore using HuggingFace embeddings
vectorstore = PineconeVectorStore.from_texts(
    texts=texts_only,       # ✅ must be strings, not Documents
    embedding=embedder,     # HuggingFaceEmbeddings instance
    index_name=index_name
)
query="what is megical about an auto encoder"
result=vectorstore.similarity_search(query)
result

from langchain_experimental.tools import PythonREPLTool
from langchain.agents import initialize_agent, AgentType

tools = [PythonREPLTool()]
agent = initialize_agent(
    tools=tools,
    llm=chat,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

response = agent.run("Calculate the square root of 625 using Python.")
print(response)