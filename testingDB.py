from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# Reconnect to your vector database folder
vectorstore = Chroma(
    persist_directory="chroma_store",  # same path you used earlier
    embedding_function=embedding_model
)

# print("Total documents:", len(vectorstore.get()["ids"]))

# data = vectorstore.get()
# for i, doc_id in enumerate(data["ids"]):
#     print(f"ID: {doc_id}")
#     print(f"Text snippet: {data['documents'][i][:100]}...")
#     print(f"Metadata: {data['metadatas'][i]}")
#     print("---")

import sqlite3

conn = sqlite3.connect("chroma_store/chroma.sqlite3")
cursor = conn.cursor()

# cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
# print(cursor.fetchall())  # shows internal Chroma tables

cursor.execute("SELECT * FROM segments LIMIT 3;")
print(cursor.fetchall())
