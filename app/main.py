from fastapi import FastAPI, UploadFile, File
import PyPDF2
import io 
import chromadb
from openai import OpenAI 
import os 
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
client = OpenAI(api_key=os.getenv("OPEN_AI_KEY"))
chroma_client = chromadb.Client()
collection =  chroma_client.create_collection("documents")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    contents = await file.read()
    pdf = PyPDF2.PdfReader(io.BytesIO(contents))

    text = ""
    for page in pdf.pages:
        text += page.extract_text()

    chunks = [text[i:i+1000] for i in range(0, len(text),1000)]

    for i, chunk in enumerate(chunks):
        response = client.embeddings.create(
            input=chunk,
            model="text-embedding-3-small"
        )
        embedding = response.data[0].embedding

        collection.add(
            embeddings=[embedding],
            documents=[chunk],
            ids=[f"{file.filename}_{i}"]
        )
    
    return {"status": "uploaded","chunks":len(chunks)}

@app.post("/search")
async def search(query: str):
    # Get query embedding
    response = client.embeddings.create(
        input=query,
        model="text-embedding-3-small"
    )
    query_embedding = response.data[0].embedding
    
    # ChromaDB 0.4+ syntax
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    
    return {"results": results["documents"][0]}  

@app.get("/")
def root():
    return {"message": "Hello World"}