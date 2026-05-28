from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from rag import index_document, query as rag_query
import shutil
import os

app = FastAPI()

class QueryRequest(BaseModel):
    question: str
    push_force: float = None
    distance: float = None
    duct_diameter: float = None



@app.post("/index")
def index(file: UploadFile = File(...)):
    temp_path = f"/tmp/{file.filename}"
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    index_document(temp_path)
    os.remove(temp_path)
    return {"status": "indexed", "file": file.filename}

@app.post("/query")
def ask(req: QueryRequest):
    answer = rag_query(
        req.question,
        push_force=req.push_force,
        distance=req.distance,
        duct_diameter=req.duct_diameter
    )
    return {"answer": answer}

