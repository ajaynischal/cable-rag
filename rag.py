import os
import pdfplumber
import chromadb
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
db = chromadb.Client()
collection = db.get_or_create_collection("cable_specs")

# pdfplumber handles multi-column layouts better than pypdf
def load_pdf(path):

    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap  # step back so chunks share context at boundaries
    return chunks


def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def index_document(path):
    text = load_pdf(path)
    chunks = chunk_text(text)
    for i, chunk in enumerate(chunks):
        vector = embed(chunk)
        collection.add(
            documents=[chunk],
            embeddings=[vector],
            ids=[f"chunk_{i}"]
        )

def validate_installation(push_force, distance, duct_diameter):
    max_force = 1000 + (duct_diameter * 10)
    max_distance = 500 - (push_force * 0.1)
    
    if push_force > max_force:
        return "INVALID", f"Push force {push_force}N exceeds limit {max_force}N for {duct_diameter}mm duct"
    if distance > max_distance:
        return "HIGH_RISK", f"Distance {distance}m approaches limit {max_distance}m at {push_force}N"
    return "VALID", f"Installation within parameters: {push_force}N over {distance}m in {duct_diameter}mm duct"

def query(question, push_force=None, distance=None, duct_diameter=None):
    vector = embed(question)
    results = collection.query(
        query_embeddings=[vector],
        n_results=3
    )
    context = "\n\n".join(results["documents"][0])

    verdict = ""
    if all([push_force, distance, duct_diameter]):
        status, detail = validate_installation(push_force, distance, duct_diameter)
        verdict = f"\n\nPhysics Validation: {status} — {detail}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer only using the context provided. Be precise and technical."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}{verdict}"}
        ]
    )
    return response.choices[0].message.content + verdict