import os
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
from gpt4all import GPT4All

# -------------------------------
#      Extract HTML content
# -------------------------------
folder_path = "templates"  # path to your HTML files

pages = []
for file_name in os.listdir(folder_path):
    if file_name.endswith(".html"):
        file_path = os.path.join(folder_path, file_name)
        with open(file_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f, "html.parser")
            text = soup.get_text(" ", strip=True)
            title = soup.title.string if soup.title else ""
            pages.append({
                "file": file_name,
                "title": title,
                "text": text
            })

# -------------------------------
#           Chunk text
# -------------------------------
def chunk_text(text, max_words=200, overlap=40):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+max_words]
        chunks.append(" ".join(chunk))
        i += max_words - overlap
    return chunks

all_chunks = []
for page in pages:
    chunks = chunk_text(page["text"])
    for idx, chunk in enumerate(chunks):
        all_chunks.append({
            "source": page["file"],
            "title": page["title"],
            "chunk_id": idx,
            "text": chunk
        })

# -------------------------------
#       Embeddings + Search
# -------------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode([c["text"] for c in all_chunks])
nn = NearestNeighbors(n_neighbors=3, metric="cosine").fit(embeddings)

# -------------------------------
#            GPT4All
# -------------------------------
gpt_model = GPT4All("mistral-7b-instruct-v0.1.Q4_0.gguf")  
# ^ change model name if you downloaded another one

def generate_answer(question, top_chunks):
    context = "\n".join([c["text"] for c in top_chunks])
    prompt = f"""You are a helpful assistant for a website.
Here is some context from the site:
{context}

Answer the following question using only this context:
{question}
"""
    with gpt_model.chat_session():
        response = gpt_model.generate(prompt, max_tokens=200)
    return response

# -------------------------------
#           Flask API
# -------------------------------
app = Flask(__name__)

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "")

    # Find nearest chunks
    q_embed = model.encode([question])
    distances, indices = nn.kneighbors(q_embed)

    top_chunks = [all_chunks[i] for i in indices[0]]

    # Generate answer with GPT4All
    answer = generate_answer(question, top_chunks)

    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(debug=True)
