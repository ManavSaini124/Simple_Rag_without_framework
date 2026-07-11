import fitz
import re
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import ollama

# Step 1 need to start document parsing
def extract_text_from_pdf(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        text += page.get_text()

    text = re.sub(r'\n{3,}+', '\n\n', text)  # Remove extra whitespace
    doc.close()

    return text

# Step 2: Chunking (no model just parsing the document into chunks)
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    step_size = chunk_size - overlap
    for i in range(0, len(text), step_size):
        chunk = text[i: i + chunk_size]
        if chunk.strip():  # Avoid adding empty chunks
            chunks.append(chunk)

    return chunks

# Step 3: Embedding
def embed_chunks(chunks, model):
    # tokenize -> neural network -> pooling
    embeddings = model.encode(chunks)

    return np.array(embeddings).astype('float32')

# Step 4: Vector Database
def create_vector_database(embeddings):
    dimensions = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimensions)
    index.add(embeddings)
    return index

def retrieve_context(query, index, chunks, model, k=3):
    # 1. Convert the user's question into a vector (Step 3 math)
    query_vector = model.encode([query]).astype('float32')
    # 2. Execute the L2 search
    distances, indices = index.search(query_vector, k)
    # 3. Map the math IDs back to Python text
    retrieved_chunks = [chunks[i] for i in indices[0] if i < len(chunks)]
    return retrieved_chunks

# Step 5: local Llm Genration
def generate_answer_with_ollama(query, context):
    context_string = "\n--\n".join(context)

    prompt = f"""
You are a helpful assistant. Use the following context to answer the question below. If the context does not contain the answer, say "I don't know."

Context:
{context_string}

Question: {query}
Answer:
    """

    response = ollama.chat(model='gemma2:9b', messages=[{'role': 'user', 'content': prompt}])
    return response['message']['content']


# step 6: Exicution pipeline
if __name__ == "__main__":
    # Use a raw string (r"...") to handle the Windows backslashes properly
    path = r"file\Investment_and_Economic_Opportunity_Analysis__Indi.pdf"
    
    extracted_text = extract_text_from_pdf(path)
    # print(f"Extracted {len(extracted_text)} characters from the PDF.\n")
    # print("Printing all chunks:\n" + "=" * 40)
    
    chunks = chunk_text(extracted_text)
    # for i, chunk in enumerate(chunks): 
        # print(f"Chunk {i + 1}:\n{chunk}")
        # print("-" * 40)
    
    print("Loading embedding model........")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    embeddings = embed_chunks(chunks, model)
    
    index = create_vector_database(embeddings)
    print("Vector database created.........")

    while True:
        query = input("Enter your question: ")
        retrieved_chunks = retrieve_context(query, index, chunks, model)
        answer = generate_answer_with_ollama(query, retrieved_chunks)
        print(f"Answer: {answer}")
    
    




