import faiss
import numpy as np
from wikipedia.exceptions import PageError, DisambiguationError
import wikipedia
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as hf_logging

# Suppress warnings
hf_logging.set_verbosity_error()

# --- Configuration ---
# Use one of the allowed embedding models
# EMBED_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B" # [cite: 38]
EMBED_MODEL_NAME = "google/embeddinggemma-300m"
DB_PATH = "knowledge_base.faiss"

# Topics to scrape
TOPICS = [
    # Geography
    "Geography", "List of countries by continent", "Capital city", "Mount Everest", 
    "Amazon River", "Sahara Desert", "List of capitals",
    
    # History
    "History", "World War I", "World War II", "Roman Empire", "Julius Caesar",
    "Cleopatra", "French Revolution", "American Revolution",
    
    # Algebra
    "Algebra", "Linear equation", "Quadratic equation", "Polynomial",
    "Pythagorean theorem", "Calculus" # Add more as needed
]

# --- 1. Load Embedding Model ---
print(f"Loading embedding model: {EMBED_MODEL_NAME}...")
# Note: This uses sentence-transformers for easy embedding.
# The final pipeline will use the raw transformers model.
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
EMBED_DIMENSION = embed_model.get_sentence_embedding_dimension()

# --- 2. Fetch and Chunk Data ---
print("Fetching and chunking data from Wikipedia...")
all_chunks = []
for topic in TOPICS:
    try:
        page = wikipedia.page(topic, auto_suggest=False)
        text = page.content
        # Simple chunking: split by paragraph
        chunks = text.split('\n\n')
        # Filter out empty or very short chunks
        chunks = [c.strip() for c in chunks if len(c.strip()) > 100]
        all_chunks.extend(chunks)
    except (PageError, DisambiguationError):
        print(f"Could not fetch topic: {topic}")
    except Exception as e:
        print(f"Error processing {topic}: {e}")

print(f"Total text chunks: {len(all_chunks)}")

# --- 3. Embed Chunks ---
print("Embedding text chunks (this may take a while)...")
embeddings = embed_model.encode(all_chunks, show_progress_bar=True)

# --- 4. Build and Save FAISS Index ---
print("Building FAISS index...")
index = faiss.IndexFlatL2(EMBED_DIMENSION)  # L2 distance
index.add(np.array(embeddings).astype('float32')) # Add vectors

faiss.write_index(index, DB_PATH)
# We also need a way to map the index-ID back to the text
with open("knowledge_base_chunks.txt", "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(chunk.replace("\n", " ") + "\n")

print(f"Knowledge base saved to {DB_PATH} and knowledge_base_chunks.txt")