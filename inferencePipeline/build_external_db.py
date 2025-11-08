# # build_external_kb.py
# # ---
# # THIS SCRIPT IS RUN LOCALLY. IT REQUIRES INTERNET.
# # Its output files (the .pkl databases) are included in the final .zip submission.
# # ---
# import os
# import pickle
# import numpy as np
# import torch
# from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
# import wikipediaapi # Requires 'pip install wikipedia-api'
# import time

# # -----------------------------
# # Configuration
# # -----------------------------
# # Point to the cache where your models are downloaded
# CACHE_DIR = os.path.expanduser("~/models")
# if os.path.exists("/app/models"):  # Use challenge dir if available
#     CACHE_DIR = "/app/models"

# # Use the same embedding models from the challenge
# EMB_MODELS = {
#     "gemma": "google/embeddinggemma-300m",
#     "qwen": "Qwen/Qwen3-Embedding-0.6B"
# }

# # Where to save the output databases
# DATA_DIR = os.path.join(os.path.dirname(__file__), "rag_data")
# os.makedirs(DATA_DIR, exist_ok=True)

# # Define the 3 output database files
# VSTORE_GEMMA_PATH = os.path.join(DATA_DIR, "vstore_gemma_only.pkl")
# VSTORE_QWEN_PATH = os.path.join(DATA_DIR, "vstore_qwen_only.pkl")
# VSTORE_COMBINED_PATH = os.path.join(DATA_DIR, "vstore_combined.pkl")

# # --- Define Wikipedia topics to fetch ---
# # NOTE: Algebra has been removed intentionally per your request.
# TOPICS_LIST = {
#     "Geography": [
#         "Geography", "Continent", "Ocean", "Tectonic plate", "Mountain range",
#         "River", "Climate", "Climate zone", "Equator", "Prime Meridian"
#     ],
#     "History": [
#         "History", "Ancient history", "Middle Ages", "Renaissance", "Industrial Revolution",
#         "World War I", "World War II", "Cold War", "Mesopotamia", "Ancient Egypt"
#     ]
#     # Algebra removed on purpose
# }

# # -----------------------------
# # Helper Functions
# # -----------------------------
# def save_vector_store(path, store):
#     """Saves a vector store to a pickle file."""
#     with open(path, "wb") as f:
#         pickle.dump(store, f)
#     print(f"✅ Saved vector store to {path} ({len(store['docs'])} docs)")

# def mean_pool_hidden(hidden_states, attention_mask):
#     """Pools hidden states using the attention mask."""
#     mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
#     masked = hidden_states * mask
#     summed = masked.sum(1)
#     counts = mask.sum(1).clamp(min=1e-9)
#     mean_pooled = summed / counts
#     return mean_pooled.detach().cpu().numpy()

# def chunk_text(text, chunk_size=500, overlap=50):
#     """Splits text into overlapping chunks (wordwise)."""
#     words = text.split()
#     if not words:
#         return []
#     chunks = []
#     for i in range(0, len(words), chunk_size - overlap):
#         chunk = " ".join(words[i:i + chunk_size])
#         chunks.append(chunk)
#     return chunks

# def fetch_wikipedia_data(topics_dict):
#     """Fetches and chunks Wikipedia articles for given topics."""
#     print("🌎 Fetching Wikipedia data (requires internet)...")
#     # wiki_api = wikipediaapi.Wikipedia('en')
#     wiki_api = wikipediaapi.Wikipedia(
#     user_agent="TechArenaRAG/1.0 (contact: youremail@example.com)",
#     language="en"
# )

#     raw_docs = []
#     for subject, topics in topics_dict.items():
#         print(f"--- Processing Subject: {subject} ---")
#         for topic in topics:
#             page = wiki_api.page(topic)
#             if not page.exists():
#                 print(f"  ❌ Topic '{topic}' not found.")
#                 continue
#             print(f"  Fetching and chunking '{topic}'...")
#             chunks = chunk_text(page.text)
#             for i, chunk_content in enumerate(chunks):
#                 doc = {
#                     "id": f"{topic.lower().replace(' ','_')}_{i}",
#                     "subject": subject,
#                     "title": f"{topic} (Part {i+1})",
#                     "text": chunk_content
#                 }
#                 raw_docs.append(doc)
#     print(f"🌎 Fetched and chunked {len(raw_docs)} documents.")
#     return raw_docs

# def build_stores():
#     """Main function to build and save the 3 vector stores."""
#     device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
#     print(f"Using device: {device}")

#     # 1. Load both embedding models from cache
#     emb_tokenizers = {}
#     emb_models = {}
#     for key, mname in EMB_MODELS.items():
#         print(f"Loading embedding model '{key}': {mname} from cache...")
#         tok = AutoTokenizer.from_pretrained(mname, cache_dir=CACHE_DIR)
#         try:
#             m = AutoModel.from_pretrained(mname, cache_dir=CACHE_DIR)
#         except Exception:
#             m = AutoModelForCausalLM.from_pretrained(mname, cache_dir=CACHE_DIR)
#         m.eval().to(device)
#         emb_tokenizers[key] = tok
#         emb_models[key] = m

#     # 2. Fetch the raw data from Wikipedia
#     raw_docs = fetch_wikipedia_data(TOPICS_LIST)
#     if not raw_docs:
#         print("No documents fetched. Exiting.")
#         return

#     # 3. Initialize the 3 vector stores
#     vstore_gemma = {"docs": [], "meta": {"model": EMB_MODELS["gemma"]}}
#     vstore_qwen = {"docs": [], "meta": {"model": EMB_MODELS["qwen"]}}
#     vstore_combined = {"docs": [], "meta": {"models": EMB_MODELS}}

#     # 4. Process documents and populate all 3 stores
#     print(f"Embedding {len(raw_docs)} documents with both models...")
#     start_time = time.time()
#     for i, doc in enumerate(raw_docs):
#         if (i+1) % 50 == 0:
#             print(f"  Processed {i+1}/{len(raw_docs)}...")
#         doc_text = doc["text"]

#         # --- Compute Gemma Embedding ---
#         tok_g = emb_tokenizers['gemma']
#         mod_g = emb_models['gemma']
#         inputs_g = tok_g(doc_text, return_tensors="pt", truncation=True, max_length=1024).to(device)
#         with torch.no_grad():
#             out_g = mod_g(**inputs_g, output_hidden_states=True, return_dict=True)
#             hidden_g = out_g.last_hidden_state if hasattr(out_g, "last_hidden_state") else out_g.hidden_states[-1]
#             emb_gemma = mean_pool_hidden(hidden_g, inputs_g.get("attention_mask")).reshape(-1)

#         # --- Compute Qwen Embedding ---
#         tok_q = emb_tokenizers['qwen']
#         mod_q = emb_models['qwen']
#         inputs_q = tok_q(doc_text, return_tensors="pt", truncation=True, max_length=1024).to(device)
#         with torch.no_grad():
#             out_q = mod_q(**inputs_q, output_hidden_states=True, return_dict=True)
#             hidden_q = out_q.last_hidden_state if hasattr(out_q, "last_hidden_state") else out_q.hidden_states[-1]
#             emb_qwen = mean_pool_hidden(hidden_q, inputs_q.get("attention_mask")).reshape(-1)

#         # --- Create the base entry ---
#         base_entry = {
#             "id": doc["id"],
#             "subject": doc["subject"],
#             "title": doc["title"],
#             "text": doc_text,
#         }

#         # --- Add to gemma_only store ---
#         entry_g = base_entry.copy()
#         entry_g["embedding"] = emb_gemma
#         vstore_gemma["docs"].append(entry_g)

#         # --- Add to qwen_only store ---
#         entry_q = base_entry.copy()
#         entry_q["embedding"] = emb_qwen
#         vstore_qwen["docs"].append(entry_q)

#         # --- Add to combined store ---
#         entry_c = base_entry.copy()
#         entry_c["embeddings"] = {"gemma": emb_gemma, "qwen": emb_qwen}
#         vstore_combined["docs"].append(entry_c)

#     end_time = time.time()
#     print(f"Embedding complete in {end_time - start_time:.2f} seconds.")

#     # 5. Save all three files
#     save_vector_store(VSTORE_GEMMA_PATH, vstore_gemma)
#     save_vector_store(VSTORE_QWEN_PATH, vstore_qwen)
#     save_vector_store(VSTORE_COMBINED_PATH, vstore_combined)

# if __name__ == "__main__":
#     build_stores()

#!/usr/bin/env python3
"""
Improved External Knowledge Base Builder
Creates a more comprehensive RAG database with better coverage
"""
import os
import pickle
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import wikipediaapi
import time

# -----------------------------
# Configuration
# -----------------------------
CACHE_DIR = os.path.expanduser("~/models")
if os.path.exists("/app/models"):
    CACHE_DIR = "/app/models"

# Use ONLY ONE embedding model for simplicity and speed
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Fast, efficient, good quality

DATA_DIR = os.path.join(os.path.dirname(__file__), "rag_data")
os.makedirs(DATA_DIR, exist_ok=True)
VSTORE_PATH = os.path.join(DATA_DIR, "vstore_optimized.pkl")

# EXPANDED and MORE SPECIFIC topics for better coverage
TOPICS_LIST = {
    "Geography": [
        # Continents & Regions
        "Africa", "Asia", "Europe", "North America", "South America", 
        "Antarctica", "Australia", "Oceania",
        
        # Major Countries
        "United States", "China", "India", "Brazil", "Russia", 
        "Japan", "Germany", "United Kingdom", "France", "Italy",
        "Canada", "Mexico", "Egypt", "South Africa", "Nigeria",
        
        # Oceans & Water Bodies
        "Pacific Ocean", "Atlantic Ocean", "Indian Ocean", 
        "Arctic Ocean", "Southern Ocean", "Mediterranean Sea",
        
        # Major Rivers
        "Nile", "Amazon River", "Yangtze", "Mississippi River",
        "Ganges", "Danube", "Rhine",
        
        # Mountains & Deserts
        "Himalayas", "Andes", "Rocky Mountains", "Alps",
        "Sahara", "Gobi Desert", "Arabian Desert",
        
        # Geography Concepts
        "Capital city", "Continent", "Island", "Peninsula",
        "Climate", "Equator", "Latitude", "Longitude"
    ],
    
    "History": [
        # Ancient History
        "Ancient Egypt", "Ancient Greece", "Ancient Rome",
        "Mesopotamia", "Persian Empire", "Byzantine Empire",
        "Pyramid", "Pharaoh", "Julius Caesar", "Alexander the Great",
        
        # Medieval & Renaissance
        "Middle Ages", "Renaissance", "Crusades", "Feudalism",
        "Black Death", "Magna Carta",
        
        # Modern History
        "Industrial Revolution", "French Revolution", 
        "American Revolution", "American Civil War",
        
        # World Wars
        "World War I", "World War II", "Nazi Germany", "Adolf Hitler",
        "Holocaust", "Pearl Harbor", "D-Day", "Atomic bombings of Hiroshima and Nagasaki",
        
        # Cold War Era
        "Cold War", "Soviet Union", "Berlin Wall", "Cuban Missile Crisis",
        "Space Race", "Vietnam War",
        
        # US Presidents (for common questions)
        "George Washington", "Abraham Lincoln", "Theodore Roosevelt",
        "Franklin D. Roosevelt", "John F. Kennedy",
        
        # Significant Events
        "Moon landing", "Fall of the Berlin Wall", "September 11 attacks",
        
        # Scientific Discoveries
        "Penicillin", "Alexander Fleming", "Theory of relativity",
        "Albert Einstein", "Isaac Newton",
        
        # Famous Ships & Disasters
        "RMS Titanic", "Lusitania", "HMS Bounty"
    ]
}

# -----------------------------
# Helper Functions
# -----------------------------
def mean_pool_hidden(hidden_states, attention_mask):
    """Pools hidden states using attention mask."""
    mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    masked = hidden_states * mask
    summed = masked.sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    mean_pooled = summed / counts
    return mean_pooled.detach().cpu().numpy()

def chunk_text(text, chunk_size=400, overlap=100):
    """
    Splits text into overlapping chunks (word-based).
    Increased overlap for better context preservation.
    """
    words = text.split()
    if not words:
        return []
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.strip()) > 50:  # Skip very short chunks
            chunks.append(chunk)
    return chunks

def fetch_wikipedia_data(topics_dict):
    """Fetches and chunks Wikipedia articles."""
    print("🌎 Fetching Wikipedia data (requires internet)...")
    wiki_api = wikipediaapi.Wikipedia(
        user_agent="TechArenaRAG/2.0 (educational purpose)",
        language="en"
    )

    raw_docs = []
    for subject, topics in topics_dict.items():
        print(f"\n--- Processing Subject: {subject} ---")
        for topic in topics:
            try:
                page = wiki_api.page(topic)
                if not page.exists():
                    print(f"  ❌ '{topic}' not found")
                    continue
                
                print(f"  ✓ Fetching '{topic}'... ", end="")
                
                # Get summary (first few paragraphs - often most relevant)
                summary = page.summary[:2000] if page.summary else ""
                
                # Combine summary + full text for comprehensive coverage
                full_text = f"{summary}\n\n{page.text}"
                
                chunks = chunk_text(full_text)
                print(f"{len(chunks)} chunks")
                
                for i, chunk_content in enumerate(chunks):
                    doc = {
                        "id": f"{topic.lower().replace(' ','_')}_{i}",
                        "subject": subject,
                        "title": f"{topic} (Part {i+1}/{len(chunks)})",
                        "topic": topic,
                        "text": chunk_content,
                        "is_summary": (i == 0)  # First chunk is from summary
                    }
                    raw_docs.append(doc)
                    
            except Exception as e:
                print(f"  ❌ Error fetching '{topic}': {e}")
                continue
    
    print(f"\n✅ Fetched and chunked {len(raw_docs)} documents total.")
    return raw_docs

def build_store():
    """Main function to build the vector store."""
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load embedding model
    print(f"\nLoading embedding model: {EMB_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(EMB_MODEL, cache_dir=CACHE_DIR)
    model = AutoModel.from_pretrained(EMB_MODEL, cache_dir=CACHE_DIR)
    model.eval().to(device)

    # Fetch Wikipedia data
    raw_docs = fetch_wikipedia_data(TOPICS_LIST)
    if not raw_docs:
        print("No documents fetched. Exiting.")
        return

    # Initialize vector store
    vstore = {
        "docs": [],
        "meta": {
            "model": EMB_MODEL,
            "num_docs": len(raw_docs),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
    }

    # Embed documents
    print(f"\n📊 Embedding {len(raw_docs)} documents...")
    start_time = time.time()
    
    for i, doc in enumerate(raw_docs):
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(raw_docs)}...")
        
        doc_text = doc["text"]
        
        # Tokenize and embed
        inputs = tokenizer(doc_text, return_tensors="pt", 
                          truncation=True, max_length=512, 
                          padding=True).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            # Mean pooling
            embedding = mean_pool_hidden(
                outputs.last_hidden_state,
                inputs["attention_mask"]
            ).reshape(-1)
        
        # Create entry
        entry = {
            "id": doc["id"],
            "subject": doc["subject"],
            "title": doc["title"],
            "topic": doc["topic"],
            "text": doc_text,
            "embedding": embedding,
            "is_summary": doc.get("is_summary", False)
        }
        vstore["docs"].append(entry)

    end_time = time.time()
    print(f"\n✅ Embedding complete in {end_time - start_time:.2f} seconds")

    # Save
    with open(VSTORE_PATH, "wb") as f:
        pickle.dump(vstore, f)
    
    print(f"\n💾 Saved vector store to: {VSTORE_PATH}")
    print(f"   Total documents: {len(vstore['docs'])}")
    print(f"   File size: {os.path.getsize(VSTORE_PATH) / (1024*1024):.2f} MB")

if __name__ == "__main__":
    build_store()