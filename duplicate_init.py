# import os
# import re
# import time
# import json
# import shelve
# import math
# import ast
# from typing import List, Dict
# from functools import lru_cache

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration (change if needed) ----
# # CACHE_DIR = "/app/models"         # required by challenge (models cached here)
# CACHE_DIR = os.path.expanduser("~/models")
# DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# MODEL_NAME = "google/gemma-3-270m-it"   # choice: small, accurate-ish, CPU-friendly
# MAX_NEW_TOKENS = 256
# TEMPERATURE = 0.0   # deterministic / greedy for repeatability
# TOP_P = 1.0
# DEVICE = "cpu"

# # Safe math evaluator for algebra questions
# _ALLOWED_AST_NODES = {
#     ast.Expression, ast.UnaryOp, ast.BinOp,
#     ast.Constant,  # Python 3.8+ replaces ast.Num
#     ast.Load,
#     ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
#     ast.UAdd, ast.USub, ast.Call, ast.Name, ast.Tuple, ast.List,
# }

# # whitelist of builtins allowed in evaluation
# _SAFE_MATH_FUNCS = {
#     "sqrt": math.sqrt,
#     "sin": math.sin,
#     "cos": math.cos,
#     "tan": math.tan,
#     "log": math.log,
#     "ln": math.log,
#     "abs": abs,
#     "round": round,
#     "pow": pow,
# }


# def safe_eval_math(expr: str):
#     """
#     Safely evaluate a math expression using ast (only arithmetic + whitelisted functions).
#     Returns result or raises ValueError if expression not allowed.
#     """
#     try:
#         node = ast.parse(expr, mode="eval")
#     except Exception as e:
#         raise ValueError("invalid expression") from e

#     # Walk nodes and ensure only allowed types / names used
#     for n in ast.walk(node):
#         if type(n) not in _ALLOWED_AST_NODES:
#             # allow Name nodes only when function is whitelisted
#             if isinstance(n, ast.Name):
#                 if n.id not in _SAFE_MATH_FUNCS:
#                     raise ValueError(f"disallowed name: {n.id}")
#             else:
#                 raise ValueError(f"disallowed expression element: {type(n).__name__}")

#     # Evaluate with controlled globals
#     try:
#         return eval(compile(node, "<safe_math>", mode="eval"), {"__builtins__": {}}, _SAFE_MATH_FUNCS)
#     except Exception as e:
#         raise ValueError("error evaluating expression") from e


# def looks_like_math(question: str) -> bool:
#     """
#     Basic heuristic to detect math/algebraic questions.
#     """
#     # If question contains common math tokens or 'solve', 'calculate', '=' etc.
#     q = question.lower()
#     if re.search(r"\bsolve\b|\bcalculate\b|\bevaluate\b|\bcompute\b", q):
#         return True
#     if re.search(r"[0-9]+\s*[\+\-\*\/\^%=]", question):
#         return True
#     # typical algebra variable mention
#     if re.search(r"\bx\b|\by\b|\bz\b", q) and re.search(r"[0-9]", question):
#         return True
#     return False


# def build_prompt(question: str, subject_hint: str = "") -> str:
#     """
#     Prompt template - keep it short & instruct the model to be concise and within 5000 chars.
#     """
#     template = (
#         "You are an accurate, concise assistant specialized in school-level answers.\n"
#         "Answer the question below.\n"
#         "Constraints: Keep answer concise, factual, and <= 5000 characters. Use simple language.\n"
#     )
#     if subject_hint:
#         template += f"Subject: {subject_hint}\n"
#     template += "\nQuestion:\n" + question + "\n\nAnswer:\n"
#     return template


# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     """
#     Loads tokenizer & model from local cache_dir. Applies dynamic quantization for CPU.
#     Returns (tokenizer, model).
#     """
#     # Load tokenizer
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     # Load model (CPU)
#     model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir, low_cpu_mem_usage=True)
#     model.eval()

#     # Apply PyTorch dynamic quantization for Linear layers (reduces memory and can speed up CPU inference)
#     try:
#         # Only quantize if running on CPU (quantization to qint8 supported on CPU)
#         if DEVICE == "cpu":
#             model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
#     except Exception as e:
#         # If quantization fails, proceed with the original model (log).
#         print("Warning: dynamic quantization failed, using unquantized model:", str(e))

#     return tokenizer, model


# def _generate_answer(tokenizer, model, prompt: str) -> str:
#     """
#     Run model.generate with deterministic greedy decoding to minimize latency.
#     """
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(DEVICE)
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             do_sample=False,
#             temperature=TEMPERATURE,
#             top_p=TOP_P,
#             eos_token_id=tokenizer.eos_token_id,
#             pad_token_id=tokenizer.eos_token_id
#         )
#     # decode only the newly generated portion
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
#     # the model output may contain the prompt; remove prompt prefix if present
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
#     return text.strip()


# def loadPipeline():
#     """
#     Required function for the evaluation harness. Loads models & returns a callable pipeline.
#     The callable accepts a list of questions: [{"questionID": "...", "question": "..."}]
#     and returns a list of answers: [{"questionID":"...", "answer":"..."}].
#     """
#     # Load & prepare model + tokenizer
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)

#     # Disk-backed cache to keep previously generated answers (prefix+question -> answer)
#     # shelve is used to persist across runs (safe for evaluation harness where re-use can help)
#     cache = shelve.open(DISK_CACHE_FILE)

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         results = []
#         for qobj in questions:
#             qid = qobj.get("questionID", "")
#             question_text = qobj.get("question", "").strip()
#             start = time.perf_counter()

#             # Generate cache key
#             cache_key = f"{MODEL_NAME}||{question_text[:1000]}"  # cap key length
#             if cache_key in cache:
#                 answer_text = cache[cache_key]
#             else:
#                 # quick heuristic: algebra/math shortcuts via safe eval
#                 if looks_like_math(question_text):
#                     # try to extract a math expression
#                     expr_candidates = re.findall(r"([0-9\.\s\+\-\*\/\^\%\(\)\,eE]+)", question_text)
#                     # try last candidate first if present
#                     answer_text = None
#                     for expr in reversed(expr_candidates):
#                         expr = expr.strip()
#                         # replace ^ with **
#                         expr = expr.replace("^", "**")
#                         try:
#                             val = safe_eval_math(expr)
#                             answer_text = f"{expr} = {val}"
#                             break
#                         except Exception:
#                             answer_text = None
#                     # fallback to using LLM if safe-eval didn't work
#                     if answer_text is None:
#                         prompt = build_prompt(question_text, subject_hint="Algebra/Math")
#                         answer_text = _generate_answer(tokenizer, model, prompt)
#                 else:
#                     # subject hint simple detection
#                     subj = ""
#                     q_lower = question_text.lower()
#                     if any(w in q_lower for w in ["algebra", "solve", "calculate", "equation", "integral"]):
#                         subj = "Algebra"
#                     elif any(w in q_lower for w in ["where", "country", "capital", "continent", "river", "mountain", "geography"]):
#                         subj = "Geography"
#                     elif any(w in q_lower for w in ["who", "when", "history", "histor", "war", "king", "president", "ancient"]):
#                         subj = "History"

#                     prompt = build_prompt(question_text, subject_hint=subj)
#                     answer_text = _generate_answer(tokenizer, model, prompt)

#                 # store in disk cache
#                 try:
#                     cache[cache_key] = answer_text
#                     cache.sync()
#                 except Exception:
#                     pass

#             elapsed = time.perf_counter() - start
#             # form response dict in required format
#             results.append({"questionID": qid, "answer": answer_text})

#         return results

#     # attach model/tokenizer objects for debugging/inspection if needed
#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache

#     return pipeline

# import os
# import re
# import time
# import math
# import ast
# import gc
# import signal
# import sqlite3
# from typing import List, Dict, Optional
# from functools import lru_cache
# from concurrent.futures import ThreadPoolExecutor
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# # Use challenge-required path with fallback for local testing
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")

# # Model: upgraded to 1B for better accuracy (60% weight) while maintaining reasonable latency
# MODEL_NAME = "google/gemma-3-1b-it"

# # Optimized generation parameters
# MAX_NEW_TOKENS = 128  # Reduced from 256 for faster generation
# TEMPERATURE = 0.0     # Deterministic/greedy for repeatability
# TOP_P = 1.0
# DEVICE = "cpu"

# # Parallel processing
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))

# # Timeout per question (seconds)
# GENERATION_TIMEOUT = 30

# # ---- Safe Math Evaluator ----
# _ALLOWED_AST_NODES = {
#     ast.Expression, ast.UnaryOp, ast.BinOp,
#     ast.Constant,
#     ast.Load,
#     ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
#     ast.UAdd, ast.USub, ast.Call, ast.Name, ast.Tuple, ast.List,
# }

# _SAFE_MATH_FUNCS = {
#     "sqrt": math.sqrt,
#     "sin": math.sin,
#     "cos": math.cos,
#     "tan": math.tan,
#     "log": math.log,
#     "ln": math.log,
#     "abs": abs,
#     "round": round,
#     "pow": pow,
# }


# def safe_eval_math(expr: str):
#     """
#     Safely evaluate a math expression using ast (only arithmetic + whitelisted functions).
#     Returns result or raises ValueError if expression not allowed.
#     """
#     try:
#         node = ast.parse(expr, mode="eval")
#     except Exception as e:
#         raise ValueError("invalid expression") from e

#     for n in ast.walk(node):
#         if type(n) not in _ALLOWED_AST_NODES:
#             if isinstance(n, ast.Name):
#                 if n.id not in _SAFE_MATH_FUNCS:
#                     raise ValueError(f"disallowed name: {n.id}")
#             else:
#                 raise ValueError(f"disallowed expression element: {type(n).__name__}")

#     try:
#         return eval(compile(node, "<safe_math>", mode="eval"), {"__builtins__": {}}, _SAFE_MATH_FUNCS)
#     except Exception as e:
#         raise ValueError("error evaluating expression") from e


# # ---- Enhanced Subject Detection ----
# SUBJECT_KEYWORDS = {
#     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral", "derivative", 
#                 "polynomial", "quadratic", "linear", "exponential", "logarithm", "trigonometric"],
#     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
#                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
#     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century", "battle",
#                 "historical", "dynasty", "empire", "revolution", "independence", "colonial"]
# }


# def detect_subject(question: str) -> str:
#     """Enhanced subject detection with comprehensive keyword matching."""
#     q_lower = question.lower()
#     for subject, keywords in SUBJECT_KEYWORDS.items():
#         if any(kw in q_lower for kw in keywords):
#             return subject
#     return ""


# def looks_like_math(question: str) -> bool:
#     """Optimized math detection with single-pass regex."""
#     q = question.lower()
#     return bool(re.search(
#         r'\b(solve|calculate|evaluate|compute|simplify|factor)\b|'
#         r'[0-9]+\s*[\+\-\*\/\^%=]|'
#         r'\b[xyz]\b.*\d',
#         q
#     ))


# # ---- Optimized Prompt Builder ----
# def build_prompt(question: str, subject_hint: str = "") -> str:
#     """
#     Concise prompt template optimized for speed.
#     Shorter prompts reduce token processing time.
#     """
#     if subject_hint:
#         return f"[{subject_hint}] Answer concisely (<5000 chars):\n{question}\nAnswer:"
#     return f"Answer concisely (<5000 chars):\n{question}\nAnswer:"


# # ---- SQLite Cache (faster than shelve) ----
# # class SQLiteCache:
# #     """Fast disk-based cache using SQLite."""
    
# #     def __init__(self, db_path: str):
# #         self.db_path = db_path
# #         self.conn = sqlite3.connect(db_path, check_same_thread=False)
# #         self.conn.execute("""
# #             CREATE TABLE IF NOT EXISTS cache (
# #                 key TEXT PRIMARY KEY,
# #                 value TEXT NOT NULL
# #             )
# #         """)
# #         self.conn.commit()
    
# #     def get(self, key: str) -> Optional[str]:
# #         cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
# #         row = cursor.fetchone()
# #         return row[0] if row else None
    
# #     def set(self, key: str, value: str):
# #         self.conn.execute(
# #             "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
# #             (key, value)
# #         )
# #         self.conn.commit()
    
# #     def close(self):
# #         self.conn.close()

# class SQLiteCache:
#     """Fast disk-based cache using SQLite with corruption recovery."""

#     def __init__(self, db_path: str):
#         self.db_path = db_path

#         # Check if existing file is a valid SQLite database
#         if os.path.exists(db_path):
#             try:
#                 with open(db_path, "rb") as f:
#                     header = f.read(16)
#                     if b"SQLite format" not in header:
#                         raise ValueError("not a valid SQLite file")
#             except Exception:
#                 # Rename corrupted or non-SQLite file
#                 backup = db_path + ".bak"
#                 print(f"⚠️  Cache file '{db_path}' is not a valid SQLite database.")
#                 print(f"   Renaming old file to '{backup}' and creating a new one.")
#                 try:
#                     os.rename(db_path, backup)
#                 except Exception as e:
#                     print(f"   Could not rename old cache file: {e}")
#                 # Proceed to create a new DB

#         # Now safely create/connect to SQLite DB
#         self.conn = sqlite3.connect(db_path, check_same_thread=False)
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         try:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None
#         except sqlite3.DatabaseError:
#             return None

#     def set(self, key: str, value: str):
#         try:
#             self.conn.execute(
#                 "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
#                 (key, value)
#             )
#             self.conn.commit()
#         except sqlite3.DatabaseError:
#             print("⚠️  Cache write failed (database error).")

#     def close(self):
#         self.conn.close()


# # ---- Timeout Handler ----
# class TimeoutException(Exception):
#     pass


# def timeout_handler(signum, frame):
#     raise TimeoutException("Generation timeout")


# # ---- Model Initialization ----
# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     """
#     Loads tokenizer & model with optimizations:
#     - Dynamic quantization for CPU efficiency
#     - Low memory usage mode
#     """
#     print(f"Loading model: {model_name}")
    
#     tokenizer = AutoTokenizer.from_pretrained(
#         model_name,
#         cache_dir=cache_dir,
#         use_fast=True
#     )
    
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         cache_dir=cache_dir,
#         low_cpu_mem_usage=True,
#         torch_dtype=torch.float32
#     )
#     model.eval()

#     # Apply dynamic quantization for CPU
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model,
#                 {torch.nn.Linear},
#                 dtype=torch.qint8
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}")

#     return tokenizer, model


# # ---- Generation with Timeout ----
# def _generate_answer(tokenizer, model, prompt: str) -> str:
#     """
#     Run model.generate with timeout protection.
#     """
#     # Set up timeout
#     signal.signal(signal.SIGALRM, timeout_handler)
#     signal.alarm(GENERATION_TIMEOUT)
    
#     try:
#         inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        
#         with torch.no_grad():
#             outputs = model.generate(
#                 **inputs,
#                 max_new_tokens=MAX_NEW_TOKENS,
#                 do_sample=False,
#                 temperature=TEMPERATURE,
#                 top_p=TOP_P,
#                 eos_token_id=tokenizer.eos_token_id,
#                 pad_token_id=tokenizer.eos_token_id
#             )
        
#         text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
#         # Remove prompt prefix if present
#         if text.startswith(prompt):
#             text = text[len(prompt):].strip()
        
#         return text.strip()
    
#     except TimeoutException:
#         return "Answer generation timeout - please try a simpler question."
    
#     finally:
#         signal.alarm(0)  # Cancel alarm


# # ---- Single Question Processor ----
# def process_single_question(args) -> Dict:
#     """
#     Process a single question (for parallel execution).
#     Args is a tuple: (qobj, tokenizer, model, cache)
#     """
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()
    
#     # Check cache
#     cache_key = f"{MODEL_NAME}||{question_text[:1000]}"
#     cached_answer = cache.get(cache_key)
    
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}
    
#     # Try math shortcut first
#     answer_text = None
#     if looks_like_math(question_text):
#         expr_candidates = re.findall(r"([0-9\.\s\+\-\*\/\^\%\(\)\,eE]+)", question_text)
#         for expr in reversed(expr_candidates):
#             expr = expr.strip().replace("^", "**")
#             try:
#                 val = safe_eval_math(expr)
#                 answer_text = f"The answer is {val}"
#                 break
#             except Exception:
#                 continue
    
#     # Use LLM if math eval didn't work
#     if answer_text is None:
#         subject = detect_subject(question_text)
#         prompt = build_prompt(question_text, subject_hint=subject)
#         answer_text = _generate_answer(tokenizer, model, prompt)
    
#     # Ensure answer length constraint
#     if len(answer_text) > 5000:
#         answer_text = answer_text[:5000]
    
#     # Cache result
#     try:
#         cache.set(cache_key, answer_text)
#     except Exception as e:
#         print(f"Cache write error: {e}")
    
#     return {"questionID": qid, "answer": answer_text}


# # ---- Main Pipeline Loader ----
# def loadPipeline():
#     """
#     Required function for evaluation harness.
#     Returns a callable pipeline with optimizations:
#     - Parallel processing
#     - Fast SQLite caching
#     - Memory management
#     - Timeout protection
#     """
#     print("Initializing pipeline...")
    
#     # Load model and tokenizer
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
    
#     # Initialize fast cache
#     cache = SQLiteCache(DISK_CACHE_FILE)
    
#     print(f"Pipeline ready with {MAX_WORKERS} workers")
    
#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         """
#         Process questions with parallel execution.
#         """
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
        
#         # Prepare arguments for parallel processing
#         args_list = [(q, tokenizer, model, cache) for q in questions]
        
#         # Process in parallel with thread pool
#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
                
#                 # Periodic garbage collection for large batches
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     gc.collect()
#                     print(f"Processed {i + 1}/{total_questions} questions")
        
#         print(f"Completed all {total_questions} questions")
#         return results
    
#     # Attach objects for debugging/inspection
#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
    
#     return pipeline

# import os
# import re
# import time
# import math
# import ast
# import gc
# import sqlite3
# from typing import List, Dict, Optional
# from concurrent.futures import ThreadPoolExecutor, TimeoutError
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# MODEL_NAME = "google/gemma-3-1b-it"
# MAX_NEW_TOKENS = 128
# TEMPERATURE = 0.0
# TOP_P = 1.0
# DEVICE = "cpu"
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))
# GENERATION_TIMEOUT = 30  # seconds per question

# # ---- Safe Math Evaluator ----
# _ALLOWED_AST_NODES = {
#     ast.Expression, ast.UnaryOp, ast.BinOp,
#     ast.Constant, ast.Load,
#     ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
#     ast.UAdd, ast.USub, ast.Call, ast.Name, ast.Tuple, ast.List,
# }

# _SAFE_MATH_FUNCS = {
#     "sqrt": math.sqrt,
#     "sin": math.sin,
#     "cos": math.cos,
#     "tan": math.tan,
#     "log": math.log,
#     "ln": math.log,
#     "abs": abs,
#     "round": round,
#     "pow": pow,
# }


# def safe_eval_math(expr: str):
#     try:
#         node = ast.parse(expr, mode="eval")
#     except Exception:
#         raise ValueError("invalid expression")

#     for n in ast.walk(node):
#         if type(n) not in _ALLOWED_AST_NODES:
#             if isinstance(n, ast.Name) and n.id not in _SAFE_MATH_FUNCS:
#                 raise ValueError(f"disallowed name: {n.id}")
#             elif not isinstance(n, ast.Name):
#                 raise ValueError(f"disallowed element: {type(n).__name__}")

#     try:
#         return eval(compile(node, "<safe_math>", mode="eval"), {"__builtins__": {}}, _SAFE_MATH_FUNCS)
#     except Exception:
#         raise ValueError("error evaluating expression")


# # ---- Enhanced Subject Detection ----
# SUBJECT_KEYWORDS = {
#     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral",
#                 "derivative", "polynomial", "quadratic", "linear", "exponential", "logarithm",
#                 "trigonometric"],
#     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
#                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
#     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century",
#                 "battle", "historical", "dynasty", "empire", "revolution", "independence", "colonial"]
# }


# def detect_subject(question: str) -> str:
#     q_lower = question.lower()
#     for subject, keywords in SUBJECT_KEYWORDS.items():
#         if any(kw in q_lower for kw in keywords):
#             return subject
#     return ""


# def looks_like_math(question: str) -> bool:
#     q = question.lower()
#     return bool(re.search(
#         r'\b(solve|calculate|evaluate|compute|simplify|factor)\b|'
#         r'[0-9]+\s*[\+\-\*\/\^%=]|'
#         r'\b[xyz]\b.*\d',
#         q
#     ))


# # ---- Prompt Builder ----
# def build_prompt(question: str, subject_hint: str = "") -> str:
#     if subject_hint:
#         return f"[{subject_hint}] Answer concisely (<5000 chars):\n{question}\nAnswer:"
#     return f"Answer concisely (<5000 chars):\n{question}\nAnswer:"


# # ---- Thread-Safe SQLite Cache ----
# class SQLiteCache:
#     """Thread-safe SQLite cache."""
    
#     def __init__(self, db_path: str):
#         self.db_path = db_path
#         self.lock = multiprocessing.Lock()
#         self.conn = sqlite3.connect(db_path, check_same_thread=False)
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         with self.lock:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None

#     def set(self, key: str, value: str):
#         with self.lock:
#             self.conn.execute(
#                 "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
#                 (key, value)
#             )
#             self.conn.commit()

#     def close(self):
#         with self.lock:
#             self.conn.close()


# # ---- Model Loader ----
# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir, low_cpu_mem_usage=True, torch_dtype=torch.float32)
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}")
#     return tokenizer, model


# # ---- Generate Answer with Timeout per Question ----
# def _generate_answer_no_signal(tokenizer, model, prompt: str) -> str:
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             do_sample=False,
#             temperature=TEMPERATURE,
#             top_p=TOP_P,
#             eos_token_id=tokenizer.eos_token_id,
#             pad_token_id=tokenizer.eos_token_id
#         )
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
#     return text.strip()


# def generate_with_timeout(tokenizer, model, prompt: str, timeout: int = GENERATION_TIMEOUT) -> str:
#     with ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt)
#         try:
#             return future.result(timeout=timeout)
#         except TimeoutError:
#             return "Answer generation timeout - please try a simpler question."


# # ---- Single Question Processor ----
# def process_single_question(args) -> Dict:
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()
#     cache_key = f"{MODEL_NAME}||{question_text[:1000]}"
#     cached_answer = cache.get(cache_key)
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}

#     # Math shortcut
#     answer_text = None
#     if looks_like_math(question_text):
#         expr_candidates = re.findall(r"([0-9\.\s\+\-\*\/\^\%\(\)\,eE]+)", question_text)
#         for expr in reversed(expr_candidates):
#             expr = expr.strip().replace("^", "**")
#             try:
#                 val = safe_eval_math(expr)
#                 answer_text = f"The answer is {val}"
#                 break
#             except Exception:
#                 continue

#     # LLM fallback
#     if answer_text is None:
#         subject = detect_subject(question_text)
#         prompt = build_prompt(question_text, subject_hint=subject)
#         answer_text = generate_with_timeout(tokenizer, model, prompt)

#     if len(answer_text) > 5000:
#         answer_text = answer_text[:5000]

#     cache.set(cache_key, answer_text)
#     return {"questionID": qid, "answer": answer_text}


# # ---- Main Pipeline Loader ----
# def loadPipeline():
#     print("Initializing pipeline...")
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
#     cache = SQLiteCache(DISK_CACHE_FILE)
#     print(f"Pipeline ready with {MAX_WORKERS} workers")

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
#         args_list = [(q, tokenizer, model, cache) for q in questions]
#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     gc.collect()
#                     print(f"Processed {i + 1}/{total_questions} questions")
#         print(f"Completed all {total_questions} questions")
#         return results

#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
#     return pipeline

# import os
# import time
# import sqlite3
# import gc
# from typing import List, Dict, Optional
# from concurrent.futures import ThreadPoolExecutor, TimeoutError
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# # Use __file__ if it's a .py, otherwise use cwd for notebook compatibility
# try:
#     DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# except NameError:
#     DISK_CACHE_FILE = os.path.join(os.getcwd(), "response_cache.db")

# MODEL_NAME = "google/gemma-3-1b-it"
# MAX_NEW_TOKENS = 128
# TEMPERATURE = 0.0
# TOP_P = 1.0
# DEVICE = "cpu"
# # Use a sensible number of workers
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4)) 
# if MAX_WORKERS == 0:
#     MAX_WORKERS = 1 # Ensure at least one worker
    
# GENERATION_TIMEOUT = 30  # seconds per question

# # ---- Enhanced Subject Detection ----
# # This is still useful for building a better prompt
# SUBJECT_KEYWORDS = {
#     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral",
#                 "derivative", "polynomial", "quadratic", "linear", "exponential", "logarithm",
#                 "trigonometric", "square root", "what is y"],
#     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
#                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
#     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century",
#                 "battle", "historical", "dynasty", "empire", "revolution", "independence", "colonial",
#                 "world war", "civilization"]
# }


# def detect_subject(question: str) -> str:
#     q_lower = question.lower()
#     # Check for more specific subjects first if there's overlap
#     for subject, keywords in SUBJECT_KEYWORDS.items():
#         if any(kw in q_lower for kw in keywords):
#             return subject
#     return ""


# # ---- Prompt Builder ----
# def build_prompt(question: str, subject_hint: str = "") -> str:
#     if subject_hint:
#         # Using a structured prompt can help small models
#         return f"Question: {question}\nSubject: {subject_hint}\nAnswer:"
#     return f"Question: {question}\nAnswer:"


# # ---- Thread-Safe SQLite Cache ----
# class SQLiteCache:
#     """Thread-safe SQLite cache."""
    
#     def __init__(self, db_path: str):
#         self.db_path = db_path
#         self.lock = multiprocessing.Lock()
#         # Set a timeout for writes to avoid 'database is locked' errors
#         self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
#         self.conn.execute("PRAGMA journal_mode=WAL;") # Improve concurrency
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         # No lock needed for simple reads in WAL mode, but we'll keep it
#         # for cross-process safety, though ThreadPoolExecutor is in-process.
#         # The main safety is for concurrent writes.
#         with self.lock:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None

#     def set(self, key: str, value: str):
#         with self.lock:
#             try:
#                 self.conn.execute(
#                     "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
#                     (key, value)
#                 )
#                 self.conn.commit()
#             except sqlite3.OperationalError as e:
#                 print(f"Cache write error: {e}")

#     def close(self):
#         with self.lock:
#             self.conn.close()


# # ---- Model Loader ----
# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name, 
#         cache_dir=cache_dir, 
#         low_cpu_mem_usage=True, 
#         torch_dtype=torch.float32 # Use float32 for CPU quantization
#     )
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model, 
#                 {torch.nn.Linear}, # Quantize Linear layers
#                 dtype=torch.qint8   # 8-bit integer
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}. Proceeding without it.")
#     return tokenizer, model


# # ---- Generate Answer with Timeout per Question ----
# def _generate_answer_no_signal(tokenizer, model, prompt: str) -> str:
#     # Tokenize the prompt
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    
#     # Generate the response
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             do_sample=False,  # Set do_sample=False for deterministic output
#             # temperature and top_p are ignored when do_sample=False
#             eos_token_id=tokenizer.eos_token_id,
#             pad_token_id=tokenizer.eos_token_id
#         )
        
#     # Decode the output, skipping special tokens
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     # Clean the output text
#     # The response includes the prompt, so we must remove it.
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
    
#     # Sometimes the model might still include the prompt markers
#     if text.startswith("Answer:"):
#         text = text[len("Answer:"):].strip()
        
#     # Remove any potential trailing question that the model hallucinates
#     if "\nQuestion:" in text:
#         text = text.split("\nQuestion:")[0]
        
#     return text.strip()


# def generate_with_timeout(tokenizer, model, prompt: str, timeout: int = GENERATION_TIMEOUT) -> str:
#     with ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt)
#         try:
#             return future.result(timeout=timeout)
#         except TimeoutError:
#             print(f"Timeout for prompt: {prompt[:50]}...")
#             return "Answer generation timeout - please try a simpler question."
#         except Exception as e:
#             print(f"Error during generation: {e}")
#             return "Error during answer generation."


# # ---- Single Question Processor ----
# def process_single_question(args) -> Dict:
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()
    
#     if not question_text:
#         return {"questionID": qid, "answer": "No question provided."}

#     cache_key = f"{MODEL_NAME}||{question_text[:1000]}"
    
#     # 1. Check cache
#     cached_answer = cache.get(cache_key)
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}

#     # 2. Math shortcut - REMOVED
#     # This was the source of the incorrect answers.
#     # The LLM is better at understanding the *intent*
#     # (e.g., "solve for x") than a simple regex.

#     # 3. LLM Generation (Main Path)
#     subject = detect_subject(question_text)
#     prompt = build_prompt(question_text, subject_hint=subject)
#     answer_text = generate_with_timeout(tokenizer, model, prompt)

#     # 4. Post-process and cache
#     if len(answer_text) > 5000:
#         answer_text = answer_text[:5000]

#     cache.set(cache_key, answer_text)
#     return {"questionID": qid, "answer": answer_text}


# # ---- Main Pipeline Loader ----
# def loadPipeline():
#     print("Initializing pipeline...")
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
#     cache = SQLiteCache(DISK_CACHE_FILE)
#     print(f"Pipeline ready with {MAX_WORKERS} workers")

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
#         args_list = [(q, tokenizer, model, cache) for q in questions]
        
#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             # Use executor.map for simplicity and order preservation
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
#                 # Add logging for large jobs
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     print(f"Processed {i + 1}/{total_questions} questions...")
#                     gc.collect() # Collect garbage periodically on large runs
                    
#         print(f"Completed all {total_questions} questions")
#         return results

#     # Attach components to the pipeline object for potential inspection
#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
#     return pipeline

# # This allows the script to be run directly for testing
# # if __name__ == "__main__":
# #     print("Running local test...")
    
# #     # Sample questions that were failing
# #     test_questions = [
# #         {"questionID": "test-algebra-1", "question": "Solve for x: 2x + 5 = 15"},
# #         {"questionID": "test-algebra-2", "question": "Calculate: 3 * 4 + 2 * 5"},
# #         {"questionID": "test-algebra-3", "question": "What is the square root of 144?"},
# #         {"questionID": "test-algebra-4", "question": "If y = 2x + 3 and x = 5, what is y?"},
# #         {"questionID": "test-geography-1", "question": "What is the capital of France?"},
# #         {"questionID": "test-history-1", "question": "Who was the first President of the United States?"}
# #     ]
    
# #     pipeline = loadPipeline()
# #     start_time = time.time()
# #     results = pipeline(test_questions)
# #     end_time = time.time()
    
# #     print("\n--- Test Results ---")
# #     for res in results:
# #         q = next(item for item in test_questions if item["questionID"] == res["questionID"])
# #         print(f"[ID: {res['questionID']}]")
# #         print(f"  Q: {q['question']}")
# #         print(f"  A: {res['answer']}")
# #         print("-" * 20)
        
# #     print(f"Total time: {end_time - start_time:.2f} seconds")
    
# #     # Clean up cache DB for testing
# #     pipeline._cache.close()
# #     # os.remove(DISK_CACHE_FILE)
# #     # print("Cleaned up cache file.")

# import os
# import time
# import sqlite3
# import gc
# from typing import List, Dict, Optional
# from concurrent.futures import ThreadPoolExecutor, TimeoutError
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# # Use __file__ if it's a .py, otherwise use cwd for notebook compatibility
# try:
#     DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# except NameError:
#     DISK_CACHE_FILE = os.path.join(os.getcwd(), "response_cache.db")

# MODEL_NAME = "google/gemma-3-1b-it"
# MAX_NEW_TOKENS = 128 # Kept at 128, we will just clean the output
# # TEMPERATURE = 0.0 # We will set this in the generate call
# # TOP_P = 1.0 # We will set this in the generate call
# DEVICE = "cpu"
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))
# if MAX_WORKERS == 0:
#     MAX_WORKERS = 1
    
# GENERATION_TIMEOUT = 30  # seconds per question

# # ---- Enhanced Subject Detection ----
# SUBJECT_KEYWORDS = {
#     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral",
#                 "derivative", "polynomial", "quadratic", "linear", "exponential", "logarithm",
#                 "trigonometric", "square root", "what is y"],
#     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
#                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
#     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century",
#                 "battle", "historical", "dynasty", "empire", "revolution", "independence", "colonial",
#                 "world war", "civilization"]
# }


# def detect_subject(question: str) -> str:
#     q_lower = question.lower()
#     for subject, keywords in SUBJECT_KEYWORDS.items():
#         if any(kw in q_lower for kw in keywords):
#             return subject
#     return ""


# # ---- Prompt Builder ----
# def build_prompt(question: str, subject_hint: str = "") -> str:
#     # A clear, direct prompt for instruction-tuned models.
#     # Asking for a concise answer helps prevent rambling.
#     if subject_hint:
#         return f"Question: {question}\nSubject: {subject_hint}\nAnswer (be concise):"
#     return f"Question: {question}\nAnswer (be concise):"


# # ---- Thread-Safe SQLite Cache ----
# class SQLiteCache:
#     """Thread-safe SQLite cache."""
    
#     def __init__(self, db_path: str):
#         self.db_path = db_path
#         self.lock = multiprocessing.Lock()
#         self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
#         self.conn.execute("PRAGMA journal_mode=WAL;") 
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         with self.lock:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None

#     def set(self, key: str, value: str):
#         with self.lock:
#             try:
#                 self.conn.execute(
#                     "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
#                     (key, value)
#                 )
#                 self.conn.commit()
#             except sqlite3.OperationalError as e:
#                 print(f"Cache write error: {e}")

#     def close(self):
#         with self.lock:
#             self.conn.close()


# # ---- Model Loader ----
# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name, 
#         cache_dir=cache_dir, 
#         low_cpu_mem_usage=True, 
#         torch_dtype=torch.float32
#     )
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model, 
#                 {torch.nn.Linear}, 
#                 dtype=torch.qint8
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}. Proceeding without it.")
#     return tokenizer, model


# # ---- Generate Answer with Timeout per Question ----
# def _generate_answer_no_signal(tokenizer, model, prompt: str) -> str:
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             # ---- KEY CHANGES HERE ----
#             do_sample=True,      # Enable sampling
#             temperature=0.01,    # Use a tiny temperature to break loops
#             top_p=1.0,           # Keep top_p, (not super relevant at temp=0.01)
#             # ---- END KEY CHANGES ----
#             eos_token_id=tokenizer.eos_token_id,
#             pad_token_id=tokenizer.eos_token_id
#         )
        
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     # Clean the output text
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
    
#     if text.startswith("Answer (be concise):"):
#         text = text[len("Answer (be concise):"):].strip()
#     elif text.startswith("Answer:"):
#         text = text[len("Answer:"):].strip()
        
#     # ---- AGGRESSIVE CLEANING ----
#     # Models often "ramble" after a double newline.
#     # We take only the first block of text.
#     text = text.split("\n\n")[0].strip()
    
#     # Also remove any hallucinated follow-up questions or answers
#     text = text.split("\nQuestion:")[0].strip()
#     text = text.split("\nAnswer:")[0].strip()
    
#     # Fix for Q4: remove "I am unable" artifacts
#     if "i am unable to answer" in text.lower():
#         text = text.split("i am unable to answer")[0].strip()
        
#     # Remove any stray LaTeX boxing
#     text = text.replace(r"$\boxed{", "").replace(r"}$", "")
        
#     return text.strip()


# def generate_with_timeout(tokenizer, model, prompt: str, timeout: int = GENERATION_TIMEOUT) -> str:
#     with ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt)
#         try:
#             return future.result(timeout=timeout)
#         except TimeoutError:
#             print(f"Timeout for prompt: {prompt[:50]}...")
#             return "Answer generation timeout - please try a simpler question."
#         except Exception as e:
#             print(f"Error during generation: {e}")
#             return "Error during answer generation."


# # ---- Single Question Processor ----
# def process_single_question(args) -> Dict:
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()
    
#     if not question_text:
#         return {"questionID": qid, "answer": "No question provided."}

#     cache_key = f"{MODEL_NAME}||{question_text[:1000]}"
    
#     # 1. Check cache
#     cached_answer = cache.get(cache_key)
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}

#     # 2. LLM Generation
#     subject = detect_subject(question_text)
#     prompt = build_prompt(question_text, subject_hint=subject)
#     answer_text = generate_with_timeout(tokenizer, model, prompt)

#     # 3. Post-process and cache
#     if len(answer_text) > 5000:
#         answer_text = answer_text[:5000]

#     cache.set(cache_key, answer_text)
#     return {"questionID": qid, "answer": answer_text}


# # ---- Main Pipeline Loader ----
# def loadPipeline():
#     print("Initializing pipeline...")
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
#     cache = SQLiteCache(DISK_CACHE_FILE)
#     print(f"Pipeline ready with {MAX_WORKERS} workers")

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
#         args_list = [(q, tokenizer, model, cache) for q in questions]
        
#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     print(f"Processed {i + 1}/{total_questions}...")
#                     gc.collect() 
                    
#         print(f"Completed all {total_questions} questions")
#         return results

#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
#     return pipeline

# # This allows the script to be run directly for testing
# if __name__ == "__main__":
#     print("Running local test...")
    
#     # Sample questions that were failing
#     test_questions = [
#         {"questionID": "test-algebra-1", "question": "Solve for x: 2x + 5 = 15"},
#         {"questionID": "test-algebra-2", "question": "Calculate: 3 * 4 + 2 * 5"},
#         {"questionID": "test-algebra-3", "question": "What is the square root of 144?"},
#         {"questionID": "test-algebra-4", "question": "If y = 2x + 3 and x = 5, what is y?"},
#         {"questionID": "test-geography-1", "question": "What is the capital of France?"},
#         {"questionID": "test-history-1", "question": "Who was the first President of the United States?"}
#     ]
    
#     # --- IMPORTANT ---
#     # Delete the cache file to force re-generation
#     if os.path.exists(DISK_CACHE_FILE):
#         print(f"Clearing old cache file: {DISK_CACHE_FILE}")
#         os.remove(DISK_CACHE_FILE)
    
#     pipeline = loadPipeline()
#     start_time = time.time()
#     results = pipeline(test_questions)
#     end_time = time.time()
    
#     print("\n--- Test Results ---")
#     for res in results:
#         q = next(item for item in test_questions if item["questionID"] == res["questionID"])
#         print(f"[ID: {res['questionID']}]")
#         print(f"  Q: {q['question']}")
#         print(f"  A: {res['answer']}")
#         print("-" * 20)
        
#     print(f"Total time: {end_time - start_time:.2f} seconds")
    
#     # Clean up
#     pipeline._cache.close()

# import os
# import re
# import time
# import sqlite3
# import gc
# from typing import List, Dict, Optional
# from concurrent.futures import ThreadPoolExecutor, TimeoutError
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# try:
#     DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# except NameError:
#     DISK_CACHE_FILE = os.path.join(os.getcwd(), "response_cache.db")

# MODEL_NAME = "google/gemma-3-1b-it"
# MAX_NEW_TOKENS = 128
# DEVICE = "cpu"
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))
# GENERATION_TIMEOUT = 30  # seconds per question

# # ---- Enhanced Subject Detection ----
# SUBJECT_KEYWORDS = {
#     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral",
#                 "derivative", "polynomial", "quadratic", "linear", "exponential", "logarithm",
#                 "trigonometric", "square root", "what is y"],
#     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
#                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
#     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century",
#                 "battle", "historical", "dynasty", "empire", "revolution", "independence", "colonial",
#                 "world war", "civilization"]
# }

# def detect_subject(question: str) -> str:
#     q_lower = question.lower()
#     for subject, keywords in SUBJECT_KEYWORDS.items():
#         if any(kw in q_lower for kw in keywords):
#             return subject
#     return ""

# # ---- Prompt Builder ----
# def build_prompt(question: str, subject_hint: str = "") -> str:
#     if subject_hint:
#         return f"Question: {question}\nSubject: {subject_hint}\nAnswer (final, concise):"
#     return f"Question: {question}\nAnswer (final, concise):"

# # ---- Thread-Safe SQLite Cache ----
# class SQLiteCache:
#     def __init__(self, db_path: str):
#         self.db_path = db_path
#         self.lock = multiprocessing.Lock()
#         self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
#         self.conn.execute("PRAGMA journal_mode=WAL;")
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         with self.lock:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None

#     def set(self, key: str, value: str):
#         with self.lock:
#             try:
#                 self.conn.execute("INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", (key, value))
#                 self.conn.commit()
#             except sqlite3.OperationalError as e:
#                 print(f"Cache write error: {e}")

#     def close(self):
#         with self.lock:
#             self.conn.close()

# # ---- Model Loader ----
# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         cache_dir=cache_dir,
#         low_cpu_mem_usage=True,
#         torch_dtype=torch.float32
#     )
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model,
#                 {torch.nn.Linear},
#                 dtype=torch.qint8
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}. Proceeding without it.")
#     return tokenizer, model

# # ---- Safe Math / Algebra Evaluator ----
# def eval_simple_math_or_assignment(question: str) -> Optional[str]:
#     # Handle numeric calculations
#     try:
#         # Extract simple numeric expressions
#         expr_candidates = re.findall(r"([0-9\.\s\+\-\*\/\^\%\(\)]+)", question)
#         for expr in reversed(expr_candidates):
#             expr_clean = expr.strip().replace("^", "**")
#             try:
#                 result = eval(expr_clean, {"__builtins__": None}, {})
#                 return str(result)
#             except:
#                 continue
#     except:
#         pass

#     # Handle simple algebra: e.g., y = 2*x + 3; x=5
#     assignments = dict(re.findall(r'([a-zA-Z]+)\s*=\s*([0-9\.\-]+)', question))
#     target_match = re.search(r'what is ([a-zA-Z]+)\??', question.lower())
#     if target_match:
#         target_var = target_match.group(1)
#         expr_match = re.search(rf'{target_var}\s*=\s*([0-9x\+\-\*\/\(\) ]+)', question)
#         if expr_match:
#             expr = expr_match.group(1)
#             for var, val in assignments.items():
#                 expr = re.sub(rf'\b{var}\b', val, expr)
#             try:
#                 return str(eval(expr, {"__builtins__": None}, {}))
#             except:
#                 return None
#     return None

# # ---- Clean LLM output ----
# def clean_answer(text: str) -> str:
#     text = text.strip()
#     # Take only first block and line
#     text = text.split("\n\n")[0]
#     text = text.split("\n")[0]
#     # Remove LaTeX boxes and repeated "Answer"
#     text = text.replace(r"$\boxed{", "").replace(r"}$", "")
#     text = re.sub(r'(?i)i am unable.*', '', text)
#     # Remove non-printable / strange unicode
#     text = re.sub(r'[^\x00-\x7F]+','', text)
#     return text.strip()

# # ---- Generate Answer with Timeout ----
# def _generate_answer_no_signal(tokenizer, model, prompt: str) -> str:
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             do_sample=True,
#             temperature=0.01,
#             top_p=1.0,
#             eos_token_id=tokenizer.eos_token_id,
#             pad_token_id=tokenizer.eos_token_id
#         )
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
#     # Strip prompt prefix
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
#     # Aggressive cleaning
#     return clean_answer(text)

# def generate_with_timeout(tokenizer, model, prompt: str, timeout: int = GENERATION_TIMEOUT) -> str:
#     with ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt)
#         try:
#             return future.result(timeout=timeout)
#         except TimeoutError:
#             return "Answer generation timeout - please try a simpler question."
#         except Exception as e:
#             print(f"Error during generation: {e}")
#             return "Error during answer generation."

# # ---- Single Question Processor ----
# def process_single_question(args) -> Dict:
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()

#     if not question_text:
#         return {"questionID": qid, "answer": "No question provided."}

#     cache_key = f"{MODEL_NAME}||{question_text[:1000]}"
#     cached_answer = cache.get(cache_key)
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}

#     # 1. Try simple math / algebra first
#     answer_text = eval_simple_math_or_assignment(question_text)

#     # 2. Otherwise call LLM
#     if answer_text is None:
#         subject = detect_subject(question_text)
#         prompt = build_prompt(question_text, subject_hint=subject)
#         answer_text = generate_with_timeout(tokenizer, model, prompt)

#     # 3. Ensure length constraint and clean
#     if len(answer_text) > 5000:
#         answer_text = answer_text[:5000]
#     answer_text = clean_answer(answer_text)

#     # 4. Cache and return
#     cache.set(cache_key, answer_text)
#     return {"questionID": qid, "answer": answer_text}

# # ---- Main Pipeline Loader ----
# def loadPipeline():
#     print("Initializing pipeline...")
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
#     cache = SQLiteCache(DISK_CACHE_FILE)
#     print(f"Pipeline ready with {MAX_WORKERS} workers")

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
#         args_list = [(q, tokenizer, model, cache) for q in questions]

#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     print(f"Processed {i + 1}/{total_questions}...")
#                     gc.collect()
#         print(f"Completed all {total_questions} questions")
#         return results

#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
#     return pipeline

# # ---- Local Test ----
# if __name__ == "__main__":
#     print("Running local test...")

#     test_questions = [
#         {"questionID": "test-algebra-1", "question": "Solve for x: 2x + 5 = 15"},
#         {"questionID": "test-algebra-2", "question": "Calculate: 3 * 4 + 2 * 5"},
#         {"questionID": "test-algebra-3", "question": "What is the square root of 144?"},
#         {"questionID": "test-algebra-4", "question": "If y = 2x + 3 and x = 5, what is y?"},
#         {"questionID": "test-geography-1", "question": "What is the capital of France?"},
#         {"questionID": "test-history-1", "question": "Who was the first President of the United States?"}
#     ]

#     if os.path.exists(DISK_CACHE_FILE):
#         os.remove(DISK_CACHE_FILE)

#     pipeline = loadPipeline()
#     start_time = time.time()
#     results = pipeline(test_questions)
#     end_time = time.time()

#     print("\n--- Test Results ---")
#     for res in results:
#         q = next(item for item in test_questions if item["questionID"] == res["questionID"])
#         print(f"[ID: {res['questionID']}]")
#         print(f"  Q: {q['question']}")
#         print(f"  A: {res['answer']}")
#         print("-" * 40)

#     print(f"Total time: {end_time - start_time:.2f} seconds")
#     pipeline._cache.close()

# import os
# import time
# import sqlite3
# import gc
# from typing import List, Dict, Optional
# from concurrent.futures import ThreadPoolExecutor, TimeoutError
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# # Use __file__ if it's a .py, otherwise use cwd for notebook compatibility
# try:
#     DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# except NameError:
#     DISK_CACHE_FILE = os.path.join(os.getcwd(), "response_cache.db")

# MODEL_NAME = "google/gemma-3-1b-it"
# MAX_NEW_TOKENS = 128 # Max tokens for the answer
# DEVICE = "cpu"
# # Set a reasonable number of workers for parallel processing
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))
# if MAX_WORKERS == 0:
#     MAX_WORKERS = 1
    
# GENERATION_TIMEOUT = 30  # seconds per question

# # ---- Enhanced Subject Detection ----
# # This helps build a better prompt for the LLM
# SUBJECT_KEYWORDS = {
#     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral",
#                 "derivative", "polynomial", "quadratic", "linear", "exponential", "logarithm",
#                 "trigonometric", "square root", "what is y"],
#     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
#                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
#     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century",
#                 "battle", "historical", "dynasty", "empire", "revolution", "independence", "colonial",
#                 "world war", "civilization"]
# }


# def detect_subject(question: str) -> str:
#     q_lower = question.lower()
#     for subject, keywords in SUBJECT_KEYWORDS.items():
#         if any(kw in q_lower for kw in keywords):
#             return subject
#     return ""


# # ---- Prompt Builder ----
# def build_prompt(question: str, subject_hint: str = "") -> str:
#     # A clear, direct prompt for instruction-tuned models.
#     # Asking for a concise answer helps prevent rambling.
#     if subject_hint:
#         return f"Question: {question}\nSubject: {subject_hint}\nAnswer (be concise):"
#     return f"Question: {question}\nAnswer (be concise):"


# # ---- Thread-Safe SQLite Cache ----
# class SQLiteCache:
#     """Thread-safe SQLite cache."""
    
#     def __init__(self, db_path: str):
#         self.db_path = db_path
#         self.lock = multiprocessing.Lock()
#         # Connect with a timeout and WAL mode for better concurrency
#         self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
#         self.conn.execute("PRAGMA journal_mode=WAL;") 
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         with self.lock:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None

#     def set(self, key: str, value: str):
#         with self.lock:
#             try:
#                 self.conn.execute(
#                     "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
#                     (key, value)
#                 )
#                 self.conn.commit()
#             except sqlite3.OperationalError as e:
#                 print(f"Cache write error: {e}")

#     def close(self):
#         with self.lock:
#             self.conn.close()


# # ---- Model Loader ----
# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name, 
#         cache_dir=cache_dir, 
#         low_cpu_mem_usage=True, 
#         torch_dtype=torch.float32 # Use float32 for CPU quantization
#     )
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model, 
#                 {torch.nn.Linear}, # Quantize Linear layers
#                 dtype=torch.qint8   # 8-bit integer
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}. Proceeding without it.")
#     return tokenizer, model


# # ---- Generate Answer with Timeout per Question ----
# def _generate_answer_no_signal(tokenizer, model, prompt: str) -> str:
#     # Tokenize the prompt
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    
#     # Generate the response
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             # Use sampling with a very low temperature to prevent
#             # greedy-decoding loops and get correct answers.
#             do_sample=True,
#             temperature=0.01, # Just enough randomness to avoid loops
#             top_p=1.0,
#             eos_token_id=tokenizer.eos_token_id,
#             pad_token_id=tokenizer.eos_token_id
#         )
        
#     # Decode the output, skipping special tokens
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     # --- Clean the output text ---
    
#     # 1. Remove the prompt
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
    
#     # 2. Remove any prompt-related artifacts
#     if text.startswith("Answer (be concise):"):
#         text = text[len("Answer (be concise):"):].strip()
#     elif text.startswith("Answer:"):
#         text = text[len("Answer:"):].strip()
        
#     # 3. Aggressively clean up "rambling"
#     # Models often ramble after a double newline.
#     # We take only the first block of text.
#     text = text.split("\n\n")[0].strip()
    
#     # 4. Remove any hallucinated follow-up questions
#     text = text.split("\nQuestion:")[0].strip()
#     text = text.split("\nAnswer:")[0].strip()
    
#     # 5. Remove any "I am unable to answer" artifacts
#     if "i am unable to answer" in text.lower():
#         text = text.split("i am unable to answer")[0].strip()
        
#     # 6. Remove any stray LaTeX boxing
#     text = text.replace(r"$\boxed{", "").replace(r"}$", "")
        
#     return text.strip()


# def generate_with_timeout(tokenizer, model, prompt: str, timeout: int = GENERATION_TIMEOUT) -> str:
#     with ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt)
#         try:
#             return future.result(timeout=timeout)
#         except TimeoutError:
#             print(f"Timeout for prompt: {prompt[:50]}...")
#             return "Answer generation timeout - please try a simpler question."
#         except Exception as e:
#             print(f"Error during generation: {e}")
#             return "Error during answer generation."


# # ---- Single Question Processor ----
# def process_single_question(args) -> Dict:
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()
    
#     if not question_text:
#         return {"questionID": qid, "answer": "No question provided."}

#     # Use the model name in the cache key to avoid conflicts
#     cache_key = f"{MODEL_NAME}||{question_text[:1000]}"
    
#     # 1. Check cache
#     cached_answer = cache.get(cache_key)
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}

#     # 2. LLM Generation
#     # The math shortcut has been completely removed.
#     # All questions now go to the LLM.
#     subject = detect_subject(question_text)
#     prompt = build_prompt(question_text, subject_hint=subject)
#     answer_text = generate_with_timeout(tokenizer, model, prompt)

#     # 3. Post-process and cache
#     if len(answer_text) > 5000: # Enforce max length
#         answer_text = answer_text[:5000]

#     cache.set(cache_key, answer_text)
#     return {"questionID": qid, "answer": answer_text}


# # ---- Main Pipeline Loader ----
# def loadPipeline():
#     """Loads the model, tokenizer, and cache, and returns the pipeline function."""
#     print("Initializing pipeline...")
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
#     cache = SQLiteCache(DISK_CACHE_FILE)
#     print(f"Pipeline ready with {MAX_WORKERS} workers")

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         """
#         The main pipeline function.
#         Takes a list of questions and returns a list of answers.
#         """
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
#         args_list = [(q, tokenizer, model, cache) for q in questions]
        
#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             # Use executor.map for simplicity and order preservation
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
#                 # Add logging for large jobs
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     print(f"Processed {i + 1}/{total_questions} questions...")
#                     gc.collect() # Collect garbage periodically on large runs
                    
#         print(f"Completed all {total_questions} questions")
#         return results

#     # Attach components to the pipeline object for potential inspection
#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
#     return pipeline

# # This allows the script to be run directly for testing
# if __name__ == "__main__":
#     print("Running local test...")
    
#     # Sample questions that were failing
#     test_questions = [
#         {"questionID": "test-algebra-1", "question": "Solve for x: 2x + 5 = 15"},
#         {"questionID": "test-algebra-2", "question": "Calculate: 3 * 4 + 2 * 5"},
#         {"questionID": "test-algebra-3", "question": "What is the square root of 144?"},
#         {"questionID": "test-algebra-4", "question": "If y = 2x + 3 and x = 5, what is y?"},
#         {"questionID": "test-geography-1", "question": "What is the capital of France?"},
#         {"questionID": "test-history-1", "question": "Who was the first President of the United States?"}
#     ]
    
#     # --- IMPORTANT ---
#     # Delete the cache file to force re-generation
#     if os.path.exists(DISK_CACHE_FILE):
#         print(f"Clearing old cache file: {DISK_CACHE_FILE}")
#         os.remove(DISK_CACHE_FILE)
    
#     pipeline = loadPipeline()
#     start_time = time.time()
#     results = pipeline(test_questions)
#     end_time = time.time()
    
#     print("\n--- Test Results ---")
#     for res in results:
#         q = next(item for item in test_questions if item["questionID"] == res["questionID"])
#         print(f"[ID: {res['questionID']}]")
#         print(f"  Q: {q['question']}")
#         print(f"  A: {res['answer']}")
#         print("-" * 20)
        
#     print(f"Total time: {end_time - start_time:.2f} seconds")
    
#     # Clean up
#     pipeline._cache.close()
#     print("Test complete.")

# import os
# import time
# import sqlite3
# import gc
# import re
# from typing import List, Dict, Optional
# from concurrent.futures import ThreadPoolExecutor, TimeoutError
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# # Use __file__ if it's a .py, otherwise use cwd for notebook compatibility
# try:
#     DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# except NameError:
#     DISK_CACHE_FILE = os.path.join(os.getcwd(), "response_cache.db")

# MODEL_NAME = "google/gemma-3-1b-it"
# MAX_NEW_TOKENS = 150  # Increased slightly to allow for step-by-step reasoning
# DEVICE = "cpu"
# # Set a reasonable number of workers for parallel processing
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))
# if MAX_WORKERS == 0:
#     MAX_WORKERS = 1
    
# GENERATION_TIMEOUT = 30  # seconds per question

# # ---- Enhanced Subject Detection ----
# SUBJECT_KEYWORDS = {
#     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral",
#                 "derivative", "polynomial", "quadratic", "linear", "exponential", "logarithm",
#                 "trigonometric", "square root", "what is y", "if y =", "if x ="],
#     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
#                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
#     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century",
#                 "battle", "historical", "dynasty", "empire", "revolution", "independence", "colonial",
#                 "world war", "civilization"]
# }


# def detect_subject(question: str) -> str:
#     """Detect the subject of a question based on keywords."""
#     q_lower = question.lower()
#     for subject, keywords in SUBJECT_KEYWORDS.items():
#         if any(kw in q_lower for kw in keywords):
#             return subject
#     return "Unknown"


# # ---- Simple Math Solver ----
# def try_simple_math(question: str) -> Optional[str]:
#     """Handle simple arithmetic expressions symbolically."""
#     try:
#         q_lower = question.lower().strip()
        
#         # Pattern: "Calculate: X op Y op Z"
#         if "calculate:" in q_lower or "calculate " in q_lower:
#             # Extract the expression after "calculate"
#             expr = re.split(r'calculate\s*:?\s*', q_lower)[-1].strip()
#             # Remove any trailing question marks
#             expr = expr.rstrip('?').strip()
            
#             # Only allow safe mathematical operations
#             # Replace common written operators
#             expr = expr.replace('x', '*').replace('×', '*').replace('÷', '/')
            
#             # Validate that expression only contains numbers and operators
#             if re.match(r'^[\d\s\+\-\*/\(\)\.]+$', expr):
#                 # Safe eval with no builtins
#                 result = eval(expr, {"__builtins__": {}}, {})
#                 return str(result)
        
#         # Pattern: "What is X + Y" or "What is X * Y"
#         if q_lower.startswith("what is "):
#             expr = q_lower.replace("what is ", "").strip().rstrip('?').strip()
#             expr = expr.replace('x', '*').replace('×', '*').replace('÷', '/')
            
#             if re.match(r'^[\d\s\+\-\*/\(\)\.]+$', expr):
#                 result = eval(expr, {"__builtins__": {}}, {})
#                 return str(result)
                
#     except Exception as e:
#         # If anything fails, return None and let the LLM handle it
#         pass
    
#     return None


# # ---- Enhanced Prompt Builder ----
# def build_prompt(question: str, subject_hint: str = "") -> str:
#     """Build a structured prompt with few-shot examples based on subject."""
    
#     # Math/Algebra questions get step-by-step examples
#     if "Algebra" in subject_hint or any(kw in question.lower() for kw in 
#         ["solve", "calculate", "what is", "if y", "if x", "square root"]):
#         return f"""Answer the following math question step by step. Show your work clearly and provide the final answer.

# Example 1:
# Question: Solve for x: 2x + 5 = 15
# Answer: 
# 2x + 5 = 15
# 2x = 15 - 5
# 2x = 10
# x = 5

# Example 2:
# Question: Calculate: 3 * 4 + 2 * 5
# Answer:
# First: 3 * 4 = 12
# Second: 2 * 5 = 10
# Then: 12 + 10 = 22
# Final answer: 22

# Example 3:
# Question: If y = 2x + 3 and x = 5, what is y?
# Answer:
# y = 2x + 3
# y = 2(5) + 3
# y = 10 + 3
# y = 13

# Question: {question}
# Answer:"""
    
#     # Geography questions get direct factual prompts
#     elif "Geography" in subject_hint:
#         return f"""Answer this geography question with a direct, factual response.

# Example:
# Question: What is the capital of France?
# Answer: The capital of France is Paris.

# Question: {question}
# Answer:"""
    
#     # History questions get direct factual prompts
#     elif "History" in subject_hint:
#         return f"""Answer this history question with a direct, factual response.

# Example:
# Question: Who was the first President of the United States?
# Answer: The first President of the United States was George Washington.

# Question: {question}
# Answer:"""
    
#     # General questions
#     else:
#         return f"""Answer the following question clearly and concisely.

# Question: {question}
# Answer:"""


# # ---- Answer Extraction ----
# def extract_final_answer(text: str, question: str) -> str:
#     """Extract the most relevant answer from generated text."""
    
#     # Remove any leaked prompt
#     if "Question:" in text:
#         parts = text.split("Question:")
#         # Take the part before any new question appears
#         text = parts[0] if parts else text
    
#     if "Answer:" in text:
#         text = text.split("Answer:")[-1]
    
#     # Split into lines
#     lines = [line.strip() for line in text.split('\n') if line.strip()]
    
#     # For math questions, look for the final answer
#     if any(kw in question.lower() for kw in ["solve", "calculate", "what is", "if", "square root"]):
#         # Look for "Final answer:" or similar patterns
#         for i, line in enumerate(lines):
#             if any(phrase in line.lower() for phrase in ["final answer", "answer is", "therefore", "thus", "so"]):
#                 # Extract everything after these phrases
#                 for phrase in ["final answer:", "answer is", "therefore", "thus", "so"]:
#                     if phrase in line.lower():
#                         answer = line.lower().split(phrase)[-1].strip()
#                         # Clean up the answer
#                         answer = answer.rstrip('.').strip()
#                         if answer:
#                             return answer
        
#         # Look for equation results (e.g., "x = 5" or "y = 13")
#         for line in reversed(lines):  # Start from the end
#             if '=' in line:
#                 parts = line.split('=')
#                 if len(parts) >= 2:
#                     answer = parts[-1].strip()
#                     # Remove any trailing periods or extra text
#                     answer = answer.split('.')[0].strip()
#                     answer = answer.split()[0] if answer.split() else answer  # Take first word
#                     # Check if it's a reasonable answer (number or simple expression)
#                     if answer and (answer.replace('.', '').replace('-', '').isdigit() or len(answer) < 20):
#                         return answer
        
#         # If we have multiple calculation lines, try to find the last numerical result
#         for line in reversed(lines):
#             # Look for lines that are just numbers or simple answers
#             clean_line = line.rstrip('.').strip()
#             if clean_line and (clean_line.replace('.', '').replace('-', '').isdigit() or 
#                               len(clean_line.split()) <= 3):
#                 return clean_line
    
#     # For non-math questions, take the first substantial sentence
#     if lines:
#         # Skip very short lines (likely artifacts)
#         for line in lines:
#             if len(line) > 10:
#                 return line
#         # If all lines are short, return the first one
#         return lines[0]
    
#     return text.strip()


# # ---- Answer Validation ----
# def validate_answer(answer: str, question: str) -> str:
#     """Validate and clean the answer to remove repetition and artifacts."""
    
#     if not answer:
#         return "Unable to generate answer."
    
#     # Check for repetitive patterns
#     words = answer.split()
#     if len(words) > 10:
#         # Check if the same phrase repeats multiple times
#         for phrase_len in [4, 3, 2]:  # Check different phrase lengths
#             for i in range(len(words) - phrase_len):
#                 phrase = ' '.join(words[i:i+phrase_len])
#                 count = answer.count(phrase)
#                 if count > 2:  # If phrase repeats more than twice
#                     # Truncate at first occurrence
#                     idx = answer.find(phrase) + len(phrase)
#                     answer = answer[:idx]
#                     break
    
#     # Ensure reasonable length (not too long)
#     if len(answer) > 500:
#         sentences = answer.split('.')
#         answer = '. '.join(sentences[:2])
#         if not answer.endswith('.'):
#             answer += '.'
    
#     # Remove obvious artifacts
#     answer = answer.replace('...', '')
    
#     # Remove excessive whitespace
#     answer = ' '.join(answer.split())
    
#     # Remove trailing incomplete sentences for long answers
#     if len(answer) > 100 and not answer.endswith(('.', '!', '?')):
#         # Find the last sentence-ending punctuation
#         last_period = max(answer.rfind('.'), answer.rfind('!'), answer.rfind('?'))
#         if last_period > 50:  # Only if we have substantial content before it
#             answer = answer[:last_period + 1]
    
#     return answer.strip()


# # ---- Thread-Safe SQLite Cache ----
# class SQLiteCache:
#     """Thread-safe SQLite cache."""
    
#     def __init__(self, db_path: str):
#         self.db_path = db_path
#         self.lock = multiprocessing.Lock()
#         # Connect with a timeout and WAL mode for better concurrency
#         self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
#         self.conn.execute("PRAGMA journal_mode=WAL;") 
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         with self.lock:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None

#     def set(self, key: str, value: str):
#         with self.lock:
#             try:
#                 self.conn.execute(
#                     "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
#                     (key, value)
#                 )
#                 self.conn.commit()
#             except sqlite3.OperationalError as e:
#                 print(f"Cache write error: {e}")

#     def close(self):
#         with self.lock:
#             self.conn.close()


# # ---- Model Loader ----
# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name, 
#         cache_dir=cache_dir, 
#         low_cpu_mem_usage=True, 
#         torch_dtype=torch.float32
#     )
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model, 
#                 {torch.nn.Linear},
#                 dtype=torch.qint8
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}. Proceeding without it.")
#     return tokenizer, model


# # ---- Generate Answer with Improved Parameters ----
# def _generate_answer_no_signal(tokenizer, model, prompt: str, question: str) -> str:
#     """Generate answer with improved sampling parameters to prevent repetition."""
    
#     # Tokenize the prompt
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    
#     # Generate with improved parameters
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             do_sample=True,
#             temperature=0.3,           # Increased for better diversity
#             top_p=0.9,                 # Nucleus sampling
#             top_k=50,                  # Top-k sampling
#             repetition_penalty=1.2,    # Penalize repetition
#             no_repeat_ngram_size=3,    # Prevent 3-gram repetition
#             eos_token_id=tokenizer.eos_token_id,
#             pad_token_id=tokenizer.eos_token_id
#         )
        
#     # Decode the output
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     # Remove the prompt if it's in the output
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
    
#     # Extract the final answer intelligently
#     text = extract_final_answer(text, question)
    
#     return text.strip()


# def generate_with_timeout(tokenizer, model, prompt: str, question: str, 
#                          timeout: int = GENERATION_TIMEOUT) -> str:
#     """Generate answer with timeout protection."""
#     with ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt, question)
#         try:
#             return future.result(timeout=timeout)
#         except TimeoutError:
#             print(f"Timeout for prompt: {prompt[:50]}...")
#             return "Answer generation timeout - please try a simpler question."
#         except Exception as e:
#             print(f"Error during generation: {e}")
#             return "Error during answer generation."


# # ---- Single Question Processor ----
# def process_single_question(args) -> Dict:
#     """Process a single question through the pipeline."""
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()
    
#     if not question_text:
#         return {"questionID": qid, "answer": "No question provided."}

#     # Use the model name in the cache key
#     cache_key = f"{MODEL_NAME}||v2||{question_text[:1000]}"  # v2 for new implementation
    
#     # 1. Check cache
#     cached_answer = cache.get(cache_key)
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}

#     # 2. Try simple math solver first for arithmetic
#     simple_answer = try_simple_math(question_text)
#     if simple_answer:
#         cache.set(cache_key, simple_answer)
#         return {"questionID": qid, "answer": simple_answer}

#     # 3. LLM Generation with enhanced prompting
#     subject = detect_subject(question_text)
#     prompt = build_prompt(question_text, subject_hint=subject)
#     answer_text = generate_with_timeout(tokenizer, model, prompt, question_text)

#     # 4. Validate and clean the answer
#     answer_text = validate_answer(answer_text, question_text)

#     # 5. Enforce max length
#     if len(answer_text) > 5000:
#         answer_text = answer_text[:5000]

#     # 6. Cache and return
#     cache.set(cache_key, answer_text)
#     return {"questionID": qid, "answer": answer_text}


# # ---- Main Pipeline Loader ----
# def loadPipeline():
#     """Loads the model, tokenizer, and cache, and returns the pipeline function."""
#     print("Initializing enhanced pipeline...")
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
#     cache = SQLiteCache(DISK_CACHE_FILE)
#     print(f"Pipeline ready with {MAX_WORKERS} workers")

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         """
#         The main pipeline function.
#         Takes a list of questions and returns a list of answers.
#         """
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
#         args_list = [(q, tokenizer, model, cache) for q in questions]
        
#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
#                 # Add logging for large jobs
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     print(f"Processed {i + 1}/{total_questions} questions...")
#                     gc.collect()
                    
#         print(f"Completed all {total_questions} questions")
#         return results

#     # Attach components for inspection
#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
#     return pipeline


# # ---- Main Test Section ----
# if __name__ == "__main__":
#     print("Running enhanced local test...")
    
#     # Comprehensive test questions
#     test_questions = [
#         {"questionID": "test-algebra-1", "question": "Solve for x: 2x + 5 = 15"},
#         {"questionID": "test-algebra-2", "question": "Calculate: 3 * 4 + 2 * 5"},
#         {"questionID": "test-algebra-3", "question": "What is the square root of 144?"},
#         {"questionID": "test-algebra-4", "question": "If y = 2x + 3 and x = 5, what is y?"},
#         {"questionID": "test-algebra-5", "question": "What is 15 + 27?"},
#         {"questionID": "test-geography-1", "question": "What is the capital of France?"},
#         {"questionID": "test-geography-2", "question": "Which continent is Egypt located on?"},
#         {"questionID": "test-history-1", "question": "Who was the first President of the United States?"},
#         {"questionID": "test-history-2", "question": "In what year did World War II end?"},
#         {"questionID": "test-general-1", "question": "What is the largest planet in our solar system?"}
#     ]
    
#     # Clear old cache to test new implementation
#     if os.path.exists(DISK_CACHE_FILE):
#         print(f"Clearing old cache file: {DISK_CACHE_FILE}")
#         os.remove(DISK_CACHE_FILE)
    
#     pipeline = loadPipeline()
#     start_time = time.time()
#     results = pipeline(test_questions)
#     end_time = time.time()
    
#     print("\n" + "="*80)
#     print("ENHANCED TEST RESULTS")
#     print("="*80)
    
#     for res in results:
#         q = next(item for item in test_questions if item["questionID"] == res["questionID"])
#         print(f"\n[ID: {res['questionID']}]")
#         print(f"  Q: {q['question']}")
#         print(f"  A: {res['answer']}")
#         print(f"  Length: {len(res['answer'])} chars")
#         print("-" * 80)
    
#     print(f"\n⏱️  Total time: {end_time - start_time:.2f} seconds")
#     print(f"⏱️  Average per question: {(end_time - start_time) / len(test_questions):.2f} seconds")
    
#     # Clean up
#     pipeline._cache.close()
#     print("\n✅ Enhanced test complete!")

# import os
# import time
# import sqlite3
# import gc
# import re
# from typing import List, Dict, Optional
# from concurrent.futures import ThreadPoolExecutor, TimeoutError
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# try:
#     DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# except NameError:
#     DISK_CACHE_FILE = os.path.join(os.getcwd(), "response_cache.db")

# MODEL_NAME = "google/gemma-3-1b-it"
# MAX_NEW_TOKENS = 30  # Reduced for faster generation
# DEVICE = "cpu"
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))
# if MAX_WORKERS == 0:
#     MAX_WORKERS = 1
    
# GENERATION_TIMEOUT = 200


# SUBJECT_KEYWORDS = {
#     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral",
#                 "derivative", "polynomial", "quadratic", "linear", "exponential", "logarithm",
#                 "trigonometric", "square root", "what is y", "if y =", "if x ="],
#     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
#                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
#     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century",
#                 "battle", "historical", "dynasty", "empire", "revolution", "independence", "colonial",
#                 "world war", "civilization"]
# }


# def detect_subject(question: str) -> str:
#     """Detect the subject of a question based on keywords."""
#     q_lower = question.lower()
#     for subject, keywords in SUBJECT_KEYWORDS.items():
#         if any(kw in q_lower for kw in keywords):
#             return subject
#     return "Unknown"


# # ---- Simple Math Solver ----
# # def try_simple_math(question: str) -> Optional[str]:
# #     """Handle simple arithmetic expressions symbolically."""
# #     try:
# #         q_lower = question.lower().strip()
        
# #         # Pattern: "Calculate: X op Y op Z"
# #         if "calculate:" in q_lower or "calculate " in q_lower:
# #             expr = re.split(r'calculate\s*:?\s*', q_lower)[-1].strip()
# #             expr = expr.rstrip('?').strip()
            
# #             # Replace common written operators
# #             expr = expr.replace('x', '*').replace('×', '*').replace('÷', '/')
            
# #             # Validate that expression only contains numbers and operators
# #             if re.match(r'^[\d\s\+\-\*/\(\)\.]+$', expr):
# #                 result = eval(expr, {"__builtins__": {}}, {})
# #                 return str(result)
        
# #         # Pattern: "What is X + Y" or "What is X * Y"
# #         if q_lower.startswith("what is ") and any(op in q_lower for op in ['+', '-', '*', '/', 'x']):
# #             expr = q_lower.replace("what is ", "").strip().rstrip('?').strip()
# #             expr = expr.replace('x', '*').replace('×', '*').replace('÷', '/')
            
# #             if re.match(r'^[\d\s\+\-\*/\(\)\.]+$', expr):
# #                 result = eval(expr, {"__builtins__": {}}, {})
# #                 return str(result)
                
# #     except Exception:
# #         pass
    
# #     return None

# def build_prompt(question: str, subject_hint: str = "") -> str:
#     """Build concise prompts that are fast to process."""
    
#     # For math/algebra: Use ONE concise example only
#     if "Algebra" in subject_hint or any(kw in question.lower() for kw in 
#         ["solve", "calculate", "what is", "if y", "if x", "square root"]):
#         return f"""Solve step-by-step:

# Example: If x = 3, what is 2x + 5?
# Answer: 2(3) + 5 = 6 + 5 = 11

# Question: {question}
# Answer:"""
    
#     elif "Geography" in subject_hint:
#         return f"""Answer directly and factually:

# Example: What is the capital city of Ireland?
# Answer: Dublin.

# Question: {question}
# Answer:"""
    
#     elif "History" in subject_hint:
#         return f"""Answer directly and factually:
# Example: Who was the first President of America?
# Answer: George Washington.

# Question: {question}
# Answer:"""
    
#     else:
#         return f"""Question: {question}
# Answer concisely:"""


# # def extract_final_answer(text: str, question: str) -> str:
# #     """Extract the most relevant answer from generated text."""
    
# #     if "Question:" in text:
# #         text = text.split("Question:")[0]
# #     if "Answer:" in text:
# #         text = text.split("Answer:")[-1]
    
# #     # Clean up common artifacts
# #     text = text.split("\n\n")[0]  # Take first paragraph
    
# #     lines = [line.strip() for line in text.split('\n') if line.strip()]
    
# #     # For math questions
# #     if any(kw in question.lower() for kw in ["solve", "calculate", "what is", "if", "square root"]):
# #         # Look for final answer patterns
# #         for line in reversed(lines):
# #             # Check for "= X" pattern at end of line
# #             if '=' in line:
# #                 parts = line.split('=')
# #                 if len(parts) >= 2:
# #                     answer = parts[-1].strip()
# #                     answer = answer.split()[0] if answer.split() else answer
# #                     if answer and (answer.replace('.', '').replace('-', '').isdigit() or len(answer) < 20):
# #                         return answer
        
# #         # Check for explicit answer statements
# #         for line in reversed(lines):
# #             if any(phrase in line.lower() for phrase in ["answer is", "equals", "result is"]):
# #                 for phrase in ["answer is", "equals", "result is"]:
# #                     if phrase in line.lower():
# #                         answer = line.lower().split(phrase)[-1].strip()
# #                         answer = answer.rstrip('.').strip()
# #                         answer = answer.split()[0] if answer.split() else answer
# #                         if answer:
# #                             return answer
        
# #         # Return last substantive line for math
# #         for line in reversed(lines):
# #             clean_line = line.rstrip('.').strip()
# #             if clean_line and len(clean_line) < 50:
# #                 return clean_line
    
# #     # For non-math, return first good sentence
# #     if lines:
# #         for line in lines:
# #             if len(line) > 10:
# #                 return line
# #         return lines[0]
    
# #     return text.strip()


# # ---- Answer Validation ----
# def validate_answer(answer: str, question: str) -> str:
#     """Validate and clean the answer."""
    
#     if not answer:
#         return "Unable to generate answer."
    
#     # Remove repetitive patterns
#     words = answer.split()
#     if len(words) > 8:
#         for phrase_len in [4, 3]:
#             for i in range(len(words) - phrase_len):
#                 phrase = ' '.join(words[i:i+phrase_len])
#                 if answer.count(phrase) > 2:
#                     idx = answer.find(phrase) + len(phrase)
#                     answer = answer[:idx]
#                     break
    
#     # Truncate if too long
#     if len(answer) > 300:
#         sentences = answer.split('.')
#         answer = '. '.join(sentences[:2])
#         if not answer.endswith('.'):
#             answer += '.'
    
#     answer = answer.replace('...', '').strip()
#     answer = ' '.join(answer.split())
    
#     return answer.strip()


# # ---- Thread-Safe SQLite Cache ----
# class SQLiteCache:
#     """Thread-safe SQLite cache."""
    
#     def __init__(self, db_path: str):
#         self.db_path = db_path
#         self.lock = multiprocessing.Lock()
#         self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
#         self.conn.execute("PRAGMA journal_mode=WAL;") 
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         with self.lock:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None

#     def set(self, key: str, value: str):
#         with self.lock:
#             try:
#                 self.conn.execute(
#                     "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
#                     (key, value)
#                 )
#                 self.conn.commit()
#             except sqlite3.OperationalError as e:
#                 print(f"Cache write error: {e}")

#     def close(self):
#         with self.lock:
#             self.conn.close()


# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name, 
#         cache_dir=cache_dir, 
#         low_cpu_mem_usage=True, 
#         torch_dtype=torch.float32
#     )
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model, 
#                 {torch.nn.Linear},
#                 dtype=torch.qint8
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}. Proceeding without it.")
#     return tokenizer, model


# def _generate_answer_no_signal(tokenizer, model, prompt: str, question: str) -> str:
#     """Generate answer with balanced parameters."""
    
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1000).to(DEVICE)
    
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             do_sample=False,
#             temperature=0.0,
#             top_p=1,
#             top_k=1,
#             repetition_penalty=1,
#             no_repeat_ngram_size=3
#             # eos_token_id=tokenizer.eos_token_id,
#             # pad_token_id=tokenizer.eos_token_id
#         )
        
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
    
#     # Extract answer
#     # text = extract_final_answer(text, question)
    
#     return text.strip()


# def generate_with_timeout(tokenizer, model, prompt: str, question: str, 
#                          timeout: int = GENERATION_TIMEOUT) -> str:
#     """Generate answer with timeout protection."""
#     with ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt, question)
#         try:
#             return future.result(timeout=timeout)
#         except TimeoutError:
#             print(f"Timeout for question: {question[:60]}...")
#             return "Answer generation timeout."
#         except Exception as e:
#             print(f"Error during generation: {e}")
#             return "Error during answer generation."


# def process_single_question(args) -> Dict:
#     """Process a single question through the pipeline."""
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()
    
#     if not question_text:
#         return {"questionID": qid, "answer": "No question provided."}

#     cache_key = f"{MODEL_NAME}||v3||{question_text[:1000]}"  # v3 for optimized version
    
#     # 1. Check cache
#     cached_answer = cache.get(cache_key)
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}

#     # # 2. Try simple math solver first
#     # simple_answer = try_simple_math(question_text)
#     # if simple_answer:
#     #     cache.set(cache_key, simple_answer)
#     #     return {"questionID": qid, "answer": simple_answer}

#     # 3. LLM Generation
#     subject = detect_subject(question_text)
#     prompt = build_prompt(question_text, subject_hint=subject)
#     answer_text = generate_with_timeout(tokenizer, model, prompt, question_text)

#     # 4. Validate and clean
#     answer_text = validate_answer(answer_text, question_text)

#     # 5. Enforce max length
#     # if len(answer_text) > 5000:
#     #     answer_text = answer_text[:5000]

#     cache.set(cache_key, answer_text)
#     return {"questionID": qid, "answer": answer_text}


# # ---- Main Pipeline Loader ----
# def loadPipeline():
#     """Loads the model, tokenizer, and cache, and returns the pipeline function."""
#     print("Initializing optimized pipeline...")
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
#     cache = SQLiteCache(DISK_CACHE_FILE)
#     print(f"Pipeline ready with {MAX_WORKERS} workers")

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         """
#         The main pipeline function.
#         Takes a list of questions and returns a list of answers.
#         """
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
#         args_list = [(q, tokenizer, model, cache) for q in questions]
        
#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     print(f"Processed {i + 1}/{total_questions} questions...")
#                     gc.collect()
                    
#         print(f"Completed all {total_questions} questions")
#         return results

#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
#     return pipeline


# # ---- Main Test Section ----
# if __name__ == "__main__":
#     print("Running optimized local test...")
    
#     test_questions = [
#         {"questionID": "test-algebra-1", "question": "Solve for x: 2x + 5 = 15"},
#         {"questionID": "test-algebra-2", "question": "Calculate: 3 * 4 + 2 * 5"},
#         {"questionID": "test-algebra-3", "question": "What is the square root of 144?"},
#         {"questionID": "test-algebra-4", "question": "If y = 2x + 3 and x = 5, what is y?"},
#         {"questionID": "test-algebra-5", "question": "What is 15 + 27?"},
#         {"questionID": "test-geography-1", "question": "What is the capital of France?"},
#         {"questionID": "test-geography-2", "question": "Which continent is Egypt located on?"},
#         {"questionID": "test-history-1", "question": "Who was the first President of the United States?"},
#         {"questionID": "test-history-2", "question": "In what year did World War II end?"},
#         {"questionID": "test-general-1", "question": "What is the largest planet in our solar system?"}
#     ]
    
#     # Clear old cache
#     if os.path.exists(DISK_CACHE_FILE):
#         print(f"Clearing old cache file: {DISK_CACHE_FILE}")
#         os.remove(DISK_CACHE_FILE)
    
#     pipeline = loadPipeline()
#     start_time = time.time()
#     results = pipeline(test_questions)
#     end_time = time.time()
    
#     print("\n" + "="*80)
#     print("OPTIMIZED TEST RESULTS")
#     print("="*80)
    
#     for res in results:
#         q = next(item for item in test_questions if item["questionID"] == res["questionID"])
#         print(f"\n[ID: {res['questionID']}]")
#         print(f"  Q: {q['question']}")
#         print(f"  A: {res['answer']}")
#         print(f"  Length: {len(res['answer'])} chars")
#         print("-" * 80)
    
#     print(f"\n⏱️  Total time: {end_time - start_time:.2f} seconds")
#     print(f"⏱️  Average per question: {(end_time - start_time) / len(test_questions):.2f} seconds")
    
#     pipeline._cache.close()
#     print("\n✅ Optimized test complete!")

# import os
# import time
# import sqlite3
# import gc
# import re
# from typing import List, Dict, Optional
# from concurrent.futures import ThreadPoolExecutor, TimeoutError
# import multiprocessing

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # ---- Configuration ----
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# try:
#     DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# except NameError:
#     DISK_CACHE_FILE = os.path.join(os.getcwd(), "response_cache.db")

# MODEL_NAME = "google/gemma-3-1b-it"
# MAX_NEW_TOKENS = 30
# DEVICE = "cpu"
# MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))
# if MAX_WORKERS == 0:
#     MAX_WORKERS = 1
    
# GENERATION_TIMEOUT = 200


# # SUBJECT_KEYWORDS = {
# #     "Algebra": ["algebra", "solve", "calculate", "equation", "x=", "y=", "z=", "integral",
# #                 "derivative", "polynomial", "quadratic", "linear", "exponential", "logarithm",
# #                 "trigonometric", "square root", "what is y", "if y =", "if x ="],
# #     "Geography": ["where", "country", "capital", "continent", "river", "mountain", "ocean", "city",
# #                   "geography", "located", "location", "region", "state", "province", "sea", "lake"],
# #     "History": ["who", "when", "history", "war", "king", "president", "ancient", "century",
# #                 "battle", "historical", "dynasty", "empire", "revolution", "independence", "colonial",
# #                 "world war", "civilization"]
# # }


# # def detect_subject(question: str) -> str:
# #     """Detect the subject of a question based on keywords."""
# #     q_lower = question.lower()
# #     for subject, keywords in SUBJECT_KEYWORDS.items():
# #         if any(kw in q_lower for kw in keywords):
# #             return subject
# #     return "Unknown"


# # ---- (Prompt Engineering Disabled) ----
# # def build_prompt(question: str, subject_hint: str = "") -> str:
# #     """Build concise prompts that are fast to process."""
    
# #     # For math/algebra: Use ONE concise example only
# #     if "Algebra" in subject_hint or any(kw in question.lower() for kw in 
# #         ["solve", "calculate", "what is", "if y", "if x", "square root"]):
# #         return f"""Solve step-by-step:

# # Example: If x = 3, what is 2x + 5?
# # Answer: 2(3) + 5 = 6 + 5 = 11

# # Question: {question}
# # Answer:"""
    
# #     elif "Geography" in subject_hint:
# #         return f"""Answer directly and factually:

# # Example: What is the capital city of Ireland?
# # Answer: Dublin.

# # Question: {question}
# # Answer:"""
    
# #     elif "History" in subject_hint:
# #         return f"""Answer directly and factually:
# # Example: Who was the first President of America?
# # Answer: George Washington.

# # Question: {question}
# # Answer:"""
    
# #     else:
# #         return f"""Question: {question}
# # Answer concisely:"""

# # _________________________________________________________________________

# # def validate_answer(answer: str, question: str) -> str:
# #     """Validate and clean the answer."""
    
# #     if not answer:
# #         return "Unable to generate answer."
    
# #     # Remove repetitive patterns
# #     words = answer.split()
# #     if len(words) > 8:
# #         for phrase_len in [4, 3]:
# #             for i in range(len(words) - phrase_len):
# #                 phrase = ' '.join(words[i:i+phrase_len])
# #                 if answer.count(phrase) > 2:
# #                     idx = answer.find(phrase) + len(phrase)
# #                     answer = answer[:idx]
# #                     break
    
# #     # Truncate if too long
# #     if len(answer) > 300:
# #         sentences = answer.split('.')
# #         answer = '. '.join(sentences[:2])
# #         if not answer.endswith('.'):
# #             answer += '.'
    
# #     answer = answer.replace('...', '').strip()
# #     answer = ' '.join(answer.split())
    
# #     return answer.strip()


# # ---- Thread-Safe SQLite Cache ----
# class SQLiteCache:
#     """Thread-safe SQLite cache."""
    
#     def __init__(self, db_path: str):
#         self.db_path = db_path
#         self.lock = multiprocessing.Lock()
#         self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
#         self.conn.execute("PRAGMA journal_mode=WAL;") 
#         self.conn.execute("""
#             CREATE TABLE IF NOT EXISTS cache (
#                 key TEXT PRIMARY KEY,
#                 value TEXT NOT NULL
#             )
#         """)
#         self.conn.commit()

#     def get(self, key: str) -> Optional[str]:
#         with self.lock:
#             cursor = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
#             row = cursor.fetchone()
#             return row[0] if row else None

#     def set(self, key: str, value: str):
#         with self.lock:
#             try:
#                 self.conn.execute(
#                     "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
#                     (key, value)
#                 )
#                 self.conn.commit()
#             except sqlite3.OperationalError as e:
#                 print(f"Cache write error: {e}")

#     def close(self):
#         with self.lock:
#             self.conn.close()


# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name, 
#         cache_dir=cache_dir, 
#         low_cpu_mem_usage=True, 
#         torch_dtype=torch.float32
#     )
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model, 
#                 {torch.nn.Linear},
#                 dtype=torch.qint8
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}. Proceeding without it.")
#     return tokenizer, model


# def _generate_answer_no_signal(tokenizer, model, prompt: str, question: str) -> str:
#     """Generate answer with balanced parameters."""
    
#     inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1000).to(DEVICE)
    
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=MAX_NEW_TOKENS,
#             do_sample=False,
#             temperature=0.0,
#             top_p=1,
#             top_k=1,
#             repetition_penalty=1,
#             no_repeat_ngram_size=3
#         )
        
#     text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     if text.startswith(prompt):
#         text = text[len(prompt):].strip()
    
#     return text.strip()


# def generate_with_timeout(tokenizer, model, prompt: str, question: str, 
#                          timeout: int = GENERATION_TIMEOUT) -> str:
#     """Generate answer with timeout protection."""
#     with ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt, question)
#         try:
#             return future.result(timeout=timeout)
#         except TimeoutError:
#             print(f"Timeout for question: {question[:60]}...")
#             return "Answer generation timeout."
#         except Exception as e:
#             print(f"Error during generation: {e}")
#             return "Error during answer generation."


# def process_single_question(args) -> Dict:
#     """Process a single question through the pipeline."""
#     qobj, tokenizer, model, cache = args
#     qid = qobj.get("questionID", "")
#     question_text = qobj.get("question", "").strip()
    
#     if not question_text:
#         return {"questionID": qid, "answer": "No question provided."}

#     cache_key = f"{MODEL_NAME}||v3||{question_text[:1000]}"  
    
#     cached_answer = cache.get(cache_key)
#     if cached_answer:
#         return {"questionID": qid, "answer": cached_answer}

#     # ---- Using raw question directly instead of prompt ----
#     # subject = detect_subject(question_text)
#     # prompt = build_prompt(question_text, subject_hint=subject)
#     prompt = question_text  # 🔹 Feed the raw question directly

#     answer_text = generate_with_timeout(tokenizer, model, prompt, question_text)
#     # answer_text = validate_answer(answer_text, question_text)

#     cache.set(cache_key, answer_text)
#     return {"questionID": qid, "answer": answer_text}


# def loadPipeline():
#     """Loads the model, tokenizer, and cache, and returns the pipeline function."""
#     print("Initializing optimized pipeline...")
#     tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
#     cache = SQLiteCache(DISK_CACHE_FILE)
#     print(f"Pipeline ready with {MAX_WORKERS} workers")

#     def pipeline(questions: List[Dict]) -> List[Dict]:
#         total_questions = len(questions)
#         print(f"Processing {total_questions} questions...")
#         args_list = [(q, tokenizer, model, cache) for q in questions]
        
#         results = []
#         with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#             for i, result in enumerate(executor.map(process_single_question, args_list)):
#                 results.append(result)
#                 if total_questions > 100 and (i + 1) % 50 == 0:
#                     print(f"Processed {i + 1}/{total_questions} questions...")
#                     gc.collect()
                    
#         print(f"Completed all {total_questions} questions")
#         return results

#     pipeline._model = model
#     pipeline._tokenizer = tokenizer
#     pipeline._cache = cache
#     return pipeline


# # if __name__ == "__main__":
# #     print("Running optimized local test...")
    
# #     test_questions = [
# #         {"questionID": "test-algebra-1", "question": "Solve for x: 2x + 5 = 15"},
# #         {"questionID": "test-algebra-2", "question": "Calculate: 3 * 4 + 2 * 5"},
# #         {"questionID": "test-algebra-3", "question": "What is the square root of 144?"},
# #         {"questionID": "test-algebra-4", "question": "If y = 2x + 3 and x = 5, what is y?"},
# #         {"questionID": "test-algebra-5", "question": "What is 15 + 27?"},
# #         {"questionID": "test-geography-1", "question": "What is the capital of France?"},
# #         {"questionID": "test-geography-2", "question": "Which continent is Egypt located on?"},
# #         {"questionID": "test-history-1", "question": "Who was the first President of the United States?"},
# #         {"questionID": "test-history-2", "question": "In what year did World War II end?"},
# #         {"questionID": "test-general-1", "question": "What is the largest planet in our solar system?"}
# #     ]
    
# #     if os.path.exists(DISK_CACHE_FILE):
# #         print(f"Clearing old cache file: {DISK_CACHE_FILE}")
# #         os.remove(DISK_CACHE_FILE)
    
# #     pipeline = loadPipeline()
# #     start_time = time.time()
# #     results = pipeline(test_questions)
# #     end_time = time.time()
    
# #     print("\n" + "="*80)
# #     print("OPTIMIZED TEST RESULTS")
# #     print("="*80)
    
# #     for res in results:
# #         q = next(item for item in test_questions if item["questionID"] == res["questionID"])
# #         print(f"\n[ID: {res['questionID']}]")
# #         print(f"  Q: {q['question']}")
# #         print(f"  A: {res['answer']}")
# #         print(f"  Length: {len(res['answer'])} chars")
# #         print("-" * 80)
    
# #     print(f"\n⏱️  Total time: {end_time - start_time:.2f} seconds")
# #     print(f"⏱️  Average per question: {(end_time - start_time) / len(test_questions):.2f} seconds")
    
# #     pipeline._cache.close()
# #     print("\n✅ Optimized test complete!")

import os
import time
import sqlite3
import gc
import re
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import multiprocessing

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---- Configuration ----
CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")
# try:
#     DISK_CACHE_FILE = os.path.join(os.path.dirname(__file__), "response_cache.db")
# except NameError:
#     DISK_CACHE_FILE = os.path.join(os.getcwd(), "response_cache.db")

# MODEL_NAME = "google/gemma-3-1b-it"
MODEL_NAME = "google/gemma-3-4b-it"

MAX_NEW_TOKENS = 30  # Reduced for faster generation
DEVICE = "cpu"
MAX_WORKERS = min(4, max(1, multiprocessing.cpu_count() // 4))
if MAX_WORKERS == 0:
    MAX_WORKERS = 1
    
GENERATION_TIMEOUT = 200


# ---- Answer Validation ----
def validate_answer(answer: str, question: str) -> str:
    """Validate and clean the answer."""
    
    if not answer:
        return "Unable to generate answer."
    
    # Remove repetitive patterns
    words = answer.split()
    if len(words) > 8:
        for phrase_len in [4, 3]:
            for i in range(len(words) - phrase_len):
                phrase = ' '.join(words[i:i+phrase_len])
                if answer.count(phrase) > 2:
                    idx = answer.find(phrase) + len(phrase)
                    answer = answer[:idx]
                    break
    
    # Truncate if too long
    if len(answer) > 300:
        sentences = answer.split('.')
        answer = '. '.join(sentences[:2])
        if not answer.endswith('.'):
            answer += '.'
    
    answer = answer.replace('...', '').strip()
    answer = ' '.join(answer.split())
    
    return answer.strip()


# ---- Model Loading ----
# def _init_model_and_tokenizer(model_name: str, cache_dir: str):
#     print(f"Loading model: {model_name}")
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name, 
#         cache_dir=cache_dir, 
#         low_cpu_mem_usage=True, 
#         torch_dtype=torch.float32
#     )
#     model.eval()
#     if DEVICE == "cpu":
#         try:
#             print("Applying dynamic quantization...")
#             model = torch.quantization.quantize_dynamic(
#                 model, 
#                 {torch.nn.Linear},
#                 dtype=torch.qint8
#             )
#             print("Quantization successful")
#         except Exception as e:
#             print(f"Warning: quantization failed - {e}. Proceeding without it.")
#     return tokenizer, model

def _init_model_and_tokenizer(model_name: str, cache_dir: str):
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        cache_dir=cache_dir, 
        low_cpu_mem_usage=True, 
        torch_dtype=torch.float32
    )
    model.eval()
    
    # ---- Skipping dynamic quantization ----
    # if DEVICE == "cpu":
    #     try:
    #         print("Applying dynamic quantization...")
    #         model = torch.quantization.quantize_dynamic(
    #             model, 
    #             {torch.nn.Linear},
    #             dtype=torch.qint8
    #         )
    #         print("Quantization successful")
    #     except Exception as e:
    #         print(f"Warning: quantization failed - {e}. Proceeding without it.")
    
    return tokenizer, model


def _generate_answer_no_signal(tokenizer, model, prompt: str, question: str) -> str:
    """Generate answer with balanced parameters."""
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1000).to(DEVICE)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=0.0,
            top_p=1,
            top_k=1,
            repetition_penalty=1,
            no_repeat_ngram_size=3
        )
        
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    
    return text.strip()


def generate_with_timeout(tokenizer, model, prompt: str, question: str, 
                         timeout: int = GENERATION_TIMEOUT) -> str:
    """Generate answer with timeout protection."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_generate_answer_no_signal, tokenizer, model, prompt, question)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            print(f"Timeout for question: {question[:60]}...")
            return "Answer generation timeout."
        except Exception as e:
            print(f"Error during generation: {e}")
            return "Error during answer generation."


def process_single_question(args) -> Dict:
    """Process a single question through the pipeline."""
    qobj, tokenizer, model = args
    qid = qobj.get("questionID", "")
    question_text = qobj.get("question", "").strip()
    
    if not question_text:
        return {"questionID": qid, "answer": "No question provided."}

    # ---- Skipping SQLite cache lookup ----
    # cache_key = f"{MODEL_NAME}||v3||{question_text[:1000]}"
    # cached_answer = cache.get(cache_key)
    # if cached_answer:
    #     return {"questionID": qid, "answer": cached_answer}

    # ---- Skipping prompt engineering ----
    # subject = detect_subject(question_text)
    # prompt = build_prompt(question_text, subject_hint=subject)

    # Just use the question directly as prompt
    prompt = question_text

    # Generate answer
    answer_text = generate_with_timeout(tokenizer, model, prompt, question_text)

    # Validate and clean
    answer_text = validate_answer(answer_text, question_text)

    # ---- Skipping SQLite cache write ----
    # cache.set(cache_key, answer_text)

    return {"questionID": qid, "answer": answer_text}


# ---- Main Pipeline Loader ----
def loadPipeline():
    """Loads the model and tokenizer, and returns the pipeline function."""
    print("Initializing simplified pipeline (no cache, no prompt engineering)...")
    tokenizer, model = _init_model_and_tokenizer(MODEL_NAME, CACHE_DIR)
    print(f"Pipeline ready with {MAX_WORKERS} workers")

    def pipeline(questions: List[Dict]) -> List[Dict]:
        """The main pipeline function."""
        total_questions = len(questions)
        print(f"Processing {total_questions} questions...")
        args_list = [(q, tokenizer, model) for q in questions]
        
        results = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for i, result in enumerate(executor.map(process_single_question, args_list)):
                results.append(result)
                if total_questions > 100 and (i + 1) % 50 == 0:
                    print(f"Processed {i + 1}/{total_questions} questions...")
                    gc.collect()
                    
        print(f"Completed all {total_questions} questions")
        return results

    pipeline._model = model
    pipeline._tokenizer = tokenizer
    return pipeline