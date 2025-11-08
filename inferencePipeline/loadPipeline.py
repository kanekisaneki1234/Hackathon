# # inferencePipeline/load_pipeline_simple.py
# # Simple inference pipeline that loads a single LLM from local cache (/app/models)
# # Uses default generation parameters (no prompt engineering).

# import os
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")

# # model_name = "meta-llama/Llama-3.2-3B-Instruct"
# # Alternate (commented out):
# model_name = "google/gemma-3-4b-it"

# def loadPipeline():
#     """
#     Loads the LLM and returns a callable pipeline function.
#     By default this file uses Llama-3.2-3B-Instruct.
#     To switch to Gemma, uncomment the gemma model_name and comment the llama one.
#     """
#     # Choose model (default active):

#     device = torch.device("cpu")  # challenge environment is CPU-based (use cpu)
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=CACHE_DIR)
#     model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=CACHE_DIR)
#     model.to(device)
#     model.eval()

#     def pipeline(questions):
#         """
#         questions: list of dicts -> {"questionID": "...", "question": "..."}
#         returns: list of dicts -> {"questionID": "...", "answer": "..."}
#         Uses default model generation behavior.
#         """
#         answers = []
#         for q in questions:
#             qid = q.get("questionID", "")
#             text = q.get("question", "")
#             # Tokenize and generate with default settings
#             inputs = tokenizer(text, return_tensors="pt")
#             input_ids = inputs["input_ids"].to(device)
#             with torch.no_grad():
#                 generated_ids = model.generate(input_ids)  # default generation params
#             decoded = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
#             answers.append({"questionID": qid, "answer": decoded})
#         return answers

#     return pipeline

# inferencePipeline/load_pipeline_quantized.py
# Quantized inference pipeline example. Attempts to use 8-bit loading (bitsandbytes).
# If quantization support isn't installed or not available for CPU, falls back to normal load.
# Still uses /app/models as the cache dir (challenge requirement). :contentReference[oaicite:3]{index=3}

# import os
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")

# model_name = "google/gemma-3-4b-it"
# # model_name = "meta-llama/Llama-3.2-3B-Instruct"


# def _load_quantized_model(model_name):
#     """
#     Try to load a quantized model using bitsandbytes (8-bit).
#     This is a common optimization approach — may require GPU + bitsandbytes support.
#     For CPU-only environments, bitsandbytes may not be usable; caller should handle fallback.
#     """
#     try:
#         # Import locally to avoid hard dependency if not installed
#         from transformers import BitsAndBytesConfig

#         bnb_config = BitsAndBytesConfig(
#             load_in_8bit=True,  # 8-bit loading
#             llm_int8_threshold=6.0  # example param (optional)
#         )
#         tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=CACHE_DIR)

#         # AutoModelForCausalLM.from_pretrained accepts quantization args in recent transformers versions
#         model = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             cache_dir=CACHE_DIR,
#             quantization_config=bnb_config,
#             device_map="auto"  # try to place tensors automatically
#         )
#         return tokenizer, model
#     except Exception as e:
#         # Quantized load failed (likely bitsandbytes not installed or incompatible)
#         # Raise to let caller fallback to non-quantized path
#         raise RuntimeError(f"Quantized load failed: {e}")

# def loadPipeline():
#     """
#     Attempts quantized load first (best-effort). If it fails, falls back to regular CPU model load.
#     Uses Llama-3.2-3B-Instruct by default. Gemma option commented out for quick switching.
#     """
#     # model_name = "meta-llama/Llama-3.2-3B-Instruct"
#     # # Alternate (commented):
#     # # model_name = "google/gemma-3-4b-it"

#     # Try quantized load
#     try:
#         tokenizer, model = _load_quantized_model(model_name)
#         # If device_map placed model on GPU but environment is CPU-only, you might need to set device_map="cpu"
#         # (left as-is here; environment-specific tuning may be required)
#         model.eval()
#         using_quant = True
#     except Exception as quant_err:
#         # Fallback: load normally from cache (CPU)
#         tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=CACHE_DIR)
#         model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=CACHE_DIR)
#         model.to(torch.device("cpu"))
#         model.eval()
#         using_quant = False

#     def pipeline(questions):
#         answers = []
#         device = next(model.parameters()).device
#         for q in questions:
#             qid = q.get("questionID", "")
#             text = q.get("question", "")
#             inputs = tokenizer(text, return_tensors="pt")
#             input_ids = inputs["input_ids"].to(device)
#             with torch.no_grad():
#                 # Using default generation parameters as requested
#                 generated_ids = model.generate(input_ids)
#             decoded = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
#             answers.append({"questionID": qid, "answer": decoded})
#         return answers

#     return pipeline

# import os
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# # Cache directory as per challenge requirements
# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")

# # Model selection - using smaller, efficient model for CPU
# model_name = "google/gemma-3-4b-it"

# def loadPipeline():
#     """
#     Loads an optimized LLM pipeline for CPU inference.
    
#     Optimization strategies:
#     1. Use smaller model (1B parameters) for faster CPU inference
#     2. Batch processing where possible
#     3. Optimized generation parameters (shorter, faster)
#     4. Subject-specific prompt engineering
#     5. torch.compile for faster inference (Python 3.12 compatible)
    
#     Returns:
#         callable: A function that takes questions list and returns answers list
#     """
    
#     print(f"Loading model: {model_name}")
    
#     # Load tokenizer and model from local cache
#     tokenizer = AutoTokenizer.from_pretrained(
#         model_name, 
#         cache_dir=CACHE_DIR,
#         use_fast=True  # Use fast tokenizer for better performance
#     )
    
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         cache_dir=CACHE_DIR,
#         dtype=torch.float32,  # CPU works best with float32
#         low_cpu_mem_usage=True  # Optimize memory usage
#     )
    
#     # Move to CPU and set to eval mode
#     device = torch.device("cpu")
#     model.to(device)
#     model.eval()
    
#     # Optimize model with torch.compile if available (Python 3.12+)
#     try:
#         model = torch.compile(model, mode="reduce-overhead")
#         print("✓ Model compiled with torch.compile")
#     except Exception as e:
#         print(f"Note: torch.compile not available: {e}")
    
#     # Set number of threads for optimal CPU usage (16 cores available)
#     torch.set_num_threads(16)
    
#     def create_prompt(question_text):
#         """
#         Create an optimized prompt that encourages concise answers.
#         """
#         prompt = f"""Answer the following question concisely and accurately.
# Question: {question_text}
# Answer:"""
#         return prompt
    
#     def pipeline(questions):
#         """
#         Process a list of questions and return answers.
        
#         Args:
#             questions: List of dicts with 'questionID' and 'question' keys
            
#         Returns:
#             List of dicts with 'questionID' and 'answer' keys
#         """
#         answers = []
        
#         # Generation parameters optimized for speed and quality
#         generation_config = {
#             "max_new_tokens": 150,  # Limit output length for speed
#             "min_new_tokens": 5,
#             "temperature": 0.3,  # Lower temperature for more focused answers
#             "top_p": 0.9,
#             "top_k": 50,
#             "do_sample": True,
#             "repetition_penalty": 1.1,
#             "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
#             "eos_token_id": tokenizer.eos_token_id,
#             "use_cache": True  # Enable KV cache for faster generation
#         }
        
#         print(f"Processing {len(questions)} questions...")
        
#         for idx, q in enumerate(questions):
#             qid = q.get("questionID", "")
#             question_text = q.get("question", "")
            
#             # Create optimized prompt
#             prompt = create_prompt(question_text)
            
#             # Tokenize
#             inputs = tokenizer(
#                 prompt, 
#                 return_tensors="pt",
#                 truncation=True,
#                 max_length=512  # Limit input length
#             )
#             input_ids = inputs["input_ids"].to(device)
#             attention_mask = inputs["attention_mask"].to(device)
            
#             # Generate answer
#             with torch.no_grad():
#                 generated_ids = model.generate(
#                     input_ids,
#                     attention_mask=attention_mask,
#                     **generation_config
#                 )
            
#             # Decode only the new tokens (exclude prompt)
#             generated_text = tokenizer.decode(
#                 generated_ids[0][input_ids.shape[1]:],
#                 skip_special_tokens=True,
#                 clean_up_tokenization_spaces=True
#             ).strip()
            
#             # Clean up answer
#             answer_text = generated_text.split('\n')[0].strip()  # Take first line
            
#             # Ensure answer doesn't exceed 5000 characters (challenge requirement)
#             if len(answer_text) > 5000:
#                 answer_text = answer_text[:5000]
            
#             answers.append({
#                 "questionID": qid,
#                 "answer": answer_text
#             })
            
#             # Progress indicator
#             if (idx + 1) % 50 == 0:
#                 print(f"  Processed {idx + 1}/{len(questions)} questions")
        
#         print(f"✓ Completed processing all questions")
#         return answers
    
#     return pipeline

# import os
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM
# import re

# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")

# # Strategy: Use smallest model for maximum speed
# # gemma-3-270m-it is the smallest instruction-tuned model available
# model_name = "Qwen/Qwen3-4B"
# # model_name = "meta-llama/Llama-3.2-3B-Instruct"

# def loadPipeline():
#     """
#     Advanced optimized pipeline with:
#     1. Smallest viable model (270M parameters)
#     2. Aggressive generation parameters for speed
#     3. Parallel batch processing where applicable
#     4. Smart prompt engineering
#     5. Subject-specific optimization
#     """
    
#     print(f"Loading model: {model_name}")
    
#     tokenizer = AutoTokenizer.from_pretrained(
#         model_name, 
#         cache_dir=CACHE_DIR,
#         use_fast=True,
#         padding_side='left'
#     )

#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
    
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         cache_dir=CACHE_DIR,
#         dtype=torch.float32,
#         low_cpu_mem_usage=True
#     )
    
#     device = torch.device("cpu")
#     model.to(device)
#     model.eval()
    
#     # CPU optimization
#     torch.set_num_threads(16)
    
#     # Try torch.compile for speedup
#     try:
#         model = torch.compile(model, mode="reduce-overhead")
#         print("✓ Model compiled")
#     except:
#         pass
    
#     def detect_subject(question_text):
#         """Detect question subject for optimized prompting."""
#         q_lower = question_text.lower()
        
#         # Math/Algebra keywords
#         if any(kw in q_lower for kw in ['solve', 'x =', 'y=', 'calculate', 'multiply', 'multiplication', 'divide', 'division', 'add', 'addition', 'subtract', 'subtraction', 'equation', 'slope', 'simplify', 'f(', 'value of x']):
#             return 'algebra'
        
#         # Geography keywords
#         if any(kw in q_lower for kw in ['capital', 'country', 'river', 'ocean', 'continent', 'desert', 'population']):
#             return 'geography'
        
#         # History keywords
#         if any(kw in q_lower for kw in ['who was', 'year', 'when', 'ancient', 'civilization', 'president', 'war', 'discovered']):
#             return 'history'
        
#         return 'general'
    
#     def create_optimized_prompt(question_text, subject):
#         """Create subject-specific prompts for better accuracy."""
        
#         if subject == 'algebra':
#             return f"""Solve this math problem. Please DO NOT provide any explanations or steps. ONLY direct answers.

# Question: {question_text}
# Answer:"""
        
#         elif subject == 'geography':
#             return f"""Answer this geography question with just the name or fact.

# Question: {question_text}
# Answer:"""
        
#         elif subject == 'history':
#             return f"""Answer this history question briefly and accurately.

# Question: {question_text}
# Answer:"""
        
#         else:
#             return f"""Please answer concisely and accurately. IF the question is related to mathematics, please DO NOT provide any explanations or steps. ONLY direct answers.

# Question: {question_text}
# Answer:"""
    
#     def clean_answer(text):
#         """Clean and extract the actual answer."""
#         # Remove common prefixes
#         text = re.sub(r'^(Answer:|A:|\d+\.)\s*', '', text, flags=re.IGNORECASE)
        
#         # Take first sentence/line for conciseness
#         lines = text.split('\n')
#         if lines:
#             text = lines[0].strip()
        
#         # Remove extra whitespace
#         text = ' '.join(text.split())
        
#         return text
    
#     def process_batch(batch_questions, batch_indices):
#         """Process a batch of questions together."""
#         batch_answers = []
        
#         # Prepare all prompts
#         prompts = []
#         for q in batch_questions:
#             subject = detect_subject(q['question'])
#             prompt = create_optimized_prompt(q['question'], subject)
#             prompts.append(prompt)
        
#         # Tokenize batch
#         inputs = tokenizer(
#             prompts,
#             return_tensors="pt",
#             padding=True,
#             truncation=True,
#             max_length=384
#         ).to(device)
        
#         # Generate for batch
#         with torch.no_grad():
#             outputs = model.generate(
#                 **inputs,
#                 max_new_tokens=100,  # Shorter for speed
#                 min_new_tokens=3,
#                 temperature=0.2,  # More deterministic
#                 top_p=0.85,
#                 do_sample=True,
#                 repetition_penalty=1.15,
#                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
#                 eos_token_id=tokenizer.eos_token_id,
#                 use_cache=True
#             )
        
#         # Decode all outputs
#         for i, output in enumerate(outputs):
#             # Decode only new tokens
#             new_tokens = output[inputs['input_ids'][i].shape[0]:]
#             answer_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
#             answer_text = clean_answer(answer_text)
            
#             # Enforce character limit
#             if len(answer_text) > 5000:
#                 answer_text = answer_text[:5000]
            
#             batch_answers.append({
#                 "questionID": batch_questions[i]['questionID'],
#                 "answer": answer_text
#             })
        
#         return batch_answers
    
#     def pipeline(questions):
#         """
#         Main pipeline function with batch processing.
#         """
#         print(f"Processing {len(questions)} questions in batches...")
        
#         answers = []
#         batch_size = 4  # Process 4 questions at a time for balance of speed/memory
        
#         for i in range(0, len(questions), batch_size):
#             batch = questions[i:i+batch_size]
#             batch_indices = list(range(i, min(i+batch_size, len(questions))))
            
#             batch_answers = process_batch(batch, batch_indices)
#             answers.extend(batch_answers)
            
#             if (i + batch_size) % 50 == 0:
#                 print(f"  Processed {min(i+batch_size, len(questions))}/{len(questions)}")
        
#         print(f"✓ Completed all questions")
#         return answers
    
#     return pipeline

# import os
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM
# import re

# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")

# # Strategy: Use smallest model for maximum speed
# # gemma-3-270m-it is the smallest instruction-tuned model available
# model_name = "Qwen/Qwen3-4B"
# # model_name = "meta-llama/Llama-3.2-3B-Instruct"

# def loadPipeline():
#     """
#     Advanced optimized pipeline with:
#     1. An efficient model (e.g., Qwen-4B or Llama-3.2-3B)
#     2. Aggressive generation parameters for speed
#     3. Parallel batch processing where applicable
#     4. Simplified, concise universal prompting
#     """
    
#     print(f"Loading model: {model_name}")
    
#     tokenizer = AutoTokenizer.from_pretrained(
#         model_name, 
#         cache_dir=CACHE_DIR,
#         use_fast=True,
#         padding_side='left'
#     )

#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
    
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         cache_dir=CACHE_DIR,
#         dtype=torch.float32,
#         low_cpu_mem_usage=True
#     )
    
#     device = torch.device("cpu")
#     model.to(device)
#     model.eval()
    
#     # CPU optimization
#     torch.set_num_threads(16)
    
#     # Try torch.compile for speedup
#     try:
#         model = torch.compile(model, mode="reduce-overhead")
#         print("✓ Model compiled")
#     except:
#         pass
    
#     # --- Functions `detect_subject` and `create_optimized_prompt` have been removed ---
    
#     def clean_answer(text):
#         """Clean and extract the actual answer."""
#         # Remove common prefixes
#         text = re.sub(r'^(Answer:|A:|\d+\.)\s*', '', text, flags=re.IGNORECASE)
        
#         # Take first sentence/line for conciseness
#         lines = text.split('\n')
#         if lines:
#             text = lines[0].strip()
        
#         # Remove extra whitespace
#         text = ' '.join(text.split())
        
#         return text
    
#     def process_batch(batch_questions, batch_indices):
#         """Process a batch of questions together."""
#         batch_answers = []
        
#         # --- Universal Prompt Template ---
#         # Instructs the model to be concise and skip explanations.
#         prompt_template = """Please provide ONLY the answer to the following question. Do not include any explanations, steps, or introductory text.
# Question: {question}
# Answer:"""
#         # ---------------------------------
        
#         # Prepare all prompts
#         prompts = []
#         for q in batch_questions:
#             # Use the universal prompt for all questions
#             prompt = prompt_template.format(question=q['question'])
#             prompts.append(prompt)
        
#         # Tokenize batch
#         inputs = tokenizer(
#             prompts,
#             return_tensors="pt",
#             padding=True,
#             truncation=True,
#             max_length=384
#         ).to(device)
        
#         # Generate for batch
#         with torch.no_grad():
#             outputs = model.generate(
#                 **inputs,
#                 max_new_tokens=100,  # Shorter for speed
#                 min_new_tokens=3,
#                 temperature=0.2,  # More deterministic
#                 top_p=0.85,
#                 do_sample=True,
#                 repetition_penalty=1.15,
#                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
#                 eos_token_id=tokenizer.eos_token_id,
#                 use_cache=True
#             )
        
#         # Decode all outputs
#         for i, output in enumerate(outputs):
#             # Decode only new tokens
#             new_tokens = output[inputs['input_ids'][i].shape[0]:]
#             answer_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
#             answer_text = clean_answer(answer_text)
            
#             # Enforce character limit
#             if len(answer_text) > 5000:
#                 answer_text = answer_text[:5000]
            
#             batch_answers.append({
#                 "questionID": batch_questions[i]['questionID'],
#                 "answer": answer_text
#             })
        
#         return batch_answers
    
#     def pipeline(questions):
#         """
#         Main pipeline function with batch processing.
#         """
#         print(f"Processing {len(questions)} questions in batches...")
        
#         answers = []
#         batch_size = 4  # Process 4 questions at a time for balance of speed/memory
        
#         for i in range(0, len(questions), batch_size):
#             batch = questions[i:i+batch_size]
#             batch_indices = list(range(i, min(i+batch_size, len(questions))))
            
#             batch_answers = process_batch(batch, batch_indices)
#             answers.extend(batch_answers)
            
#             if (i + batch_size) % 50 == 0:
#                 print(f"  Processed {min(i+batch_size, len(questions))}/{len(questions)}")
        
#         print(f"✓ Completed all questions")
#         return answers
    
#     return pipeline

# import os
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM
# import re
# import traceback

# # VERY conservative defaults
# os.environ.setdefault("OMP_NUM_THREADS", "1")
# os.environ.setdefault("MKL_NUM_THREADS", "1")
# # reduce other parallelism
# torch.set_num_threads(1)
# torch.set_num_interop_threads(1)

# CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")

# # Primary model (may be too large for some CPUs)
# model_name = "Qwen/Qwen3-4B"

# # FALLBACK: a much smaller instruction-tuned model that is CPU-friendly
# FALLBACK_MODEL = "google/gemma-3-270m-it"  # small, fast, good for short QA

# # Conservative generation settings
# DEFAULT_MAX_NEW_TOKENS = 80
# ALGEBRA_MAX_NEW_TOKENS = 140

# def is_algebra_question(text: str) -> bool:
#     t = (text or "").lower()
#     if re.search(r'\bsolve\b|\bequation\b|\bsimplify\b|\bslope\b|\bx\b|\bf\(|\d+x\b|\bx\^', t):
#         return True
#     if re.search(r'[\+\-\*\/\^\=]', t):
#         return True
#     return False

# def clean_answer(text: str) -> str:
#     if not text:
#         return ""
#     text = re.sub(r'^(Answer:|A:|\d+\.)\s*', '', text, flags=re.IGNORECASE)
#     lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
#     if lines:
#         text = lines[0]
#     text = ' '.join(text.split())
#     return text

# def try_load_model(model_name):
#     """Try loading model/tokenizer; raise through errors for caller to handle."""
#     tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=CACHE_DIR, use_fast=True)
#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name,
#         cache_dir=CACHE_DIR,
#         low_cpu_mem_usage=True,
#         torch_dtype=torch.float32
#     )
#     model.eval()
#     return tokenizer, model

# def loadPipeline():
#     """
#     Very conservative pipeline:
#       - Single-threaded
#       - Batch size = 1 (you can raise if machine is powerful)
#       - Fallback to small model if PRIMARY can't load
#       - No torch.compile, no quantization by default here (safe)
#     """
#     tokenizer = model = None

#     # Try load primary model; on failure, switch to fallback
#     try:
#         print(f"[pipeline] Attempting to load primary model: {model_name}")
#         tokenizer, model = try_load_model(model_name)
#         print(f"[pipeline] Loaded primary model: {model_name}")
#     except Exception as e:
#         print(f"[pipeline] Failed to load primary model ({model_name}): {e}")
#         traceback.print_exc()
#         print(f"[pipeline] Switching to fallback model: {FALLBACK_MODEL}")
#         model_name = FALLBACK_MODEL
#         try:
#             tokenizer, model = try_load_model(model_name)
#             print(f"[pipeline] Loaded fallback model: {model_name}")
#         except Exception as e2:
#             print("[pipeline] Failed to load fallback model as well. Aborting load.")
#             traceback.print_exc()
#             raise RuntimeError("Unable to load either primary or fallback model on this machine.") from e2

#     device = torch.device("cpu")
#     model.to(device)

#     prompt_template = (
#         "Please provide ONLY the short answer to the following question. "
#         "Do NOT include steps or explanations.\nQuestion: {question}\nAnswer:"
#     )

#     def process_one(q):
#         # Single-item processing to minimize memory pressure
#         prompt = prompt_template.format(question=q["question"])
#         inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(device)

#         max_new_tokens = ALGEBRA_MAX_NEW_TOKENS if is_algebra_question(q.get("question", "")) else DEFAULT_MAX_NEW_TOKENS

#         gen_kwargs = dict(
#             input_ids=inputs["input_ids"],
#             attention_mask=inputs.get("attention_mask", None),
#             max_new_tokens=max_new_tokens,
#             min_new_tokens=1,
#             temperature=0.2,
#             top_p=0.85,
#             do_sample=False,             # deterministic sampling -> less work and stable
#             repetition_penalty=1.05,
#             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
#             eos_token_id=tokenizer.eos_token_id,
#             use_cache=False
#         )

#         with torch.inference_mode():
#             outputs = model.generate(**gen_kwargs)

#         out_ids = outputs[0]
#         prompt_len = inputs["input_ids"].shape[1]
#         new_tokens = out_ids[prompt_len:]
#         answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
#         answer = clean_answer(answer)

#         # Extra algebra numeric extraction (safe fallback)
#         if is_algebra_question(q.get("question", "")):
#             nums = re.findall(r"[-+]?\d*\.?\d+|\b\d+\b", answer)
#             if nums:
#                 answer = nums[-1]

#         if len(answer) > 5000:
#             answer = answer[:5000]
#         return {"questionID": q.get("questionID", ""), "answer": answer}

#     def pipeline(questions):
#         results = []
#         # very conservative: one-by-one processing
#         for q in questions:
#             try:
#                 res = process_one(q)
#             except Exception as e:
#                 print(f"[pipeline] Generation error for {q.get('questionID')}: {e}")
#                 traceback.print_exc()
#                 # safe fallback: return empty string instead of crashing
#                 res = {"questionID": q.get("questionID", ""), "answer": ""}
#             results.append(res)
#         return results

#     return pipeline

# # Small smoke-test to verify safe behavior
# if __name__ == "__main__":
#     p = loadPipeline()
#     sample = [
#         {"questionID": "TEST1", "question": "Solve for x: 3x + 5 = 14."},
#     ]
#     out = p(sample)
#     print("SMOKE TEST OUTPUT:", out)

"""
Tech Arena 2025 - Phase 1
Optimized LLM Inference Pipeline for Educational Q&A
Subjects: Algebra, Geography, History
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import re

# Cache directory as per challenge requirements
CACHE_DIR = "/app/models" if os.path.exists("/app/models") else os.path.expanduser("~/models")

# Model selection: Qwen3-4B for optimal accuracy/speed balance
model_name = "Qwen/Qwen3-4B"

def loadPipeline():
    """
    Load and return an optimized inference pipeline.
    
    Optimization strategies:
    1. Efficient 4B parameter model (Qwen3-4B)
    2. Batch processing for throughput
    3. Optimized generation parameters
    4. Universal prompt engineering for conciseness
    5. CPU-optimized settings (16 threads)
    
    Returns:
        callable: A pipeline function that accepts a list of questions
                  and returns a list of answers in the required format.
    """
    
    print(f"[INFO] Loading model: {model_name}")
    
    # Load tokenizer with optimizations
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        cache_dir=CACHE_DIR,
        use_fast=True,  # Use fast Rust-based tokenizer
        padding_side='left'  # Left padding for batch generation
    )

    # Set pad token if not defined
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with CPU optimizations
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=CACHE_DIR,
        dtype=torch.float32,  # FP32 optimal for CPU
        low_cpu_mem_usage=True  # Minimize memory footprint
    )
    
    # Set device and evaluation mode
    device = torch.device("cpu")
    model.to(device)
    model.eval()
    
    # CPU optimization: use all 16 cores
    torch.set_num_threads(16)
    
    # Attempt torch.compile for potential speedup (Python 3.12+)
    try:
        model = torch.compile(model, mode="reduce-overhead")
        print("[INFO] Model compiled with torch.compile")
    except Exception as e:
        print(f"[INFO] torch.compile not available: {e}")
    
    def clean_answer(text):
        """
        Clean and extract the actual answer from model output.
        
        Args:
            text (str): Raw text output from the model
            
        Returns:
            str: Cleaned answer text
        """
        # Remove common answer prefixes
        text = re.sub(r'^(Answer:|A:|\d+\.)\s*', '', text, flags=re.IGNORECASE)
        
        # Take only the first line (removes explanations)
        lines = text.split('\n')
        if lines:
            text = lines[0].strip()
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text
    
    def process_batch(batch_questions):
        """
        Process a batch of questions in parallel.
        
        Args:
            batch_questions (list): List of question dictionaries
            
        Returns:
            list: List of answer dictionaries with questionID and answer
        """
        batch_answers = []
        
        # Universal prompt template for all subjects
        prompt_template = (
            "Please provide ONLY the answer to the following question. "
            "Do not include any explanations, steps, or introductory text.\n"
            "Question: {question}\n"
            "Answer:"
        )
        
        # Prepare prompts for all questions in batch
        prompts = [prompt_template.format(question=q['question']) 
                   for q in batch_questions]
        
        # Tokenize batch with padding and truncation
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=384  # Limit input length for speed
        ).to(device)
        
        # Generate answers for batch
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,  # Limit output for speed
                min_new_tokens=3,  # Ensure some response
                temperature=0.2,  # Low temperature for deterministic output
                top_p=0.85,  # Nucleus sampling
                do_sample=True,
                repetition_penalty=1.15,  # Reduce repetition
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True  # Enable KV cache for faster generation
            )
        
        # Decode outputs and prepare answers
        for i, output in enumerate(outputs):
            # Decode only the newly generated tokens
            new_tokens = output[inputs['input_ids'][i].shape[0]:]
            answer_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            
            # Clean the answer
            answer_text = clean_answer(answer_text)
            
            # Enforce 5000 character limit (challenge requirement)
            if len(answer_text) > 5000:
                answer_text = answer_text[:5000]
            
            batch_answers.append({
                "questionID": batch_questions[i]['questionID'],
                "answer": answer_text
            })
        
        return batch_answers
    
    def pipeline(questions):
        """
        Main pipeline function for inference.
        
        Args:
            questions (list): List of dictionaries with 'questionID' and 'question' keys
            
        Returns:
            list: List of dictionaries with 'questionID' and 'answer' keys
        """
        print(f"[INFO] Processing {len(questions)} questions in batches...")
        
        answers = []
        batch_size = 4  # Process 4 questions at a time (balance speed/memory)
        
        # Process questions in batches
        for i in range(0, len(questions), batch_size):
            batch = questions[i:i+batch_size]
            batch_answers = process_batch(batch)
            answers.extend(batch_answers)
            
            # Progress logging
            if (i + batch_size) % 50 == 0:
                processed = min(i + batch_size, len(questions))
                print(f"[INFO] Processed {processed}/{len(questions)} questions")
        
        print(f"[INFO] Completed all {len(questions)} questions")
        return answers
    
    return pipeline