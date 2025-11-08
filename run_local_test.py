# import time
# import json
# import os
# from datetime import datetime
# from inferencePipeline import loadPipeline

# # ------------------------------------------------------------
# # Load the inference pipeline
# # ------------------------------------------------------------
# pipeline = loadPipeline.loadPipeline()

# # Import model_name from your pipeline (for logging and file naming)
# model_name = loadPipeline.model_name

# # ------------------------------------------------------------
# # Question Bank: 5 per subject (Algebra, Geography, History)
# # ------------------------------------------------------------
# questions = [
#     # --- Algebra ---
#     {"questionID": "ALG001", "question": "Solve for x: 3x + 5 = 14."},
#     {"questionID": "ALG002", "question": "What is the value of x if 2x² = 50?"},
#     {"questionID": "ALG003", "question": "Simplify the expression: (2x + 3)(x - 4)."},
#     {"questionID": "ALG004", "question": "If f(x) = 2x + 1, find f(5)."},
#     {"questionID": "ALG005", "question": "What is the slope of the line 2y - 4x + 8 = 0?"},

#     # --- Geography ---
#     {"questionID": "GEO001", "question": "What is the capital city of Japan?"},
#     {"questionID": "GEO002", "question": "Name the longest river in the world."},
#     {"questionID": "GEO003", "question": "Which continent is the Sahara Desert located in?"},
#     {"questionID": "GEO004", "question": "What ocean lies on the east coast of Africa?"},
#     {"questionID": "GEO005", "question": "Which country has the largest population in the world?"},

#     # --- History ---
#     {"questionID": "HIS001", "question": "Who was the first President of the United States?"},
#     {"questionID": "HIS002", "question": "In which year did World War II end?"},
#     {"questionID": "HIS003", "question": "Who discovered penicillin?"},
#     {"questionID": "HIS004", "question": "What ancient civilization built the pyramids?"},
#     {"questionID": "HIS005", "question": "What was the name of the ship that sank in 1912 after hitting an iceberg?"}
# ]

# # ------------------------------------------------------------
# # Run the inference pipeline and measure time
# # ------------------------------------------------------------
# print(f"🚀 Running inference for model: {model_name}")
# start_time = time.perf_counter()
# answers = pipeline(questions)
# elapsed = time.perf_counter() - start_time

# # ------------------------------------------------------------
# # Combine questions and answers (ensures traceability)
# # ------------------------------------------------------------
# results = []
# for q, a in zip(questions, answers):
#     results.append({
#         "questionID": q["questionID"],
#         "question": q["question"],
#         "answer": a.get("answer", "")
#     })

# # ------------------------------------------------------------
# # Prepare results directory and file
# # ------------------------------------------------------------
# os.makedirs("results", exist_ok=True)
# model_short = model_name.split("/")[-1].replace(".", "-")
# timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
# output_path = os.path.join("results_2", f"results_{model_short}_{timestamp}.json")

# # ------------------------------------------------------------
# # Save everything to JSON
# # ------------------------------------------------------------
# output_data = {
#     "model_name": model_name,
#     "timestamp": timestamp,
#     "elapsed_time_seconds": elapsed,
#     "num_questions": len(results),
#     "results": results
# }

# with open(output_path, "w") as f:
#     json.dump(output_data, f, indent=4)

# print(f"✅ Results saved to: {output_path}")
# print(f"🕒 Total inference time: {elapsed:.2f} seconds")

# import time
# import json
# import os
# from datetime import datetime
# from inferencePipeline import loadPipeline

# # ------------------------------------------------------------
# # Load the inference pipeline (NOT TIMED)
# # ------------------------------------------------------------
# print("=" * 60)
# print("TECH ARENA 2025 - Inference Pipeline Test")
# print("=" * 60)

# load_start = time.perf_counter()
# pipeline = loadPipeline.loadPipeline()
# load_time = time.perf_counter() - load_start

# print(f"\n✓ Pipeline loaded in {load_time:.2f} seconds")
# print(f"✓ Model: {loadPipeline.model_name}")
# print("=" * 60)

# # ------------------------------------------------------------
# # Question Bank: 5 per subject (Algebra, Geography, History)
# # ------------------------------------------------------------
# questions = [
#     # --- Algebra ---
#     {"questionID": "ALG001", "question": "Solve for x: 3x + 5 = 14."},
#     {"questionID": "ALG002", "question": "What is the value of x if 2x² = 50?"},
#     {"questionID": "ALG003", "question": "Simplify the expression: (2x + 3)(x - 4)."},
#     {"questionID": "ALG004", "question": "If f(x) = 2x + 1, find f(5)."},
#     {"questionID": "ALG005", "question": "What is the slope of the line 2y - 4x + 8 = 0?"},
    
#     # --- Geography ---
#     {"questionID": "GEO001", "question": "What is the capital city of Japan?"},
#     {"questionID": "GEO002", "question": "Name the longest river in the world."},
#     {"questionID": "GEO003", "question": "Which continent is the Sahara Desert located in?"},
#     {"questionID": "GEO004", "question": "What ocean lies on the east coast of Africa?"},
#     {"questionID": "GEO005", "question": "Which country has the largest population in the world?"},
    
#     # --- History ---
#     {"questionID": "HIS001", "question": "Who was the first President of the United States?"},
#     {"questionID": "HIS002", "question": "In which year did World War II end?"},
#     {"questionID": "HIS003", "question": "Who discovered penicillin?"},
#     {"questionID": "HIS004", "question": "What ancient civilization built the pyramids?"},
#     {"questionID": "HIS005", "question": "What was the name of the ship that sank in 1912 after hitting an iceberg?"}
# ]

# # ------------------------------------------------------------
# # Run the inference pipeline and measure time (TIMED)
# # ------------------------------------------------------------
# print(f"\n🚀 Starting inference on {len(questions)} questions...")
# print("=" * 60)

# start_time = time.perf_counter()
# answers = pipeline(questions)
# elapsed = time.perf_counter() - start_time

# print("=" * 60)
# print(f"✓ Inference completed!")
# print(f"🕒 Total inference time: {elapsed:.2f} seconds")
# print(f"⚡ Average per question: {elapsed/len(questions):.2f} seconds")
# print("=" * 60)

# # ------------------------------------------------------------
# # Combine questions and answers (ensures traceability)
# # ------------------------------------------------------------
# results = []
# for q, a in zip(questions, answers):
#     results.append({
#         "questionID": q["questionID"],
#         "question": q["question"],
#         "answer": a.get("answer", "")
#     })

# # ------------------------------------------------------------
# # Display sample answers
# # ------------------------------------------------------------
# print("\n📝 Sample Answers:")
# print("-" * 60)
# for i, result in enumerate(results[:3]):  # Show first 3
#     print(f"\nQ{i+1} [{result['questionID']}]: {result['question']}")
#     print(f"A: {result['answer']}")
# print("-" * 60)

# # ------------------------------------------------------------
# # Prepare results directory and file
# # ------------------------------------------------------------
# os.makedirs("results_cpu_heavily_optimised", exist_ok=True)
# model_short = loadPipeline.model_name.split("/")[-1].replace(".", "-")
# timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
# output_path = os.path.join("results_cpu_heavily_optimised", f"results_{model_short}_{timestamp}.json")

# # ------------------------------------------------------------
# # Save everything to JSON
# # ------------------------------------------------------------
# output_data = {
#     "model_name": loadPipeline.model_name,
#     "timestamp": timestamp,
#     "load_time_seconds": load_time,
#     "inference_time_seconds": elapsed,
#     "avg_time_per_question": elapsed / len(questions),
#     "num_questions": len(results),
#     "results": results
# }

# with open(output_path, "w", encoding="utf-8") as f:
#     json.dump(output_data, f, indent=4, ensure_ascii=False)

# print(f"\n✅ Results saved to: {output_path}")
# print("=" * 60)

# import time
# import json
# import os
# from datetime import datetime
# from inferencePipeline import loadPipeline

# # ------------------------------------------------------------
# # Load the inference pipeline (NOT TIMED)
# # ------------------------------------------------------------
# print("=" * 60)
# print("TECH ARENA 2025 - Inference Pipeline Test")
# print("=" * 60)

# load_start = time.perf_counter()
# pipeline = loadPipeline.loadPipeline()
# load_time = time.perf_counter() - load_start

# print(f"\n✓ Pipeline loaded in {load_time:.2f} seconds")
# print(f"✓ Model: {loadPipeline.model_name}")
# print("=" * 60)

# # ------------------------------------------------------------
# # Question Bank: 5 per subject (Algebra, Geography, History)
# # ------------------------------------------------------------
# questions = [
#     # --- Algebra ---
#     {"questionID": "ALG001", "question": "Solve for x: 3x + 5 = 14."},
#     {"questionID": "ALG002", "question": "What is the value of x if 2x² = 50?"},
#     {"questionID": "ALG003", "question": "Simplify the expression: (2x + 3)(x - 4)."},
#     {"questionID": "ALG004", "question": "If f(x) = 2x + 1, find f(5)."},
#     {"questionID": "ALG005", "question": "What is the slope of the line 2y - 4x + 8 = 0?"},
    
#     # --- Geography ---
#     {"questionID": "GEO001", "question": "What is the capital city of Japan?"},
#     {"questionID": "GEO002", "question": "Name the longest river in the world."},
#     {"questionID": "GEO003", "question": "Which continent is the Sahara Desert located in?"},
#     {"questionID": "GEO004", "question": "What ocean lies on the east coast of Africa?"},
#     {"questionID": "GEO005", "question": "Which country has the largest population in the world?"},
    
#     # --- History ---
#     {"questionID": "HIS001", "question": "Who was the first President of the United States?"},
#     {"questionID": "HIS002", "question": "In which year did World War II end?"},
#     {"questionID": "HIS003", "question": "Who discovered penicillin?"},
#     {"questionID": "HIS004", "question": "What ancient civilization built the pyramids?"},
#     {"questionID": "HIS005", "question": "What was the name of the ship that sank in 1912 after hitting an iceberg?"}
# ]

# # ------------------------------------------------------------
# # Run the inference pipeline and measure time (TIMED)
# # ------------------------------------------------------------
# print(f"\n🚀 Starting inference on {len(questions)} questions...")
# print("=" * 60)

# start_time = time.perf_counter()
# answers = pipeline(questions)
# elapsed = time.perf_counter() - start_time

# print("=" * 60)
# print(f"✓ Inference completed!")
# print(f"🕒 Total inference time: {elapsed:.2f} seconds")
# print(f"⚡ Average per question: {elapsed/len(questions):.2f} seconds")
# print("=" * 60)

# # ------------------------------------------------------------
# # Helper function to extract subject from questionID
# # ------------------------------------------------------------
# def extract_subject(question_id):
#     """Extract subject from questionID prefix (e.g., ALG001 -> Algebra)"""
#     prefix = question_id[:3].upper()
#     subject_map = {
#         "ALG": "Algebra",
#         "GEO": "Geography",
#         "HIS": "History"
#     }
#     return subject_map.get(prefix, "Unknown")

# # ------------------------------------------------------------
# # Combine questions and answers (ensures traceability)
# # ------------------------------------------------------------
# results = []
# for q, a in zip(questions, answers):
#     results.append({
#         "questionID": q["questionID"],
#         "subject": extract_subject(q["questionID"]),
#         "question": q["question"],
#         "answer": a.get("answer", "")
#     })

# # ------------------------------------------------------------
# # Display sample answers
# # ------------------------------------------------------------
# print("\n📝 Sample Answers:")
# print("-" * 60)
# for i, result in enumerate(results[:3]):  # Show first 3
#     print(f"\nQ{i+1} [{result['questionID']}] - {result['subject']}: {result['question']}")
#     print(f"A: {result['answer']}")
# print("-" * 60)

# # ------------------------------------------------------------
# # Prepare results directory and file
# # ------------------------------------------------------------
# os.makedirs("results_cpu_heavily_optimised", exist_ok=True)
# model_short = loadPipeline.model_name.split("/")[-1].replace(".", "-")
# timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
# output_path = os.path.join("results_cpu_heavily_optimised", f"results_{model_short}_{timestamp}.json")

# # ------------------------------------------------------------
# # Save everything to JSON
# # ------------------------------------------------------------
# output_data = {
#     "model_name": loadPipeline.model_name,
#     "timestamp": timestamp,
#     "load_time_seconds": load_time,
#     "inference_time_seconds": elapsed,
#     "avg_time_per_question": elapsed / len(questions),
#     "num_questions": len(results),
#     "results": results
# }

# with open(output_path, "w", encoding="utf-8") as f:
#     json.dump(output_data, f, indent=4, ensure_ascii=False)

# print(f"\n✅ Results saved to: {output_path}")
# print("=" * 60)

"""
Local Test Script for Tech Arena 2025 Submission
Run this BEFORE submitting to verify everything works!
"""

import time
import sys
import os

def test_import():
    """Test 1: Can we import the package?"""
    print("=" * 60)
    print("TEST 1: Import Test")
    print("=" * 60)
    try:
        from inferencePipeline import loadPipeline
        print("✓ Successfully imported inferencePipeline.loadPipeline")
        return True, loadPipeline
    except ImportError as e:
        print(f"✗ FAILED to import: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure inferencePipeline/ folder exists")
        print("2. Ensure __init__.py exists in inferencePipeline/")
        print("3. Run from the directory ABOVE inferencePipeline/")
        return False, None

def test_model_name(loadPipeline_module):
    """Test 2: Does model_name exist?"""
    print("\n" + "=" * 60)
    print("TEST 2: Model Name Check")
    print("=" * 60)
    try:
        model_name = loadPipeline_module.model_name
        print(f"✓ Found model_name: {model_name}")
        
        # Verify it's a valid model
        valid_models = [
            "google/embeddinggemma-300m",
            "google/gemma-3-270m-it",
            "google/gemma-3-1b-it", 
            "google/gemma-3-4b-it",
            "meta-llama/Llama-3.2-1B-Instruct",
            "meta-llama/Llama-3.2-3B-Instruct",
            "Qwen/Qwen3-Embedding-0.6B",
            "Qwen/Qwen3-0.6B",
            "Qwen/Qwen3-1.7B",
            "Qwen/Qwen3-4B"
        ]
        
        if model_name in valid_models:
            print(f"✓ Model is in allowed list")
        else:
            print(f"⚠ WARNING: Model may not be in official list")
            print(f"   Allowed models: {', '.join(valid_models)}")
        
        return True
    except AttributeError:
        print("✗ FAILED: model_name variable not found")
        print("   Add 'model_name = \"Qwen/Qwen3-4B\"' at module level")
        return False

def test_load_pipeline(loadPipeline_module):
    """Test 3: Can we load the pipeline?"""
    print("\n" + "=" * 60)
    print("TEST 3: Pipeline Loading")
    print("=" * 60)
    try:
        load_start = time.perf_counter()
        pipeline = loadPipeline_module.loadPipeline()
        load_time = time.perf_counter() - load_start
        
        print(f"✓ Pipeline loaded successfully")
        print(f"✓ Load time: {load_time:.2f} seconds")
        
        if not callable(pipeline):
            print("✗ FAILED: loadPipeline() did not return a callable")
            return False, None
        
        print("✓ Returned object is callable")
        return True, pipeline
        
    except Exception as e:
        print(f"✗ FAILED to load pipeline: {e}")
        return False, None

def test_inference(pipeline):
    """Test 4: Can we run inference?"""
    print("\n" + "=" * 60)
    print("TEST 4: Inference Test")
    print("=" * 60)
    
    test_questions = [
        {"questionID": "TEST_ALG_001", "question": "What is 5 + 3?"},
        {"questionID": "TEST_GEO_001", "question": "What is the capital of France?"},
        {"questionID": "TEST_HIS_001", "question": "Who was the first president of the United States?"}
    ]
    
    try:
        print(f"Running inference on {len(test_questions)} test questions...")
        
        start_time = time.perf_counter()
        answers = pipeline(test_questions)
        elapsed = time.perf_counter() - start_time
        
        print(f"✓ Inference completed in {elapsed:.2f} seconds")
        print(f"✓ Average: {elapsed/len(test_questions):.2f} sec/question")
        
        # Verify answer format
        if not isinstance(answers, list):
            print("✗ FAILED: Pipeline did not return a list")
            return False
        
        if len(answers) != len(test_questions):
            print(f"✗ FAILED: Expected {len(test_questions)} answers, got {len(answers)}")
            return False
        
        print(f"✓ Returned correct number of answers ({len(answers)})")
        
        # Check each answer
        for i, ans in enumerate(answers):
            if not isinstance(ans, dict):
                print(f"✗ FAILED: Answer {i} is not a dict")
                return False
            
            if "questionID" not in ans:
                print(f"✗ FAILED: Answer {i} missing 'questionID'")
                return False
            
            if "answer" not in ans:
                print(f"✗ FAILED: Answer {i} missing 'answer'")
                return False
            
            if ans["questionID"] != test_questions[i]["questionID"]:
                print(f"✗ FAILED: QuestionID mismatch at index {i}")
                return False
            
            if len(ans["answer"]) > 5000:
                print(f"⚠ WARNING: Answer {i} exceeds 5000 character limit")
        
        print("✓ All answers have correct format")
        
        # Display sample answers
        print("\n" + "-" * 60)
        print("Sample Answers:")
        print("-" * 60)
        for i, ans in enumerate(answers):
            q = test_questions[i]
            print(f"\nQ{i+1} [{q['questionID']}]: {q['question']}")
            print(f"A: {ans['answer']}")
        print("-" * 60)
        
        return True
        
    except Exception as e:
        print(f"✗ FAILED during inference: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_package_structure():
    """Test 5: Verify package structure"""
    print("\n" + "=" * 60)
    print("TEST 5: Package Structure")
    print("=" * 60)
    
    required_files = [
        "inferencePipeline/__init__.py",
        "inferencePipeline/loadPipeline.py",
        "inferencePipeline/requirements.txt"
    ]
    
    all_exist = True
    for filepath in required_files:
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            print(f"✓ {filepath} ({size} bytes)")
        else:
            print(f"✗ MISSING: {filepath}")
            all_exist = False
    
    return all_exist

def main():
    """Run all tests"""
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "TECH ARENA 2025 - SUBMISSION VALIDATOR" + " " * 10 + "║")
    print("╚" + "═" * 58 + "╝\n")
    
    results = []
    
    # Test 1: Import
    success, loadPipeline_module = test_import()
    results.append(("Import Test", success))
    if not success:
        print("\n⚠ Cannot proceed without successful import")
        return
    
    # Test 2: Model name
    success = test_model_name(loadPipeline_module)
    results.append(("Model Name", success))
    
    # Test 3: Load pipeline
    success, pipeline = test_load_pipeline(loadPipeline_module)
    results.append(("Pipeline Loading", success))
    if not success:
        print("\n⚠ Cannot proceed without successful pipeline loading")
        return
    
    # Test 4: Inference
    success = test_inference(pipeline)
    results.append(("Inference", success))
    
    # Test 5: Package structure
    success = test_package_structure()
    results.append(("Package Structure", success))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8} - {test_name}")
    
    all_passed = all(result[1] for result in results)
    
    print("=" * 60)
    if all_passed:
        print("🎉 ALL TESTS PASSED! Ready to submit!")
        print("\nNext steps:")
        print("1. cd .. (go to parent directory)")
        print("2. zip -r inferencePipeline.zip inferencePipeline/")
        print("3. Upload to competition platform")
    else:
        print("⚠ SOME TESTS FAILED - Fix issues before submitting")
        print("\nReview the error messages above and fix the issues.")
    print("=" * 60)

if __name__ == "__main__":
    main()