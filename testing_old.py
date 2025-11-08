# #!/usr/bin/env python3
# """
# Local Testing Script for LLM Inference Pipeline
# Tests with 10 sample questions across Algebra, Geography, and History.

# USAGE:
#     python run_local_test.py

# REQUIREMENTS:
#     1. Save your pipeline code as 'inferencePipeline.py' in the same directory
#     2. Install dependencies: pip install -r requirements.txt
#     3. Run this script: python run_local_test.py
# """

# import time
# import json
# import sys
# import os
# from typing import List, Dict

# # Add the parent directory to path to import inferencePipeline
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# try:
#     from inferencePipeline import loadPipeline
# except ImportError as e:
#     print("\n" + "=" * 80)
#     print("❌ ERROR: Could not import loadPipeline from inferencePipeline")
#     print("=" * 80)
#     print("\nPlease ensure:")
#     print("1. Your pipeline code is saved as 'inferencePipeline.py'")
#     print("2. The file is in the same directory as this test script")
#     print("3. The file contains a 'loadPipeline()' function")
#     print(f"\nImport error details: {e}")
#     print("=" * 80 + "\n")
#     sys.exit(1)


# # Sample test questions covering all three subjects
# TEST_QUESTIONS = [
#     # === ALGEBRA QUESTIONS ===
#     {
#         "questionID": "test-algebra-1",
#         "question": "Solve for x: 2x + 5 = 15"
#     },
#     {
#         "questionID": "test-algebra-2",
#         "question": "Calculate: 3 * 4 + 2 * 5"
#     },
#     {
#         "questionID": "test-algebra-3",
#         "question": "What is the square root of 144?"
#     },
#     {
#         "questionID": "test-algebra-4",
#         "question": "If y = 2x + 3 and x = 5, what is y?"
#     },
    
#     # === GEOGRAPHY QUESTIONS ===
#     {
#         "questionID": "test-geography-1",
#         "question": "What is the capital of France?"
#     },
#     {
#         "questionID": "test-geography-2",
#         "question": "Which continent is Egypt located on?"
#     },
#     {
#         "questionID": "test-geography-3",
#         "question": "What is the longest river in the world?"
#     },
    
#     # === HISTORY QUESTIONS ===
#     {
#         "questionID": "test-history-1",
#         "question": "Who was the first President of the United States?"
#     },
#     {
#         "questionID": "test-history-2",
#         "question": "In what year did World War II end?"
#     },
#     {
#         "questionID": "test-history-3",
#         "question": "What ancient civilization built the pyramids in Egypt?"
#     }
# ]


# def print_header(text: str):
#     """Print a formatted header."""
#     print("\n" + "=" * 80)
#     print(f"  {text}")
#     print("=" * 80 + "\n")


# def print_separator():
#     """Print a visual separator."""
#     print("-" * 80)


# def format_answer(answer: str, max_length: int = 150) -> str:
#     """Format answer for display, truncating if too long."""
#     if len(answer) <= max_length:
#         return answer
#     return answer[:max_length] + "... (truncated for display)"


# def validate_answer(answer_obj: Dict, question_id: str) -> tuple[bool, str]:
#     """
#     Validate answer format and constraints per challenge requirements.
#     Returns (is_valid, error_message)
#     """
#     if not isinstance(answer_obj, dict):
#         return False, f"Answer is not a dictionary, got {type(answer_obj)}"
    
#     if "questionID" not in answer_obj:
#         return False, "Missing 'questionID' field"
    
#     if "answer" not in answer_obj:
#         return False, "Missing 'answer' field"
    
#     if answer_obj["questionID"] != question_id:
#         return False, f"QuestionID mismatch: expected '{question_id}', got '{answer_obj['questionID']}'"
    
#     answer_text = answer_obj["answer"]
#     if not isinstance(answer_text, str):
#         return False, f"'answer' field must be a string, got {type(answer_text)}"
    
#     if len(answer_text) > 5000:
#         return False, f"Answer exceeds 5000 characters (length: {len(answer_text)})"
    
#     if len(answer_text) == 0:
#         return False, "Answer is empty"
    
#     return True, "Valid"


# def detect_subject(question: str) -> str:
#     """Detect the subject of a question for categorization."""
#     q_lower = question.lower()
#     if any(word in q_lower for word in ["solve", "calculate", "equation", "x=", "algebra"]):
#         return "Algebra"
#     elif any(word in q_lower for word in ["capital", "country", "continent", "river", "geography"]):
#         return "Geography"
#     elif any(word in q_lower for word in ["who", "when", "year", "history", "president", "war"]):
#         return "History"
#     return "Unknown"


# def main():
#     """Main test execution."""
#     print_header("LLM INFERENCE PIPELINE - LOCAL TEST")
#     print(f"Testing with {len(TEST_QUESTIONS)} sample questions")
#     print(f"Location: {os.path.abspath(__file__)}")
    
#     # Step 1: Load the pipeline
#     print_separator()
#     print("📦 STEP 1: Loading Pipeline...")
#     print_separator()
    
#     try:
#         load_start = time.perf_counter()
#         pipeline = loadPipeline()
#         load_time = time.perf_counter() - load_start
#         print(f"✅ Pipeline loaded successfully!")
#         print(f"⏱️  Load time: {load_time:.2f} seconds")
#     except Exception as e:
#         print(f"\n❌ ERROR loading pipeline:")
#         print(f"   {e}\n")
#         import traceback
#         traceback.print_exc()
#         print("\n" + "=" * 80)
#         sys.exit(1)
    
#     # Step 2: Run inference
#     print_header("STEP 2: Running Inference")
#     print("Processing questions... (this may take a few minutes on CPU)")
    
#     try:
#         inference_start = time.perf_counter()
#         answers = pipeline(TEST_QUESTIONS)
#         inference_time = time.perf_counter() - inference_start
        
#         print(f"\n✅ Inference completed!")
#         print(f"⏱️  Total inference time: {inference_time:.2f} seconds")
#         print(f"⏱️  Average per question: {inference_time/len(TEST_QUESTIONS):.2f} seconds")
        
#     except Exception as e:
#         print(f"\n❌ ERROR during inference:")
#         print(f"   {e}\n")
#         import traceback
#         traceback.print_exc()
#         print("\n" + "=" * 80)
#         sys.exit(1)
    
#     # Step 3: Validate and display results
#     print_header("STEP 3: Results & Validation")
    
#     if not isinstance(answers, list):
#         print(f"❌ FATAL ERROR: Pipeline returned {type(answers)} instead of list")
#         sys.exit(1)
    
#     if len(answers) != len(TEST_QUESTIONS):
#         print(f"⚠️  WARNING: Expected {len(TEST_QUESTIONS)} answers, got {len(answers)}")
    
#     # Track statistics
#     valid_count = 0
#     invalid_count = 0
#     subject_stats = {"Algebra": 0, "Geography": 0, "History": 0, "Unknown": 0}
    
#     # Display each Q&A pair
#     for i, (question, answer) in enumerate(zip(TEST_QUESTIONS, answers), 1):
#         subject = detect_subject(question['question'])
        
#         print(f"\n[Question {i}/{len(TEST_QUESTIONS)}] ID: {question['questionID']}")
#         print(f"Subject: {subject}")
#         print(f"Q: {question['question']}")
        
#         # Validate answer format
#         is_valid, validation_msg = validate_answer(answer, question['questionID'])
        
#         if is_valid:
#             valid_count += 1
#             subject_stats[subject] += 1
#             answer_preview = format_answer(answer['answer'])
#             print(f"A: {answer_preview}")
#             print(f"✅ VALID ({len(answer['answer'])} characters)")
#         else:
#             invalid_count += 1
#             print(f"❌ INVALID: {validation_msg}")
#             if isinstance(answer, dict) and "answer" in answer:
#                 print(f"A: {format_answer(str(answer['answer']))}")
    
#     # Step 4: Summary Statistics
#     print_header("STEP 4: Summary Statistics")
    
#     print("📊 ANSWER VALIDATION:")
#     print(f"   Total Questions:      {len(TEST_QUESTIONS)}")
#     print(f"   Valid Answers:        {valid_count} ✅")
#     print(f"   Invalid Answers:      {invalid_count} ❌")
#     print(f"   Success Rate:         {(valid_count/len(TEST_QUESTIONS)*100):.1f}%")
    
#     print("\n📚 BY SUBJECT:")
#     for subject, count in subject_stats.items():
#         if count > 0:
#             print(f"   {subject:15s}  {count} questions")
    
#     print("\n⏱️  PERFORMANCE METRICS:")
#     print(f"   Pipeline Load Time:   {load_time:.2f} seconds")
#     print(f"   Total Inference Time: {inference_time:.2f} seconds")
#     print(f"   Avg per Question:     {inference_time/len(TEST_QUESTIONS):.2f} seconds")
    
#     # Estimate for challenge (500 questions)
#     estimated_500 = (inference_time / len(TEST_QUESTIONS)) * 500
#     estimated_500_with_load = estimated_500 + load_time
    
#     print("\n🎯 CHALLENGE ESTIMATES (500 questions):")
#     print(f"   Estimated Inference:  {estimated_500:.1f} seconds ({estimated_500/60:.1f} minutes)")
#     print(f"   Est. Total (w/load):  {estimated_500_with_load:.1f} seconds ({estimated_500_with_load/60:.1f} minutes)")
#     print(f"   Challenge Limit:      7200 seconds (120 minutes)")
    
#     if estimated_500_with_load > 7200:
#         print("   ⚠️  WARNING: Estimated time EXCEEDS 2-hour limit!")
#         print("   💡 Consider: smaller model, fewer tokens, or more optimization")
#     elif estimated_500_with_load > 5400:  # 90 minutes
#         print("   ⚠️  CAUTION: Estimated time is close to the limit")
#     else:
#         print("   ✅ Estimated time is within safe limits")
#         buffer = 7200 - estimated_500_with_load
#         print(f"   📈 Time buffer: {buffer:.1f} seconds ({buffer/60:.1f} minutes)")
    
#     # Step 5: Save results
#     print_separator()
#     output_file = "test_results.json"
    
#     try:
#         results = {
#             "test_metadata": {
#                 "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
#                 "num_questions": len(TEST_QUESTIONS),
#                 "model_used": "google/gemma-3-1b-it"
#             },
#             "performance": {
#                 "load_time_seconds": round(load_time, 2),
#                 "inference_time_seconds": round(inference_time, 2),
#                 "avg_time_per_question": round(inference_time / len(TEST_QUESTIONS), 2),
#                 "estimated_time_500_questions": round(estimated_500, 2),
#                 "estimated_total_with_load": round(estimated_500_with_load, 2)
#             },
#             "validation": {
#                 "valid_count": valid_count,
#                 "invalid_count": invalid_count,
#                 "success_rate": round(valid_count / len(TEST_QUESTIONS) * 100, 1)
#             },
#             "subject_breakdown": subject_stats,
#             "questions_and_answers": [
#                 {
#                     "question": q,
#                     "answer": a,
#                     "subject": detect_subject(q['question'])
#                 }
#                 for q, a in zip(TEST_QUESTIONS, answers)
#             ]
#         }
        
#         with open(output_file, 'w', encoding='utf-8') as f:
#             json.dump(results, f, indent=2, ensure_ascii=False)
        
#         print(f"💾 Detailed results saved to: {output_file}")
        
#     except Exception as e:
#         print(f"⚠️  Could not save results file: {e}")
    
#     # Final status
#     print_header("TEST COMPLETE")
    
#     if invalid_count > 0:
#         print(f"⚠️  Test completed with {invalid_count} validation error(s)")
#         print("Please review the errors above and fix your pipeline.")
#         sys.exit(1)
#     else:
#         print("✅ ALL TESTS PASSED!")
#         print("Your pipeline is ready for submission.")
#         print("\nNext steps:")
#         print("1. Review the test_results.json file")
#         print("2. Ensure estimated time is within limits")
#         print("3. Package your submission as per challenge requirements")
#         sys.exit(0)


# if __name__ == "__main__":
#     try:
#         main()
#     except KeyboardInterrupt:
#         print("\n\n❌ Test interrupted by user (Ctrl+C)")
#         sys.exit(1)
#     except Exception as e:
#         print(f"\n\n❌ Unexpected error: {e}")
#         import traceback
#         traceback.print_exc()
#         sys.exit(1)

import time
import json
import os
from datetime import datetime
from inferencePipeline.loadPipeline import loadPipeline

# ------------------------------------------------------------
# Load the inference pipeline
# ------------------------------------------------------------
pipeline = loadPipeline()

# Extract model name dynamically from pipeline module
# (We expect the model_name variable to exist in loadPipeline.py)
from inferencePipeline.loadPipeline import model_name

# ------------------------------------------------------------
# Example questions for local testing
# ------------------------------------------------------------
questions = [
    {"questionID": "001", "question": "What is the capital of France?"},
    {"questionID": "002", "question": "Who discovered gravity?"},
    {"questionID": "003", "question": "Solve for x: 2x + 3 = 7."}
]

# ------------------------------------------------------------
# Run pipeline and measure time
# ------------------------------------------------------------
print(f"🚀 Running inference for model: {model_name}")
start_time = time.perf_counter()
answers = pipeline(questions)
elapsed = time.perf_counter() - start_time

# ------------------------------------------------------------
# Prepare results directory and file
# ------------------------------------------------------------
os.makedirs("results", exist_ok=True)

# Sanitize model name for filename
model_short = model_name.split("/")[-1].replace(".", "-")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = os.path.join("results", f"results_{model_short}_{timestamp}.json")

# ------------------------------------------------------------
# Combine data for logging
# ------------------------------------------------------------
output_data = {
    "model_name": model_name,
    "timestamp": timestamp,
    "elapsed_time_seconds": elapsed,
    "answers": answers
}

# ------------------------------------------------------------
# Save to JSON
# ------------------------------------------------------------
with open(output_path, "w") as f:
    json.dump(output_data, f, indent=4)

print(f"✅ Results saved to: {output_path}")
print(f"🕒 Total inference time: {elapsed:.2f} seconds")