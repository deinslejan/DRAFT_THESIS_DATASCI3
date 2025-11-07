"""
Runs the main ASL translation pipeline steps sequentially.

Assumes:
1. I3D features have been extracted (run scripts/train_i3d_features.py).
2. T5 model has been trained (run scripts/train_t5_translator.py).
"""
import subprocess
import sys
import os
import time

# Ensure the project root is in the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import config_exp2 as config # Now we can import config

def run_script(script_name, args=None):
    """Runs a script using python -m and checks for errors."""
    module_path = f"scripts.{script_name}"
    command = [sys.executable, "-m", module_path]
    if args:
        command.extend(args)

    print("\n" + "="*80)
    print(f"RUNNING: {' '.join(command)}")
    print("="*80)
    start_time = time.time()

    # Use check=False and capture_output=True to handle errors manually and print output
    process = subprocess.run(command, capture_output=True, text=True, check=False)

    end_time = time.time()
    duration = end_time - start_time
    print(f"\n--- Output for {script_name} ---")
    print(process.stdout)
    if process.stderr:
        print(f"\n--- Errors/Warnings for {script_name} ---")
        print(process.stderr)
    print(f"--- Finished {script_name} in {duration:.2f} seconds ---")

    if process.returncode != 0:
        print(f"\n[ERROR] Script {script_name} failed with exit code {process.returncode}!")
        return False # Indicate failure
    return True # Indicate success

def main():
    """Defines the sequence of pipeline steps to run."""
    print("Starting Full Pipeline Execution...")
    print(f"Project Root: {project_root}")
    print(f"Using Python: {sys.executable}")
    print("="*80)

    # Define the sequence of scripts to run (excluding long initial steps)
    pipeline_steps = [
        "create_multi_templates",
        "create_sov_feature_dataset",
        "evaluate_word_dtw",
        "evaluate_sov_dtw",
        "evaluate_sov_translation",
    ]

    # Check for necessary input files before starting
    print("Checking prerequisites...")
    i3d_features_exist = os.path.exists(config.FEATURES_OUTPUT_FILE)
    t5_model_exist = os.path.exists(os.path.join(config.T5_MODEL_OUTPUT_DIR, 'pytorch_model.bin')) # Check for a specific file

    if not i3d_features_exist:
        print(f"\n[ERROR] I3D features not found at: {config.FEATURES_OUTPUT_FILE}")
        print("Please run 'python -m scripts.train_i3d_features' first.")
        return

    if not t5_model_exist:
        print(f"\n[ERROR] Trained T5 model not found in: {config.T5_MODEL_OUTPUT_DIR}")
        print("Please run 'python -m scripts.train_t5_translator' first.")
        return

    print("Prerequisites met. Starting pipeline...")

    # Run each step
    for step_script in pipeline_steps:
        success = run_script(step_script)
        if not success:
            print(f"\nPipeline stopped due to error in script: {step_script}")
            break # Stop if a step fails
    else: # This else block runs only if the loop completed without a 'break'
        print("\n" + "="*80)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*80)


if __name__ == "__main__":
    main()