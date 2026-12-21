"""Run the whole ML pipeline:  python run_all.py"""
import subprocess
import sys

for step in ["step1_prepare_data.py", "step2_extract_features.py",
             "step3_train_models.py", "step4_evaluate.py"]:
    print("\n" + "=" * 60 + f"\nRunning {step}\n" + "=" * 60)
    if subprocess.run([sys.executable, step]).returncode != 0:
        raise SystemExit(f"{step} failed")
print("\nAll done. Models are in artifacts/, reports in reports/.")
