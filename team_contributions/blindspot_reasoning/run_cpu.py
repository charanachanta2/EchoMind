"""
run_cpu.py -- ONE command for everything that works on a normal laptop (no GPU needed):
    1. installs the small packages it needs
    2. trains the baseline on data/blind_spot_multilabel.csv (included in the zip)
    3. evaluates it on all test splits, runs the demo
    4. if your Kaggle Psych_data.csv is in data/, makes data/gold_sheet.csv for hand-labelling

    python run_cpu.py
"""
import json
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def run(title, cmd, fatal=True):
    print(f"\n=== {title} ===", flush=True)
    if subprocess.run([sys.executable] + cmd).returncode != 0:
        print(f"\n[{'STOPPED' if fatal else 'SKIPPED'}] '{title}' failed. Copy ALL the text above from the line "
              f"'=== {title}' and send it to me.")
        if fatal:
            sys.exit(1)


print("=== Checking packages ===")
pkgs = {"sklearn": "scikit-learn", "pandas": "pandas", "numpy": "numpy",
        "scipy": "scipy", "matplotlib": "matplotlib", "joblib": "joblib"}
missing = []
for mod, name in pkgs.items():
    try:
        __import__(mod)
    except ImportError:
        missing.append(name)
if missing:
    print("installing:", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", *missing])
else:
    print("all packages present")

if not os.path.exists("data/blind_spot_multilabel.csv"):
    sys.exit("[STOPPED] data/blind_spot_multilabel.csv is missing. Re-extract the zip, or run: python prepare_dataset.py")

run("1/4 train baseline", ["train_baseline.py"])
run("2/4 evaluate", ["evaluate.py", "--baseline", "models/baseline.joblib"])
run("3/4 demo", ["reasoning_engine.py", "--demo"])
run("4/4 hand-label sheet from your Kaggle file", ["make_gold_sheet.py"], fatal=False)

m = json.load(open("results/baseline/metrics.json"))
print("\n=================== DONE ===================")
for split, v in m.items():
    print(f"{split:18s} macro-F1 {v['macro_f1']:.3f} | micro-F1 {v['micro_f1']:.3f}")
print("\nResults/plots: results/baseline/   Demo: results/demo_outputs.md   Hand-label sheet: data/gold_sheet.csv")
