import argparse, os, yaml, json, numpy as np, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
# For simplicity, baseline store already prints metrics in train.py.
# This script can be extended to load saved models and re-evaluate on a held-out set.
def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_dir = os.path.join(cfg["output_dir"], cfg["run_name"])
    with open(os.path.join(run_dir, "metrics.json")) as f:
        metrics = json.load(f)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    main(p.parse_args())
