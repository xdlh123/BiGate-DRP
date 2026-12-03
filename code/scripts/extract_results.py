
import torch, json, os, re, glob
from collections import defaultdict

BASE = "/path/to/project/pre_train"
CKPT_DIR = os.path.join(BASE, "checkpoints")
LOG_DIR = os.path.join(BASE, "logs")

def extract_metrics_from_log(log_path, run_name_prefix):
    """Parse all metrics from a training log file."""
    results = []
    current_run = None
    with open(log_path) as f:
        for line in f:
            m = re.match(r'--- \[([^\]]+)\] (\S+) ---', line)
            if m:
                current_run = m.group(2)
            # Test line
            m2 = re.search(r'\[测试\].*?MSE=([0-9.]+).*?RMSE=([0-9.]+).*?MAE=([0-9.]+).*?PCC=([0-9.\-]+).*?R²=([0-9.\-]+)', line)
            if m2 and current_run:
                results.append({
                    'run_name': current_run,
                    'mse': float(m2.group(1)),
                    'rmse': float(m2.group(2)),
                    'mae': float(m2.group(3)),
                    'pcc': float(m2.group(4)),
                    'r2': float(m2.group(5)),
                    'epoch': 'final_test',
                    'source': 'log_test'
                })
    return results

def extract_from_checkpoint(ckpt_subdir):
    """Load all metrics from best.pth checkpoint."""
    bp = os.path.join(CKPT_DIR, ckpt_subdir, 'best.pth')
    if not os.path.exists(bp):
        return None
    ckpt = torch.load(bp, map_location='cpu', weights_only=False)
    result = {'run_name': ckpt_subdir}
    if 'val_metrics' in ckpt:
        for k, v in ckpt['val_metrics'].items():
            result[f'val_{k}'] = v
    if 'test_metrics' in ckpt:
        for k, v in ckpt['test_metrics'].items():
            result[f'test_{k}'] = v
    result['epoch'] = ckpt.get('epoch', -1)
    result['baseline'] = ckpt.get('baseline', 'N/A')
    return result

def print_metrics_table(rows, title, metric_keys):
    """Print a formatted metrics table."""
    print(f"\n{'='*80}")
    print(f" {title}")
    print(f"{'='*80}")
    if not rows:
        print(" (no data)")
        return
    # Header
    header = f"{'Run':<30}" + "".join(f"{k:>12}" for k in metric_keys)
    print(header)
    print("-" * len(header))
    for r in rows:
        vals = "".join(f"{r.get(k, 'N/A'):>12.4f}" if isinstance(r.get(k), (int, float)) else f"{str(r.get(k, 'N/A')):>12}" for k in metric_keys)
        print(f"{r.get('run_name', '?'):<30}{vals}")

# ========== PT TUNING ==========
print("\n" + "="*80)
print(" PT HYPERPARAMETER TUNING RESULTS")
print("="*80)

log_path = os.path.join(LOG_DIR, "pt_tuning.log")
if os.path.exists(log_path):
    print(f"\nLog found: {log_path}")
    log_results = extract_metrics_from_log(log_path, "pt_tuning")
    # Filter to test results
    test_results = [r for r in log_results if r.get('source') == 'log_test']
    if test_results:
        # Get best per run
        per_run = defaultdict(list)
        for r in test_results:
            per_run[r['run_name']].append(r)
        best_per_run = []
        for run_name, metrics in per_run.items():
            best = max(metrics, key=lambda x: x['pcc'])
            best_per_run.append(best)
        metric_keys = ['mse', 'rmse', 'mae', 'pcc', 'r2']
        print_metrics_table(best_per_run, "PT Tuning - Best Test Metrics per Run (from log)", metric_keys)
    else:
        print("No test metrics found in log yet.")
else:
    print(f"Log not found: {log_path}")

# Also check checkpoints
ckpt_tuning = sorted([d for d in os.listdir(CKPT_DIR) if d.startswith('pt_tuning_')])
if ckpt_tuning:
    print(f"\nPT Tuning checkpoints found: {ckpt_tuning}")
    ckpt_results = []
    for d in ckpt_tuning:
        r = extract_from_checkpoint(d)
        if r:
            ckpt_results.append(r)
    if ckpt_results:
        metric_keys = [k for k in ckpt_results[0].keys() if k not in ('run_name', 'epoch', 'baseline')]
        print_metrics_table(ckpt_results, "PT Tuning - Checkpoint Metrics", metric_keys)

# ========== COLD START CELL ==========
print("\n" + "="*80)
print(" COLD START CELL RESULTS")
print("="*80)

log_path = os.path.join(LOG_DIR, "cold_start_cell.log")
if os.path.exists(log_path):
    print(f"\nLog found: {log_path}")
    log_results = extract_metrics_from_log(log_path, "cs_cell")
    test_results = [r for r in log_results if r.get('source') == 'log_test']
    if test_results:
        metric_keys = ['mse', 'rmse', 'mae', 'pcc', 'r2']
        print_metrics_table(test_results, "CS Cell - Test Metrics (from log)", metric_keys)
    else:
        print("No test metrics found in log yet.")
else:
    print(f"Log not found: {log_path}")

# Check cs_cell checkpoints
ckpt_cs = sorted([d for d in os.listdir(CKPT_DIR) if d.startswith('cs_cell_')])
if ckpt_cs:
    print(f"\nCS Cell checkpoints found: {ckpt_cs}")
    ckpt_results = []
    for d in ckpt_cs:
        r = extract_from_checkpoint(d)
        if r:
            ckpt_results.append(r)
    if ckpt_results:
        metric_keys = [k for k in ckpt_results[0].keys() if k not in ('run_name', 'epoch', 'baseline')]
        print_metrics_table(ckpt_results, "CS Cell - Checkpoint Metrics", metric_keys)
else:
    print("No CS Cell checkpoints yet.")

print("\n=== DONE ===")
