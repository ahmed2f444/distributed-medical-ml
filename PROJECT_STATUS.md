# Project Status & Run Guide

**Project:** Distributed ML in Medical Image Processing  
**Reference Spec:** `../Distributed_ML_Medical_Image_Processing_Documentation.pdf`

---

## 1. What Was Built Till Now

### Dataset (Downloaded & Verified)
- **Dataset:** LGG Brain MRI Segmentation (`mateuszbuda/lgg-mri-segmentation`)
- **Path:** `data/lgg-mri-segmentation/kaggle_3m/`
- **Verified Contents:** 3,929 paired `.tif` MRI slices and `*_mask.tif` segmentation masks across 110 patients (duplicate archive copy removed).

### Project Code & Configs
- `configs/train_config.yaml` — Hyperparameters, preprocessing flags, `MedicalUNet` settings, and Gloo cluster defaults.
- `src/preprocessing.py` — Paired scan/mask discovery, deterministic patient-level train/val split (no slice leakage), FLAIR channel extraction, Gaussian denoising, geometric/contrast augmentations, and Z-score normalization.
- `src/dataset.py` — `LggMriSegmentationDataset` wrapper for `DistributedSampler`.
- `src/model.py` — Lightweight 2D `MedicalUNet` and `DiceCrossEntropyLoss`.
- `src/distributed.py` — PyTorch DDP (`gloo`) initialization (`torchrun` `env://` + single-node fallback), `OMP_NUM_THREADS` / `torch.set_num_threads()` pinning, and `reduce_mean` metric aggregation.
- `src/metrics.py` — Foreground Dice, IoU, pixel accuracy, and rank-0 CSV benchmark logger (`BenchmarkLogger`).
- `train_medical_ddp.py` — Main training, validation, rank-0 checkpointing, and epoch timing script.
- `scripts/check_cluster.py` — Phase 01 Gloo Ring All-Reduce connectivity test.
- `scripts/plot_benchmarks.py` — Phase 04 summary CSV and convergence/speedup PNG plot generator.
- `scripts/predict_overlay.py` — Standalone inference script generating FLAIR / Ground-Truth / Predicted tumor mask overlay PNGs.
- `dashboard.py` & `launch_dashboard.bat` — Streamlit web GUI for speedup KPIs, convergence charts, overlay gallery, and MRI slice browser.
- `run_cluster.bat`, `scripts/run_cluster.ps1`, `scripts/setup_ssh_keys.ps1` — One-click Windows launcher that boots both VMs, sets up passwordless ED25519 SSH keys (prompting for password only once on first setup), runs 2-node DDP training, generates plots/overlays, syncs `results/`, and opens the dashboard.
- `scripts/run_single_node.sh`, `scripts/run_master.sh`, `scripts/run_worker.sh` — Launch scripts for baseline and multi-VM runs.
- `tests/test_pipeline.py` — Unit tests for dataset discovery, preprocessing, benchmark plotting, and model/loss (`test_medical_unet_and_loss_when_torch_installed` skips on Windows until PyTorch is installed in the VMs).

---

## 2. What Was NOT Built or Done Yet

1. **Oracle VirtualBox VMs & Network Setup (Phase 01):**
   - Ubuntu Linux VMs have not been provisioned, cloned, assigned static IPs, or verified for `enp0s8` TCP/IP connectivity yet.
2. **Runtime PyTorch Execution & Training Verification (Phase 02–03):**
   - `torch` and `torchvision` are not installed on this Windows host, so `MedicalUNet`, `DiceCrossEntropyLoss`, `scripts/check_cluster.py`, `scripts/predict_overlay.py`, and `train_medical_ddp.py` have only been syntax-checked (`py -m compileall`), not executed yet.
3. **Additional Proposal Strategies & Modalities (from PDF Sections 2 & 7.1):**
   - Implemented: **Data Parallelism** with **2D U-Net (Brain MRI Segmentation)**.
   - Not implemented: **Patch Parallelism** (3D MRI / gigapixel biopsy tiling), **Hybrid Pipeline** (encoder-decoder layer splitting across VMs), **Histopathology Patches**, and **Chest X-Ray / CT Triage** classifiers.
4. **Live Benchmark Artifacts (Phase 04):**
   - `checkpoints/` and `results/` do not have real VM run outputs yet until training is executed on the VMs.

---

## 3. How to Run the App (Inside Ubuntu VirtualBox VMs)

### Step 1: Copy Project & Install Dependencies on Every VM
Copy `distributed-medical-ml/` (including `data/`) to the same local path on each Ubuntu VM (e.g., `~/distributed-medical-ml/`), normalize line endings on shell scripts, and install CPU PyTorch:

```bash
cd ~/distributed-medical-ml
sed -i 's/\r$//' scripts/*.sh
python3 -m venv ~/ml_env
source ~/ml_env/bin/activate
pip install -r requirements.txt
pytest -v tests/test_pipeline.py
```

### Step 2: Find Your Inter-VM Network Interface
Check the adapter connected to VirtualBox Host-Only (single laptop) or Bridged (multi-laptop):

```bash
ip -brief -4 address
# Example: enp0s8 -> 192.168.56.101 (VM 0), 192.168.56.102 (VM 1)
```

### Step 3: Verify Gloo Communication Across VMs (Phase 01)
Run on **VM 0 (Master)**:
```bash
GLOO_SOCKET_IFNAME=enp0s8 torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
  --master_addr=192.168.56.101 --master_port=29500 -m scripts.check_cluster
```
Run on **VM 1 (Worker)**:
```bash
GLOO_SOCKET_IFNAME=enp0s8 torchrun --nnodes=2 --nproc_per_node=1 --node_rank=1 \
  --master_addr=192.168.56.101 --master_port=29500 -m scripts.check_cluster
```

### Step 4: Run Single-Node CPU Baseline (Phase 02 / 04)
Quick smoke test (200 slices, 2 epochs) or full run:
```bash
bash scripts/run_single_node.sh --max-samples 200 --epochs 2
# Full run (uses configs/train_config.yaml):
bash scripts/run_single_node.sh
```
Outputs `results/metrics_single_node.csv` and `checkpoints/best_medical_unet.pt`.

### Step 5: Run Distributed Multi-VM Training (Phase 03 / 04)
On **VM 0 (Rank 0)**:
```bash
MASTER_ADDR=192.168.56.101 NNODES=2 OMP_NUM_THREADS=2 bash scripts/run_master.sh
```
On **VM 1 (Rank 1)**:
```bash
MASTER_ADDR=192.168.56.101 NNODES=2 NODE_RANK=1 OMP_NUM_THREADS=2 bash scripts/run_worker.sh
```
*(You can append CLI overrides such as `--max-samples 200 --epochs 2 --image-size 128` to both commands for fast tests.)*  
Outputs `results/metrics_ddp_w2.csv` on Rank 0.

### Step 6: Generate Benchmark Plots & Tumor Mask Overlays (Phase 04)
```bash
python3 -m scripts.plot_benchmarks --results-dir results
python3 -m scripts.predict_overlay --checkpoint checkpoints/best_medical_unet.pt
```
Outputs `results/benchmark_summary.csv`, `results/benchmark_convergence.png`, `results/benchmark_scaling.png`, and `results/overlays/*.png`.
