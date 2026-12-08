# Distributed Machine Learning in Medical Image Processing

A software-only distributed medical vision training cluster across laptops and **Oracle VirtualBox VMs** using **PyTorch DistributedDataParallel (DDP)** with the **Gloo** CPU backend over TCP/IP.

Based on the project specification in `../Distributed_ML_Medical_Image_Processing_Documentation.pdf`.

---

## 1. Dataset

- **Dataset:** LGG Brain MRI Segmentation (`mateuszbuda/lgg-mri-segmentation`)
- **Location:** `data/lgg-mri-segmentation/`
- **Contents:** 110 lower-grade glioma patients (3,929 2D `256×256` MRI `.tif` slices and paired binary tumor segmentation `*_mask.tif` files).
- **Splitting:** Patient-level deterministic split (`src/preprocessing.py::split_by_patient`) prevents slices from the same patient leaking across train and validation sets.

---

## 2. Project Directory Layout

```text
distributed-medical-ml/
├── configs/
│   └── train_config.yaml         # Cluster, preprocessing, model & training settings
├── data/
│   └── lgg-mri-segmentation/     # Downloaded MRI slices + tumor masks
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # Stage 01: MRI scan/mask discovery, Z-score norm, denoising, augmentation
│   ├── dataset.py                # PyTorch Dataset wrapper for DistributedSampler
│   ├── model.py                  # MedicalUNet (2D U-Net) + DiceCrossEntropyLoss
│   ├── distributed.py            # PyTorch DDP + Gloo initialization & thread pinning
│   └── metrics.py                # Dice, IoU, pixel accuracy & CSV benchmark logger
├── scripts/
│   ├── check_cluster.py          # Phase 01: Gloo TCP/IP Ring All-Reduce sanity test
│   ├── plot_benchmarks.py        # Phase 04: Convergence & multi-VM speedup plots
│   ├── predict_overlay.py        # Inference: Tumor mask overlays on validation slices
│   ├── run_single_node.sh        # Phase 04: Single-node CPU baseline
│   ├── run_master.sh             # Phase 03/04: Master VM (Rank 0) torchrun launcher
│   └── run_worker.sh             # Phase 03/04: Worker VM (Rank 1+) torchrun launcher
├── tests/
│   └── test_pipeline.py          # Dataset, preprocessing, and model/loss tests
├── checkpoints/                  # Rank-0 saved model weights
├── results/                      # Per-epoch CSV convergence & speedup logs
├── train_medical_ddp.py          # Main torchrun entrypoint
└── requirements.txt
```

---

## 3. Virtual Cluster Topology (Oracle VirtualBox)

Each VM uses **two virtual network adapters**:
1. **Adapter 1 (`NAT` — `enp0s3`):** Internet access for `apt`/`pip` package installation.
2. **Adapter 2 (`enp0s8`):** Inter-VM Gloo Ring All-Reduce data plane:
   - **Single-Laptop Dev/Test:** `Host-Only Adapter` (`192.168.56.101`, `192.168.56.102`, ...).
   - **Multi-Laptop Team Cluster:** `Bridged Adapter` on the shared LAN/router subnet (e.g., `192.168.1.101`, `192.168.1.102`).

Recommended per-VM resources:
- **OS:** Ubuntu Server 22.04 / 24.04 LTS (headless)
- **vCPU:** 2–4 cores (`OMP_NUM_THREADS` matched to vCPU count)
- **RAM:** 4–6 GB
- **Firewall:** Allow TCP port `29500` and ephemeral Gloo TCP traffic between VM IPs.

---

## 4. VM Setup & Rollout Plan

### Phase 01 — VM Provisioning & Network Verification
Inside each Ubuntu VM:
```bash
sudo apt update && sudo apt install -y python3-pip python3-venv
python3 -m venv ~/ml_env
source ~/ml_env/bin/activate
pip install -r requirements.txt
ip -brief -4 address   # Verify inter-VM adapter name (e.g., enp0s8)
```
Test Gloo Ring All-Reduce across VMs before training:
```bash
# On VM 0 (192.168.56.101):
GLOO_SOCKET_IFNAME=enp0s8 torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
  --master_addr=192.168.56.101 --master_port=29500 -m scripts.check_cluster

# On VM 1 (192.168.56.102):
GLOO_SOCKET_IFNAME=enp0s8 torchrun --nnodes=2 --nproc_per_node=1 --node_rank=1 \
  --master_addr=192.168.56.101 --master_port=29500 -m scripts.check_cluster
```

### Phase 02 — Single-Node CPU Baseline
Copy `distributed-medical-ml/` (including `data/lgg-mri-segmentation/`) onto each VM's local disk, then run the single-node baseline on VM 0:
```bash
bash scripts/run_single_node.sh
```

### Phase 03 — Multi-VM DDP + Gloo Training
On **VM 0 (Master, Rank 0)**:
```bash
MASTER_ADDR=192.168.56.101 NNODES=2 OMP_NUM_THREADS=1 bash scripts/run_master.sh
```
On **VM 1 (Worker, Rank 1)**:
```bash
MASTER_ADDR=192.168.56.101 NNODES=2 NODE_RANK=1 OMP_NUM_THREADS=1 bash scripts/run_worker.sh
```

### Partner Contributor Setup (Concurrent Node 1 on a Second Device)
Two top-level Windows launchers are provided:
- **`run_cluster_solo.bat`** (alias `run_cluster.bat`) — **Solo Mode:** boots both local VirtualBox VMs (`Ubuntu-DDP-Node0` and `Ubuntu-DDP-Node1`) with boot-reset retry and runs 2-node DDP.
- **`run_cluster_multi.bat`** — **Multi-Device Mode:** boots only local `Ubuntu-DDP-Node0`, detects Node 0's reachable LAN/VPN IP, opens TCP `29500`, and **waits up to 30 minutes for your partner's Node 1 to connect**.

To run **Node 0** on your laptop and **Node 1** concurrently on your partner's device:
1. **Network (without breaking Solo mode):** Keep Adapter 1 (`NAT`) and Adapter 2 (`Host-Only`, `192.168.56.101`) on `Ubuntu-DDP-Node0`, and attach **Adapter 3 (`Bridged Adapter`)** in VirtualBox on both devices' VMs (or install Tailscale inside Node 0 & Partner's Node 1). Ensure TCP port `29500` and ephemeral Gloo ports are allowed between both devices.
2. **Partner Setup:** Clone the repo on the partner's Ubuntu/WSL/VM machine and copy `data/lgg-mri-segmentation/` (the `3,929` `.tif` pairs, excluded from Git by `.gitignore`).
3. **Run Concurrently:**
   - **You (Master):** Double-click `run_cluster_multi.bat` (or run `MASTER_ADDR=<YOUR_NODE0_LAN_IP> NNODES=2 OMP_NUM_THREADS=1 bash scripts/run_master.sh` inside Node 0).
   - **Partner (Worker, Rank 1 — single command handles venv, dependencies, interface auto-detection, and training):**
     ```bash
     bash scripts/join_cluster.sh --master-addr <YOUR_NODE0_LAN_IP> --skip-check
     ```
   - In the Streamlit dashboard (`launch_dashboard.bat`), switch **Cluster Mode** in the sidebar to **Multi-Device (Partner Node 1)**, enter your partner's IP + SSH user, and click **Start Node 0 & Wait for Partner (Multi-Device)** to run dual-node inference concurrently across both devices.

### Phase 04 — Evaluation & Benchmarking
Compare `results/metrics_single_node.csv` against `results/metrics_ddp_w2.csv` (and `w3`/`w4`):
- **Epoch Speedup:** $S_N = T_1 / T_N$
- **Throughput:** `throughput_img_per_sec`
- **Model Accuracy:** `val_dice`, `val_iou`, `val_pixel_acc`

Generate summary CSVs, scaling plots, and tumor mask overlays:
```bash
python3 -m scripts.plot_benchmarks --results-dir results
python3 -m scripts.predict_overlay --checkpoint checkpoints/best_medical_unet.pt
```
