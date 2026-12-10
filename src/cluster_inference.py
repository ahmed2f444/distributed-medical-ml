"""Dual-node SSH/SCP inference orchestrator and systematic test-export manager."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tarfile
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing import preprocess_single_scan

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_TEST_IMAGES_DIR = PROJECT_ROOT / "system testing images"
TEST_EXPORTS_DIR = PROJECT_ROOT / "test exports"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
VBOXMANAGE = Path(r"C:\Program Files\Oracle\VirtualBox\VBoxManage.exe")

HISTORY_FIELDNAMES = [
    "run_id",
    "timestamp_utc",
    "image_name",
    "source_type",
    "ground_truth_label",
    "consensus_classification",
    "classification_agreement",
    "mask_dice_between_nodes",
    "pixel_match_pct",
    "node0_status",
    "node0_classification",
    "node0_confidence_pct",
    "node0_tumor_pixels",
    "node0_tumor_area_pct",
    "node0_inference_ms",
    "node1_status",
    "node1_classification",
    "node1_confidence_pct",
    "node1_tumor_pixels",
    "node1_tumor_area_pct",
    "node1_inference_ms",
    "export_dir",
]


@dataclass(frozen=True)
class NodeConfig:
    """Connection and runtime settings for a VirtualBox or remote partner cluster node."""

    node_id: str
    display_name: str
    vm_name: str
    host: str
    username: str = "ahmed"
    remote_repo: str = "~/distributed-medical-ml"
    remote_python: str = "~/ml_env/bin/python"
    is_local_vm: bool | None = None
    proxy_jump: str = ""


def _is_local_vm_node(node: NodeConfig) -> bool:
    """Determine whether a node is managed as a local VirtualBox Host-Only VM."""
    if node.is_local_vm is not None:
        return node.is_local_vm
    return node.host.startswith("192.168.56.") or node.host in {"127.0.0.1", "localhost"}


DEFAULT_NODES: tuple[NodeConfig, NodeConfig] = (
    NodeConfig(
        node_id="node0",
        display_name="Node 0 (Master)",
        vm_name="Ubuntu-DDP-Node0",
        host="192.168.56.101",
    ),
    NodeConfig(
        node_id="node1",
        display_name="Node 1 (Worker)",
        vm_name="Ubuntu-DDP-Node1",
        host="192.168.56.102",
    ),
)


@dataclass(frozen=True)
class NodeStatus:
    """Live readiness probe result for a single cluster VM."""

    node_id: str
    display_name: str
    vm_name: str
    host: str
    vm_running: bool | None
    ssh_reachable: bool
    python_ready: bool
    checkpoint_ready: bool
    classifier_ready: bool
    hostname: str
    error: str | None = None

    @property
    def ready_for_inference(self) -> bool:
        return (
            self.ssh_reachable
            and self.python_ready
            and self.checkpoint_ready
            and self.classifier_ready
        )


def _ssh_base_args(node: NodeConfig | None = None) -> list[str]:
    connect_timeout = "20" if (node is not None and node.proxy_jump) else "5"
    args = [
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if node is not None and node.proxy_jump:
        args.extend(["-J", node.proxy_jump])
    return args


def _run_ssh(
    node: NodeConfig, remote_cmd: str, timeout: int = 45
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh.exe", "-n", *_ssh_base_args(node), f"{node.username}@{node.host}", remote_cmd],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _run_ssh_stdin(
    node: NodeConfig, remote_cmd: str, stdin_bytes: bytes, timeout: int = 60
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["ssh.exe", *_ssh_base_args(node), f"{node.username}@{node.host}", remote_cmd],
        input=stdin_bytes,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _scp_to_node(
    node: NodeConfig, local_path: Path, remote_path: str, timeout: int = 60
) -> None:
    proc = subprocess.run(
        [
            "scp.exe",
            *_ssh_base_args(node),
            str(local_path),
            f"{node.username}@{node.host}:{remote_path}",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"SCP upload to {node.display_name} ({node.host}) failed: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )


def _scp_from_node(
    node: NodeConfig, remote_path: str, local_path: Path, timeout: int = 60
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "scp.exe",
            *_ssh_base_args(node),
            f"{node.username}@{node.host}:{remote_path}",
            str(local_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"SCP download from {node.display_name} ({node.host}) failed: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )


def list_running_virtualbox_vms() -> list[str] | None:
    """Return names of currently running VirtualBox VMs, or None if unavailable."""
    if not VBOXMANAGE.exists():
        return None
    try:
        out = subprocess.check_output(
            [str(VBOXMANAGE), "list", "runningvms"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        return [line.split('"')[1] for line in out.splitlines() if '"' in line]
    except Exception:
        return None


def probe_node(node: NodeConfig, running_vms: list[str] | None) -> NodeStatus:
    """Check VM state, SSH connectivity, Python env, checkpoint, and classify script."""
    is_local = _is_local_vm_node(node)
    vm_running = (
        (node.vm_name in running_vms)
        if (is_local and running_vms is not None)
        else None
    )
    if is_local and vm_running is False:
        return NodeStatus(
            node_id=node.node_id,
            display_name=node.display_name,
            vm_name=node.vm_name,
            host=node.host,
            vm_running=False,
            ssh_reachable=False,
            python_ready=False,
            checkpoint_ready=False,
            classifier_ready=False,
            hostname="",
            error="VM is stopped in VirtualBox.",
        )

    probe_script = (
        f"test -x {node.remote_python} && echo PY_OK; "
        f"test -f {node.remote_repo}/checkpoints/best_medical_unet.pt && echo CKPT_OK; "
        f"test -f {node.remote_repo}/scripts/classify_scan.py && echo SCRIPT_OK; "
        "hostname"
    )
    try:
        proc = _run_ssh(node, probe_script, timeout=25 if node.proxy_jump else 8)
    except Exception as exc:
        return NodeStatus(
            node_id=node.node_id,
            display_name=node.display_name,
            vm_name=node.vm_name,
            host=node.host,
            vm_running=vm_running,
            ssh_reachable=False,
            python_ready=False,
            checkpoint_ready=False,
            classifier_ready=False,
            hostname="",
            error=str(exc),
        )

    if proc.returncode != 0:
        return NodeStatus(
            node_id=node.node_id,
            display_name=node.display_name,
            vm_name=node.vm_name,
            host=node.host,
            vm_running=vm_running,
            ssh_reachable=False,
            python_ready=False,
            checkpoint_ready=False,
            classifier_ready=False,
            hostname="",
            error=proc.stderr.strip() or f"SSH exited with code {proc.returncode}",
        )

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    tokens = set(lines)
    hostname = lines[-1] if lines and lines[-1] not in {"PY_OK", "CKPT_OK", "SCRIPT_OK"} else node.vm_name
    return NodeStatus(
        node_id=node.node_id,
        display_name=node.display_name,
        vm_name=node.vm_name,
        host=node.host,
        vm_running=vm_running,
        ssh_reachable=True,
        python_ready="PY_OK" in tokens,
        checkpoint_ready="CKPT_OK" in tokens,
        classifier_ready="SCRIPT_OK" in tokens,
        hostname=hostname,
        error=None,
    )


def probe_cluster_nodes(
    nodes: tuple[NodeConfig, ...] = DEFAULT_NODES,
) -> list[NodeStatus]:
    """Probe all cluster nodes in parallel."""
    running_vms = list_running_virtualbox_vms()
    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        return list(pool.map(lambda n: probe_node(n, running_vms), nodes))


def wait_for_ssh_port(host: str, port: int = 22, timeout_sec: int = 90) -> bool:
    """Wait until TCP port 22 accepts connections on a VM."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1.5)
        try:
            if sock.connect_ex((host, port)) == 0:
                return True
        finally:
            sock.close()
        time.sleep(2.0)
    return False


def get_local_ssh_public_key() -> str | None:
    """Return the local Windows user's ED25519 public key if available."""
    pub_path = Path.home() / ".ssh" / "id_ed25519.pub"
    if pub_path.exists():
        text = pub_path.read_text(encoding="utf-8").strip()
        return text or None
    return None


def wait_for_partner_node(
    node: NodeConfig,
    timeout_sec: int = 120,
    poll_interval_sec: float = 3.0,
) -> NodeStatus:
    """Wait until a remote partner Node 1 becomes SSH-reachable and return its live probe."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if node.proxy_jump or wait_for_ssh_port(
            node.host, timeout_sec=min(5, max(1, int(deadline - time.monotonic())))
        ):
            status = probe_node(node, running_vms=None)
            if status.ssh_reachable:
                return status
        time.sleep(poll_interval_sec)
    return probe_node(node, running_vms=None)


def _wait_and_recover_local_vm(
    node: NodeConfig,
    headless: bool,
    ssh_timeout_sec: int,
    boot_retries: int,
) -> list[str]:
    """Wait for SSH on a single local VirtualBox VM with NEM reset / cold restart recovery."""
    node_logs: list[str] = []
    ready = False
    attempts = max(1, 1 + boot_retries)
    for attempt in range(1, attempts + 1):
        if wait_for_ssh_port(node.host, timeout_sec=ssh_timeout_sec):
            node_logs.append(f"{node.vm_name} ({node.host}): SSH ready (attempt {attempt}/{attempts})")
            ready = True
            break
        if attempt < attempts:
            if attempt == 1:
                node_logs.append(
                    f"{node.vm_name} ({node.host}): SSH timed out after {ssh_timeout_sec}s; resetting VM..."
                )
                reset_proc = subprocess.run(
                    [str(VBOXMANAGE), "controlvm", node.vm_name, "reset"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if reset_proc.returncode != 0:
                    raise RuntimeError(
                        f"Failed to reset {node.vm_name}: "
                        f"{reset_proc.stderr.strip() or reset_proc.stdout.strip()}"
                    )
                time.sleep(3.0)
            else:
                node_logs.append(
                    f"{node.vm_name} ({node.host}): soft reset did not boot; cold-restarting VM..."
                )
                subprocess.run(
                    [str(VBOXMANAGE), "controlvm", node.vm_name, "poweroff"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                time.sleep(3.0)
                start_cmd = [str(VBOXMANAGE), "startvm", node.vm_name]
                if headless:
                    start_cmd.extend(["--type", "headless"])
                start_proc = subprocess.run(start_cmd, capture_output=True, text=True, check=False)
                if start_proc.returncode != 0:
                    err_txt = start_proc.stderr.strip() or start_proc.stdout.strip()
                    if "already locked by a session" not in err_txt:
                        raise RuntimeError(f"Failed to restart {node.vm_name}: {err_txt}")
                time.sleep(3.0)
    if not ready:
        raise TimeoutError(
            f"Timed out waiting for SSH on {node.host}:22 after {attempts} attempt(s)"
        )
    return node_logs


def start_cluster_vms(
    nodes: tuple[NodeConfig, ...] = DEFAULT_NODES,
    headless: bool = True,
    ssh_timeout_sec: int = 65,
    boot_retries: int = 2,
) -> list[str]:
    """Start local VirtualBox VMs (staggered to avoid Hyper-V NEM stalls) and wait concurrently."""
    local_nodes = [n for n in nodes if _is_local_vm_node(n)]
    remote_nodes = [n for n in nodes if not _is_local_vm_node(n)]
    logs: list[str] = [
        f"{n.display_name} ({n.host}): remote partner host, skipping local VirtualBox start"
        for n in remote_nodes
    ]

    if not local_nodes:
        return logs

    if not VBOXMANAGE.exists():
        raise FileNotFoundError(f"VBoxManage.exe not found at {VBOXMANAGE}")

    running = list_running_virtualbox_vms() or []
    started_count = 0
    for node in local_nodes:
        if node.vm_name in running:
            logs.append(f"{node.vm_name}: already running")
        else:
            if started_count > 0:
                time.sleep(3.0)
            cmd = [str(VBOXMANAGE), "startvm", node.vm_name]
            if headless:
                cmd.extend(["--type", "headless"])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                err_txt = proc.stderr.strip() or proc.stdout.strip()
                if "already locked by a session" in err_txt or "VBOX_E_INVALID_OBJECT_STATE" in err_txt:
                    logs.append(f"{node.vm_name}: session already active, waiting for SSH")
                else:
                    raise RuntimeError(f"Failed to start {node.vm_name}: {err_txt}")
            else:
                logs.append(f"{node.vm_name}: started")
                started_count += 1

    if len(local_nodes) == 1:
        logs.extend(
            _wait_and_recover_local_vm(local_nodes[0], headless, ssh_timeout_sec, boot_retries)
        )
    else:
        with ThreadPoolExecutor(max_workers=len(local_nodes)) as pool:
            for node_logs in pool.map(
                lambda n: _wait_and_recover_local_vm(n, headless, ssh_timeout_sec, boot_retries),
                local_nodes,
            ):
                logs.extend(node_logs)

    return logs


def _sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file without loading the full binary at once."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_code_tar_gz(files_to_push: list[tuple[Path, str]]) -> bytes:
    """Bundle repository code/configs/scripts into an in-memory gzipped tarball."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for local_file, rel_remote in files_to_push:
            if not local_file.exists():
                continue
            raw = local_file.read_bytes()
            if rel_remote.endswith(".sh"):
                raw = raw.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name=rel_remote)
            info.size = len(raw)
            info.mode = 0o755 if rel_remote.endswith(".sh") else 0o644
            info.mtime = int(local_file.stat().st_mtime)
            tf.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def sync_cluster_inference_assets(
    nodes: tuple[NodeConfig, ...] = DEFAULT_NODES,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
) -> list[str]:
    """Ensure all nodes have up-to-date code and checkpoints (parallel tar + SHA256 skip)."""
    files_to_push = [
        (PROJECT_ROOT / "pytest.ini", "pytest.ini"),
        (PROJECT_ROOT / "train_medical_ddp.py", "train_medical_ddp.py"),
        (PROJECT_ROOT / "configs" / "train_config.yaml", "configs/train_config.yaml"),
        (PROJECT_ROOT / "src" / "__init__.py", "src/__init__.py"),
        (PROJECT_ROOT / "src" / "preprocessing.py", "src/preprocessing.py"),
        (PROJECT_ROOT / "src" / "dataset.py", "src/dataset.py"),
        (PROJECT_ROOT / "src" / "model.py", "src/model.py"),
        (PROJECT_ROOT / "src" / "distributed.py", "src/distributed.py"),
        (PROJECT_ROOT / "src" / "metrics.py", "src/metrics.py"),
        (PROJECT_ROOT / "src" / "cluster_inference.py", "src/cluster_inference.py"),
        (PROJECT_ROOT / "scripts" / "check_cluster.py", "scripts/check_cluster.py"),
        (PROJECT_ROOT / "scripts" / "classify_scan.py", "scripts/classify_scan.py"),
        (PROJECT_ROOT / "scripts" / "boot_local_cluster.py", "scripts/boot_local_cluster.py"),
        (PROJECT_ROOT / "scripts" / "plot_benchmarks.py", "scripts/plot_benchmarks.py"),
        (PROJECT_ROOT / "scripts" / "predict_overlay.py", "scripts/predict_overlay.py"),
        (PROJECT_ROOT / "scripts" / "run_single_node.sh", "scripts/run_single_node.sh"),
        (PROJECT_ROOT / "scripts" / "run_master.sh", "scripts/run_master.sh"),
        (PROJECT_ROOT / "scripts" / "run_worker.sh", "scripts/run_worker.sh"),
        (PROJECT_ROOT / "scripts" / "join_cluster.sh", "scripts/join_cluster.sh"),
        (PROJECT_ROOT / "scripts" / "setup_tailscale.sh", "scripts/setup_tailscale.sh"),
        (PROJECT_ROOT / "tests" / "test_pipeline.py", "tests/test_pipeline.py"),
    ]
    tar_bytes = _build_code_tar_gz(files_to_push)
    ckpt_names = ["best_medical_unet.pt"]
    if (checkpoints_dir / "best_medical_unet_128.pt").exists():
        ckpt_names.append("best_medical_unet_128.pt")
    local_shas = {
        name: _sha256_file(checkpoints_dir / name)
        for name in ckpt_names
        if (checkpoints_dir / name).exists()
    }
    logs: list[str] = []

    def _sync_code_and_check_ckpts(node: NodeConfig) -> tuple[str, dict[str, bool]]:
        ssh_timeout = 45 if node.proxy_jump else 25
        sha_checks = " && ".join(
            f"(sha256sum {node.remote_repo}/checkpoints/{name} 2>/dev/null | awk '{{print \"{name}:\"$1}}' || echo {name}:NO_CKPT)"
            for name in ckpt_names
        )
        remote_cmd = (
            f"mkdir -p {node.remote_repo}/configs {node.remote_repo}/src "
            f"{node.remote_repo}/scripts {node.remote_repo}/tests {node.remote_repo}/checkpoints && "
            f"tar -xzf - -C {node.remote_repo} && "
            f"chmod +x {node.remote_repo}/scripts/*.sh && "
            f"{sha_checks}"
        )
        proc = _run_ssh_stdin(node, remote_cmd, tar_bytes, timeout=ssh_timeout)
        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Cannot reach {node.display_name} ({node.host}): {err_msg}")
        remote_shas: dict[str, str] = {}
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
            if ":" in line:
                k, v = line.strip().split(":", 1)
                remote_shas[k.strip()] = v.strip()
        matches = {
            name: bool(local_shas.get(name) and remote_shas.get(name) == local_shas[name])
            for name in ckpt_names
        }
        return f"{node.display_name}: synced code, configs, tests, and scripts", matches

    if len(nodes) == 1:
        sync_results = [_sync_code_and_check_ckpts(nodes[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
            sync_results = list(pool.map(_sync_code_and_check_ckpts, nodes))

    ckpt_matches_by_node: dict[str, dict[str, bool]] = {}
    for node, (msg, matches) in zip(nodes, sync_results):
        logs.append(msg)
        ckpt_matches_by_node[node.node_id] = matches

    local_ckpt = checkpoints_dir / "best_medical_unet.pt"
    if not local_ckpt.exists():
        statuses = probe_cluster_nodes(nodes)
        donor = next((s for s, n in zip(statuses, nodes) if s.checkpoint_ready), None)
        if donor is not None:
            donor_node = next(n for n in nodes if n.node_id == donor.node_id)
            _scp_from_node(
                donor_node,
                f"{donor_node.remote_repo}/checkpoints/best_medical_unet.pt",
                local_ckpt,
            )
            local_shas["best_medical_unet.pt"] = _sha256_file(local_ckpt)
            ckpt_matches_by_node[donor_node.node_id]["best_medical_unet.pt"] = True
            logs.append(
                f"Pulled trained checkpoint from {donor_node.display_name} to {local_ckpt.name}"
            )
        else:
            logs.append(
                "WARNING: No trained checkpoint `checkpoints/best_medical_unet.pt` found on Windows or VMs. "
                "Run `train_medical_ddp.py` first to train the model."
            )
            return logs

    upload_jobs: list[tuple[NodeConfig, str]] = []
    for node in nodes:
        for name in ckpt_names:
            if not (checkpoints_dir / name).exists():
                continue
            if ckpt_matches_by_node.get(node.node_id, {}).get(name, False):
                logs.append(f"{node.display_name}: checkpoint {name} already up to date (SHA256 match)")
            else:
                upload_jobs.append((node, name))

    if upload_jobs:
        def _push_one(job: tuple[NodeConfig, str]) -> str:
            node, name = job
            _scp_to_node(
                node,
                checkpoints_dir / name,
                f"{node.remote_repo}/checkpoints/{name}",
                timeout=180 if node.proxy_jump else 120,
            )
            return f"{node.display_name}: synced checkpoint {name}"

        if len(upload_jobs) == 1:
            logs.append(_push_one(upload_jobs[0]))
        else:
            with ThreadPoolExecutor(max_workers=len(upload_jobs)) as pool:
                logs.extend(pool.map(_push_one, upload_jobs))

    return logs


def _sanitize_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned[:48] or "mri_scan"


def compute_mask_agreement(mask_a_path: Path, mask_b_path: Path) -> tuple[float | None, float | None]:
    """Compute Dice similarity and exact pixel match % between two binary mask PNGs."""
    if not mask_a_path.exists() or not mask_b_path.exists():
        return None, None
    mask_a = cv2.imread(str(mask_a_path), cv2.IMREAD_GRAYSCALE)
    mask_b = cv2.imread(str(mask_b_path), cv2.IMREAD_GRAYSCALE)
    if mask_a is None or mask_b is None or mask_a.shape != mask_b.shape:
        return None, None

    bin_a = mask_a > 0
    bin_b = mask_b > 0
    intersection = float(np.logical_and(bin_a, bin_b).sum())
    denom = float(bin_a.sum() + bin_b.sum())
    dice = 1.0 if denom == 0 else (2.0 * intersection) / denom
    pixel_match_pct = float((bin_a == bin_b).mean() * 100.0)
    return round(dice, 4), round(pixel_match_pct, 2)


def build_consensus_summary(
    run_id: str,
    image_name: str,
    source_type: str,
    ground_truth_label: str,
    node0_result: dict,
    node1_result: dict,
    mask_dice: float | None,
    pixel_match_pct: float | None,
    export_dir: Path,
) -> dict:
    """Aggregate Node 0 and Node 1 classification outputs into a consensus summary."""
    n0_ok = node0_result.get("status") == "ok"
    n1_ok = node1_result.get("status") == "ok"

    if n0_ok and n1_ok:
        agree = node0_result["classification"] == node1_result["classification"]
        consensus_label = (
            node0_result["classification"]
            if agree
            else f"Disagreement ({node0_result['classification']} vs {node1_result['classification']})"
        )
    elif n0_ok or n1_ok:
        agree = None
        ok_res = node0_result if n0_ok else node1_result
        consensus_label = f"Single-Node Only ({ok_res['classification']})"
    else:
        agree = None
        consensus_label = "Failed (Both Nodes Unavailable)"

    return {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "image_name": image_name,
        "source_type": source_type,
        "ground_truth_label": ground_truth_label,
        "consensus_classification": consensus_label,
        "classification_agreement": agree,
        "mask_dice_between_nodes": mask_dice,
        "pixel_match_pct": pixel_match_pct,
        "export_dir": str(export_dir),
        "nodes": {
            "node0": node0_result,
            "node1": node1_result,
        },
    }


def render_dual_node_report(
    input_preview_path: Path,
    node0_overlay_path: Path,
    node1_overlay_path: Path,
    consensus: dict,
    out_path: Path,
) -> None:
    """Create a 3-panel comparison PNG: Input MRI | Node 0 Prediction | Node 1 Prediction."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))

    input_img = cv2.imread(str(input_preview_path), cv2.IMREAD_GRAYSCALE)
    if input_img is not None:
        axes[0].imshow(input_img, cmap="gray")
    axes[0].set_title(f"Input MRI\n{consensus['image_name']}", fontsize=10)

    for ax, node_key, overlay_path, label in [
        (axes[1], "node0", node0_overlay_path, "Node 0 (Master)"),
        (axes[2], "node1", node1_overlay_path, "Node 1 (Worker)"),
    ]:
        res = consensus["nodes"][node_key]
        if res.get("status") == "ok" and overlay_path.exists():
            bgr = cv2.imread(str(overlay_path), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ax.set_title(
                f"{label}\n{res['classification']} | Conf: {res['confidence_pct']}% | "
                f"Px: {res['tumor_pixels']} ({res['inference_time_ms']} ms)",
                fontsize=9.5,
            )
        else:
            ax.text(
                0.5,
                0.5,
                f"{label}\nUnavailable / Error\n{res.get('error', '')[:80]}",
                ha="center",
                va="center",
                fontsize=9,
                wrap=True,
            )
            ax.set_title(f"{label}\nError", fontsize=10)

    for ax in axes:
        ax.axis("off")

    dice_str = (
        f" | Mask Dice={consensus['mask_dice_between_nodes']:.4f}"
        if consensus.get("mask_dice_between_nodes") is not None
        else ""
    )
    gt_str = (
        f" | Ground Truth: {consensus['ground_truth_label']}"
        if consensus.get("ground_truth_label")
        else ""
    )
    fig.suptitle(
        f"Consensus: {consensus['consensus_classification']}{dice_str}{gt_str}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def append_export_history(consensus: dict, history_csv: Path) -> None:
    """Append a structured run record to `test exports/classification_history.csv`."""
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not history_csv.exists() or history_csv.stat().st_size == 0

    n0 = consensus["nodes"]["node0"]
    n1 = consensus["nodes"]["node1"]
    row = {
        "run_id": consensus["run_id"],
        "timestamp_utc": consensus["timestamp_utc"],
        "image_name": consensus["image_name"],
        "source_type": consensus["source_type"],
        "ground_truth_label": consensus["ground_truth_label"],
        "consensus_classification": consensus["consensus_classification"],
        "classification_agreement": (
            ""
            if consensus["classification_agreement"] is None
            else str(consensus["classification_agreement"])
        ),
        "mask_dice_between_nodes": (
            ""
            if consensus["mask_dice_between_nodes"] is None
            else consensus["mask_dice_between_nodes"]
        ),
        "pixel_match_pct": (
            "" if consensus["pixel_match_pct"] is None else consensus["pixel_match_pct"]
        ),
        "node0_status": n0.get("status", "error"),
        "node0_classification": n0.get("classification", ""),
        "node0_confidence_pct": n0.get("confidence_pct", ""),
        "node0_tumor_pixels": n0.get("tumor_pixels", ""),
        "node0_tumor_area_pct": n0.get("tumor_area_pct", ""),
        "node0_inference_ms": n0.get("inference_time_ms", ""),
        "node1_status": n1.get("status", "error"),
        "node1_classification": n1.get("classification", ""),
        "node1_confidence_pct": n1.get("confidence_pct", ""),
        "node1_tumor_pixels": n1.get("tumor_pixels", ""),
        "node1_tumor_area_pct": n1.get("tumor_area_pct", ""),
        "node1_inference_ms": n1.get("inference_time_ms", ""),
        "export_dir": consensus["export_dir"],
    }

    with history_csv.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _run_remote_classification(
    node: NodeConfig,
    local_scan_path: Path,
    run_id: str,
    export_dir: Path,
    prob_threshold: float,
    min_tumor_pixels: int,
    inference_mode: str = "hybrid",
) -> dict:
    """Upload scan to a single VM node, classify via SSH, and retrieve outputs."""
    rel_tmp = f"tmp_inference/{run_id}"
    rel_scan = f"{rel_tmp}/{local_scan_path.name}"
    rel_json = f"{rel_tmp}/{node.node_id}_result.json"
    rel_overlay = f"{rel_tmp}/{node.node_id}_overlay.png"
    rel_mask = f"{rel_tmp}/{node.node_id}_mask.png"

    remote_tmp = f"{node.remote_repo}/{rel_tmp}"
    remote_scan = f"{node.remote_repo}/{rel_scan}"
    remote_json = f"{node.remote_repo}/{rel_json}"
    remote_overlay = f"{node.remote_repo}/{rel_overlay}"
    remote_mask = f"{node.remote_repo}/{rel_mask}"

    local_json = export_dir / f"{node.node_id}_result.json"
    local_overlay = export_dir / f"{node.node_id}_overlay.png"
    local_mask = export_dir / f"{node.node_id}_mask.png"

    try:
        mkdir_proc = _run_ssh(node, f"mkdir -p {remote_tmp}", timeout=15)
        if mkdir_proc.returncode != 0:
            raise RuntimeError(
                mkdir_proc.stderr.strip() or f"SSH mkdir failed (exit {mkdir_proc.returncode})"
            )

        _scp_to_node(node, local_scan_path, remote_scan)

        infer_cmd = (
            f"cd {node.remote_repo} && "
            f"OMP_NUM_THREADS=1 {node.remote_python} -m scripts.classify_scan "
            f"--image '{rel_scan}' "
            f"--checkpoint checkpoints/best_medical_unet.pt "
            f"--fast-checkpoint checkpoints/best_medical_unet_128.pt "
            f"--mode '{inference_mode}' "
            f"--node-name '{node.vm_name}' "
            f"--node-role '{node.display_name}' "
            f"--prob-threshold {prob_threshold} "
            f"--min-tumor-pixels {min_tumor_pixels} "
            f"--output-json '{rel_json}' "
            f"--output-overlay '{rel_overlay}' "
            f"--output-mask '{rel_mask}'"
        )
        infer_proc = _run_ssh(node, infer_cmd, timeout=90)
        if infer_proc.returncode != 0:
            raise RuntimeError(
                infer_proc.stderr.strip()
                or infer_proc.stdout.strip()
                or f"Remote inference failed (exit {infer_proc.returncode})"
            )

        _scp_from_node(node, remote_json, local_json)
        _scp_from_node(node, remote_overlay, local_overlay)
        _scp_from_node(node, remote_mask, local_mask)

        result = json.loads(local_json.read_text(encoding="utf-8"))
        result["host"] = node.host
        result["vm_name"] = node.vm_name
        local_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    except Exception as exc:
        err_result = {
            "status": "error",
            "node_name": node.vm_name,
            "node_role": node.display_name,
            "host": node.host,
            "vm_name": node.vm_name,
            "image_name": local_scan_path.name,
            "error": str(exc),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        local_json.write_text(json.dumps(err_result, indent=2), encoding="utf-8")
        return err_result
    finally:
        try:
            _run_ssh(node, f"rm -rf {remote_tmp}", timeout=10)
        except Exception:
            pass


def classify_scan_on_both_nodes(
    scan_bytes: bytes,
    original_filename: str,
    source_type: str = "uploaded",
    ground_truth_label: str = "",
    nodes: tuple[NodeConfig, NodeConfig] = DEFAULT_NODES,
    test_exports_dir: Path = TEST_EXPORTS_DIR,
    prob_threshold: float = 0.5,
    min_tumor_pixels: int = 15,
    inference_mode: str = "hybrid",
) -> dict:
    """Save scan, execute classification on Node 0 & Node 1 in parallel, and export all artifacts."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    src_path = Path(original_filename)
    stem = _sanitize_stem(src_path.stem)
    suffix = src_path.suffix.lower() or ".png"
    run_id = f"{ts}_{stem}"

    export_dir = test_exports_dir / run_id
    export_dir.mkdir(parents=True, exist_ok=True)

    staged_scan = export_dir / f"input_scan{suffix}"
    staged_scan.write_bytes(scan_bytes)

    _, preview_u8 = preprocess_single_scan(staged_scan, image_size=256, in_channels=1, apply_denoise=False)
    preview_path = export_dir / "input_preview.png"
    cv2.imwrite(str(preview_path), preview_u8)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut0 = pool.submit(
            _run_remote_classification,
            nodes[0],
            staged_scan,
            run_id,
            export_dir,
            prob_threshold,
            min_tumor_pixels,
            inference_mode,
        )
        fut1 = pool.submit(
            _run_remote_classification,
            nodes[1],
            staged_scan,
            run_id,
            export_dir,
            prob_threshold,
            min_tumor_pixels,
            inference_mode,
        )
        node0_result = fut0.result()
        node1_result = fut1.result()

    mask_dice, pixel_match_pct = compute_mask_agreement(
        export_dir / "node0_mask.png",
        export_dir / "node1_mask.png",
    )

    consensus = build_consensus_summary(
        run_id=run_id,
        image_name=original_filename,
        source_type=source_type,
        ground_truth_label=ground_truth_label,
        node0_result=node0_result,
        node1_result=node1_result,
        mask_dice=mask_dice,
        pixel_match_pct=pixel_match_pct,
        export_dir=export_dir,
    )

    (export_dir / "consensus_summary.json").write_text(
        json.dumps(consensus, indent=2), encoding="utf-8"
    )

    render_dual_node_report(
        input_preview_path=preview_path,
        node0_overlay_path=export_dir / "node0_overlay.png",
        node1_overlay_path=export_dir / "node1_overlay.png",
        consensus=consensus,
        out_path=export_dir / "report.png",
    )

    append_export_history(consensus, test_exports_dir / "classification_history.csv")
    return consensus


def load_system_testing_manifest(images_dir: Path = SYSTEM_TEST_IMAGES_DIR) -> pd.DataFrame:
    """Load curated test images manifest and discover scans in root and subfolders."""
    if not images_dir.exists():
        return pd.DataFrame()

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    frames: list[pd.DataFrame] = []
    seen_rel: set[str] = set()

    def _consume_manifest(manifest_path: Path, folder_label: str, rel_prefix: str) -> None:
        if not manifest_path.exists():
            return
        try:
            df = pd.read_csv(manifest_path)
        except Exception:
            return
        if df.empty or "filename" not in df.columns:
            return
        rows = []
        for _, row in df.iterrows():
            raw_name = str(row["filename"]).replace("\\", "/").lstrip("/")
            rel_name = f"{rel_prefix}/{raw_name}" if rel_prefix and "/" not in raw_name else raw_name
            if (images_dir / rel_name).is_file() and rel_name not in seen_rel:
                seen_rel.add(rel_name)
                rec = dict(row)
                rec["filename"] = rel_name
                rec["folder"] = folder_label
                rows.append(rec)
        if rows:
            frames.append(pd.DataFrame(rows))

    _consume_manifest(images_dir / "manifest.csv", "root", "")
    for sub in sorted(images_dir.iterdir()):
        if sub.is_dir():
            _consume_manifest(sub / "manifest.csv", sub.name, sub.name)

    extra_rows = []
    for p in sorted(images_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        rel = p.relative_to(images_dir).as_posix()
        if rel in seen_rel:
            continue
        seen_rel.add(rel)
        folder = p.parent.relative_to(images_dir).as_posix() if p.parent != images_dir else "root"
        extra_rows.append(
            {
                "filename": rel,
                "folder": folder,
                "patient_id": "unknown",
                "source_tif": p.name,
                "ground_truth_label": "",
                "gt_tumor_pixels": "",
                "tumor_size_bucket": "",
                "file_format": p.suffix.lstrip("."),
            }
        )
    if extra_rows:
        frames.append(pd.DataFrame(extra_rows))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_test_exports_history(test_exports_dir: Path = TEST_EXPORTS_DIR) -> pd.DataFrame:
    """Load historical dual-node classification export log, newest runs first."""
    history_csv = test_exports_dir / "classification_history.csv"
    if not history_csv.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(history_csv)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    return df.iloc[::-1].reset_index(drop=True)
