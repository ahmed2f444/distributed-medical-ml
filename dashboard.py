"""Streamlit GUI for Distributed Medical Image Processing (PyTorch DDP + Gloo)."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.cluster_inference import (
    DEFAULT_NODES,
    NodeConfig,
    NodeStatus,
    SYSTEM_TEST_IMAGES_DIR,
    TEST_EXPORTS_DIR,
    classify_scan_on_both_nodes,
    get_local_ssh_public_key,
    list_running_virtualbox_vms,
    load_system_testing_manifest,
    load_test_exports_history,
    probe_cluster_nodes,
    start_cluster_vms,
    sync_cluster_inference_assets,
    wait_for_partner_node,
)
from src.preprocessing import (
    discover_mri_pairs,
    preprocess_scan_and_mask,
    preprocess_single_scan,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
OVERLAYS_DIR = RESULTS_DIR / "overlays"
DATA_DIR = PROJECT_ROOT / "data" / "lgg-mri-segmentation"
TEST_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


st.set_page_config(
    page_title="Distributed Medical ML Cluster",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(31, 111, 235, 0.08);
        border: 1px solid rgba(31, 111, 235, 0.25);
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=10)
def get_running_vms() -> list[str] | None:
    return list_running_virtualbox_vms()


@st.cache_data(ttl=10)
def get_cached_node_statuses(
    node0_host: str,
    node1_host: str,
    node0_user: str,
    node1_user: str,
    node1_local_vm: bool = True,
    node1_proxy_jump: str = "",
) -> list[NodeStatus]:
    nodes = _build_node_configs(
        node0_host,
        node1_host,
        node0_user,
        node1_user,
        node1_local_vm=node1_local_vm,
        node1_proxy_jump=node1_proxy_jump,
    )
    return probe_cluster_nodes(nodes)


def _build_node_configs(
    node0_host: str,
    node1_host: str,
    node0_user: str,
    node1_user: str | None = None,
    node1_local_vm: bool = True,
    node1_proxy_jump: str = "",
) -> tuple[NodeConfig, NodeConfig]:
    u0 = node0_user.strip() or DEFAULT_NODES[0].username
    u1 = (node1_user or "").strip() or u0
    h0 = node0_host.strip() or DEFAULT_NODES[0].host
    h1 = node1_host.strip() or DEFAULT_NODES[1].host
    return (
        NodeConfig(
            node_id=DEFAULT_NODES[0].node_id,
            display_name=DEFAULT_NODES[0].display_name,
            vm_name=DEFAULT_NODES[0].vm_name,
            host=h0,
            username=u0,
            is_local_vm=True,
        ),
        NodeConfig(
            node_id=DEFAULT_NODES[1].node_id,
            display_name=(
                DEFAULT_NODES[1].display_name if node1_local_vm else "Node 1 (Partner Device)"
            ),
            vm_name=DEFAULT_NODES[1].vm_name,
            host=h1,
            username=u1,
            is_local_vm=node1_local_vm,
            proxy_jump=node1_proxy_jump.strip(),
        ),
    )


@st.cache_data
def get_dataset_index() -> list[dict[str, str]]:
    if not DATA_DIR.exists():
        return []
    pairs = discover_mri_pairs(DATA_DIR)
    return [
        {
            "patient_id": p.patient_id,
            "scan_name": p.scan_path.name,
            "scan_path": str(p.scan_path),
            "mask_path": str(p.mask_path),
        }
        for p in pairs
    ]


def load_run_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load per-epoch run CSVs and summary CSV from results/."""
    run_frames: list[pd.DataFrame] = []
    for csv_path in sorted(RESULTS_DIR.glob("metrics_*.csv")):
        try:
            df = pd.read_csv(csv_path)
            if not df.empty:
                df["run_label"] = csv_path.stem.replace("metrics_", "")
                run_frames.append(df)
        except Exception:
            continue

    combined_runs = pd.concat(run_frames, ignore_index=True) if run_frames else pd.DataFrame()

    summary_path = RESULTS_DIR / "benchmark_summary.csv"
    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
    elif not combined_runs.empty:
        grouped = (
            combined_runs.groupby(["run_label", "world_size"], as_index=False)
            .agg(
                epochs=("epoch", "count"),
                mean_epoch_time_sec=("epoch_time_sec", "mean"),
                mean_throughput_img_per_sec=("throughput_img_per_sec", "mean"),
                best_val_dice=("val_dice", "max"),
                final_val_loss=("val_loss", "last"),
            )
            .rename(columns={"run_label": "label"})
        )
        t1_rows = grouped.loc[grouped["world_size"] == 1, "mean_epoch_time_sec"]
        if not t1_rows.empty:
            t1 = float(t1_rows.iloc[0])
            grouped["speedup_vs_single"] = t1 / grouped["mean_epoch_time_sec"]
        else:
            grouped["speedup_vs_single"] = np.nan
        summary_df = grouped.sort_values(["world_size", "label"])
    else:
        summary_df = pd.DataFrame()

    return combined_runs, summary_df


def _render_preview_from_bytes(image_bytes: bytes, suffix: str) -> np.ndarray | None:
    tmp_path = TEST_EXPORTS_DIR / f".ui_preview_tmp{suffix or '.png'}"
    try:
        tmp_path.write_bytes(image_bytes)
        _, preview_u8 = preprocess_single_scan(
            tmp_path, image_size=256, in_channels=1, apply_denoise=False
        )
        return preview_u8
    except Exception:
        return None
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _render_node_status_card(col, status: NodeStatus) -> None:
    with col:
        if status.ready_for_inference:
            st.success(f"**{status.display_name}** (`{status.vm_name}` · `{status.host}`) — Ready")
        elif status.ssh_reachable:
            st.warning(
                f"**{status.display_name}** (`{status.vm_name}` · `{status.host}`) — Needs Sync / Checkpoint"
            )
        else:
            st.error(
                f"**{status.display_name}** (`{status.vm_name}` · `{status.host}`) — Offline"
            )
        st.caption(
            f"Host: {'Running (Local VM)' if status.vm_running else ('Stopped (Local VM)' if status.vm_running is False else 'Remote / Partner Device')} · "
            f"SSH: {'OK' if status.ssh_reachable else 'No'} · "
            f"Env: {'OK' if status.python_ready else 'Missing'} · "
            f"Model: {'OK' if status.checkpoint_ready else 'Missing'} · "
            f"Script: {'OK' if status.classifier_ready else 'Missing'}"
        )
        if status.error:
            st.caption(f"Detail: {status.error}")


def _render_consensus_result(consensus: dict) -> None:
    export_dir = Path(consensus["export_dir"])
    n0 = consensus["nodes"]["node0"]
    n1 = consensus["nodes"]["node1"]

    agree = consensus.get("classification_agreement")
    label = consensus["consensus_classification"]
    if agree is True:
        if label == "Tumor Detected":
            st.error(f"**Consensus Classification: {label}** (Both nodes agree)")
        else:
            st.success(f"**Consensus Classification: {label}** (Both nodes agree)")
    elif agree is False:
        st.warning(f"**Cross-Node Disagreement:** {label}")
    else:
        st.warning(f"**Partial / Incomplete Run:** {label}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Cross-Node Agreement",
        "100% Agree" if agree is True else ("Disagree" if agree is False else "Incomplete"),
    )
    k2.metric(
        "Mask Dice (Node0 vs Node1)",
        f"{consensus['mask_dice_between_nodes']:.4f}"
        if consensus.get("mask_dice_between_nodes") is not None
        else "n/a",
    )
    k3.metric(
        "Pixel Agreement",
        f"{consensus['pixel_match_pct']:.2f}%"
        if consensus.get("pixel_match_pct") is not None
        else "n/a",
    )
    gt = consensus.get("ground_truth_label") or "Unlabeled Upload"
    k4.metric("Ground Truth", gt)

    c_in, c_n0, c_n1 = st.columns(3)
    with c_in:
        st.markdown("**Input MRI Scan**")
        preview_path = export_dir / "input_preview.png"
        if preview_path.exists():
            st.image(str(preview_path), caption=consensus["image_name"], use_container_width=True)

    for col, title, res, overlay_name in [
        (c_n0, "Node 0 (Master) Prediction", n0, "node0_overlay.png"),
        (c_n1, "Node 1 (Worker) Prediction", n1, "node1_overlay.png"),
    ]:
        with col:
            st.markdown(f"**{title}**")
            if res.get("status") == "ok":
                overlay_path = export_dir / overlay_name
                if overlay_path.exists():
                    st.image(
                        str(overlay_path),
                        caption=f"{res['classification']} ({res['confidence_pct']}% conf)",
                        use_container_width=True,
                    )
                st.write(
                    {
                        "classification": res["classification"],
                        "confidence_pct": res["confidence_pct"],
                        "max_tumor_prob": res["max_tumor_prob"],
                        "tumor_pixels": res["tumor_pixels"],
                        "tumor_area_pct": res["tumor_area_pct"],
                        "inference_time_ms": res["inference_time_ms"],
                        "checkpoint_epoch": res["checkpoint_epoch"],
                        "checkpoint_val_dice": res["checkpoint_val_dice"],
                    }
                )
            else:
                st.error(f"Node failed: {res.get('error', 'Unknown error')}")

    st.info(f"Exported artifacts saved to: `{export_dir}` and logged to `test exports/classification_history.csv`.")

    dl1, dl2 = st.columns(2)
    report_path = export_dir / "report.png"
    summary_path = export_dir / "consensus_summary.json"
    if report_path.exists():
        dl1.download_button(
            "Download Side-by-Side Report (PNG)",
            data=report_path.read_bytes(),
            file_name=f"{consensus['run_id']}_report.png",
            mime="image/png",
            use_container_width=True,
        )
    if summary_path.exists():
        dl2.download_button(
            "Download Consensus Telemetry (JSON)",
            data=summary_path.read_bytes(),
            file_name=f"{consensus['run_id']}_consensus.json",
            mime="application/json",
            use_container_width=True,
        )


def render_classifier_page(
    nodes: tuple[NodeConfig, NodeConfig], cluster_mode: str = "Solo (Local 2-VM)"
) -> None:
    is_multi = cluster_mode.startswith("Multi-Device")
    st.subheader("Dual-Node MRI Scan Classification & Systematic Export")
    st.caption(
        "Upload an MRI scan photo (or choose one from `system testing images/`) to run MedicalUNet "
        "inference on both nodes (`Node 0` & `Node 1`), verify cross-node agreement, and export results to `test exports/`."
    )

    statuses = get_cached_node_statuses(
        nodes[0].host,
        nodes[1].host,
        nodes[0].username,
        nodes[1].username,
        node1_local_vm=not is_multi,
        node1_proxy_jump=nodes[1].proxy_jump,
    )
    sc1, sc2 = st.columns(2)
    _render_node_status_card(sc1, statuses[0])
    _render_node_status_card(sc2, statuses[1])

    btn1, btn2, btn3 = st.columns(3)
    if btn1.button("Refresh Node Probes", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    start_label = (
        "Start Node 0 & Wait for Partner (Multi-Device)"
        if is_multi
        else "Start Cluster (Solo)"
    )
    if btn2.button(start_label, use_container_width=True):
        spinner_msg = (
            f"Starting Node 0 and waiting up to 120s for Partner Node 1 ({nodes[1].host})..."
            if is_multi
            else "Starting stopped VirtualBox VMs (with boot-reset retry) and syncing assets..."
        )
        with st.spinner(spinner_msg):
            try:
                boot_logs = start_cluster_vms(nodes, headless=True)
                if is_multi:
                    partner_status = wait_for_partner_node(nodes[1], timeout_sec=120)
                    if not partner_status.ssh_reachable:
                        raise TimeoutError(
                            f"Partner Node 1 ({nodes[1].username}@{nodes[1].host}) did not connect within 120s."
                        )
                    boot_logs.append(
                        f"Partner Node 1 ({nodes[1].host}): connected ({partner_status.hostname})"
                    )
                sync_logs = sync_cluster_inference_assets(nodes)
                st.cache_data.clear()
                for line in [*boot_logs, *sync_logs]:
                    st.write(f"- {line}")
                st.success("Cluster ready and synced.")
            except Exception as exc:
                st.error(f"Cluster startup/sync failed: {exc}")

    if btn3.button("Sync Model & Scripts to Both Nodes", use_container_width=True):
        with st.spinner("Syncing checkpoint and inference scripts across Node 0 and Node 1..."):
            try:
                sync_logs = sync_cluster_inference_assets(nodes)
                st.cache_data.clear()
                for line in sync_logs:
                    st.write(f"- {line}")
                st.success("Sync complete.")
            except Exception as exc:
                st.error(f"Sync failed: {exc}")

    if is_multi:
        with st.expander("Multi-Device Partner Connection Instructions", expanded=not statuses[1].ready_for_inference):
            st.markdown(
                f"1. Set **Node 1 IP (or Partner IP)** in the sidebar to your partner's reachable LAN/Tailscale IP (currently `{nodes[1].host}`) and **Node 1 SSH User** (`{nodes[1].username}`)."
            )
            pub_key = get_local_ssh_public_key()
            if pub_key:
                st.markdown("2. For Dashboard dual-node inference, partner enables SSH and authorizes your key:")
                st.code(
                    f"sudo apt install -y openssh-server && mkdir -p ~/.ssh && chmod 700 ~/.ssh && echo '{pub_key}' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys",
                    language="bash",
                )
            st.markdown("3. For concurrent DDP training, run `run_cluster_multi.bat` on Windows and have partner run:")
            st.code(
                "bash scripts/join_cluster.sh --master-addr <NODE0_LAN_IP> --epochs 15 --skip-check",
                language="bash",
            )

    st.divider()

    input_mode = st.radio(
        "MRI Input Source",
        ["Upload MRI Scan Photo", "Select from system testing images/"],
        horizontal=True,
    )

    selected_bytes: bytes | None = None
    selected_name: str = ""
    selected_gt: str = ""
    selected_source_type: str = "uploaded"

    manifest_df = load_system_testing_manifest(SYSTEM_TEST_IMAGES_DIR)

    if input_mode == "Upload MRI Scan Photo":
        uploaded = st.file_uploader(
            "Upload an MRI scan image (.png, .jpg, .jpeg, .tif, .tiff, .bmp)",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        )
        if uploaded is not None:
            selected_bytes = uploaded.getvalue()
            selected_name = uploaded.name
            selected_source_type = "uploaded"
    else:
        if manifest_df.empty:
            st.warning(
                f"No images found in `{SYSTEM_TEST_IMAGES_DIR}`. Run `py -m scripts.prepare_test_images` first."
            )
        else:
            options = manifest_df["filename"].tolist()
            chosen_file = st.selectbox(
                f"Curated MRI Test Scans ({len(options)} available in `system testing images/`)",
                options=options,
            )
            row = manifest_df[manifest_df["filename"] == chosen_file].iloc[0]
            file_path = SYSTEM_TEST_IMAGES_DIR / str(chosen_file)
            selected_bytes = file_path.read_bytes()
            selected_name = str(chosen_file)
            selected_gt = str(row.get("ground_truth_label", "") or "")
            selected_source_type = "system_testing_images"
            st.caption(
                f"Patient: `{row.get('patient_id', 'unknown')}` · "
                f"Ground Truth: **{selected_gt or 'n/a'}** · "
                f"GT Tumor Pixels: `{row.get('gt_tumor_pixels', 'n/a')}`"
            )

    if selected_bytes is not None:
        preview_col, action_col = st.columns([1, 2])
        preview_u8 = _render_preview_from_bytes(selected_bytes, Path(selected_name).suffix)
        if preview_u8 is not None:
            preview_col.image(preview_u8, caption=f"Preview: {selected_name}", use_container_width=True)
        with action_col:
            st.markdown(f"**Selected Scan:** `{selected_name}`")
            st.markdown(
                "Clicking **Classify on Both Nodes** sends this MRI scan over SSH/SCP to both "
                "`Ubuntu-DDP-Node0` and `Ubuntu-DDP-Node1` in parallel, runs the trained `MedicalUNet` "
                "automatically (no manual thresholds), computes cross-node consensus, and writes all artifacts to `test exports/`."
            )
            if st.button("Classify on Both Nodes & Export Results", type="primary", use_container_width=True):
                with st.spinner(f"Running distributed inference on Node 0 and Node 1 for {selected_name}..."):
                    consensus = classify_scan_on_both_nodes(
                        scan_bytes=selected_bytes,
                        original_filename=selected_name,
                        source_type=selected_source_type,
                        ground_truth_label=selected_gt,
                        nodes=nodes,
                        test_exports_dir=TEST_EXPORTS_DIR,
                    )
                    st.session_state["latest_classification"] = consensus

    if not manifest_df.empty:
        with st.expander("Systematic Batch Classification (`system testing images/`)"):
            st.write(
                f"Run all **{len(manifest_df)}** curated MRI scans through both nodes sequentially and export every report to `test exports/`."
            )
            if st.button("Run Batch Test on All System Testing Images", use_container_width=True):
                progress = st.progress(0.0)
                batch_rows = []
                for idx, row in manifest_df.iterrows():
                    fname = str(row["filename"])
                    fpath = SYSTEM_TEST_IMAGES_DIR / fname
                    gt = str(row.get("ground_truth_label", "") or "")
                    progress.progress((idx + 1) / len(manifest_df), text=f"Classifying {fname} ({idx + 1}/{len(manifest_df)})...")
                    res = classify_scan_on_both_nodes(
                        scan_bytes=fpath.read_bytes(),
                        original_filename=fname,
                        source_type="system_testing_batch",
                        ground_truth_label=gt,
                        nodes=nodes,
                        test_exports_dir=TEST_EXPORTS_DIR,
                    )
                    batch_rows.append(
                        {
                            "image_name": fname,
                            "ground_truth": gt,
                            "consensus": res["consensus_classification"],
                            "agree": res["classification_agreement"],
                            "mask_dice": res["mask_dice_between_nodes"],
                            "node0_ms": res["nodes"]["node0"].get("inference_time_ms"),
                            "node1_ms": res["nodes"]["node1"].get("inference_time_ms"),
                        }
                    )
                    st.session_state["latest_classification"] = res
                st.dataframe(pd.DataFrame(batch_rows), use_container_width=True, hide_index=True)

    if "latest_classification" in st.session_state:
        st.divider()
        st.subheader("Latest Dual-Node Classification Result")
        _render_consensus_result(st.session_state["latest_classification"])


def render_test_exports_page() -> None:
    st.subheader("Test Exports Archive (`test exports/`)")
    history_df = load_test_exports_history(TEST_EXPORTS_DIR)
    if history_df.empty:
        st.info(
            "No classification runs exported to `test exports/` yet. Use **MRI Scan Classifier (Both Nodes)** to classify an MRI scan."
        )
        return

    total_runs = len(history_df)
    tumor_runs = int((history_df["consensus_classification"] == "Tumor Detected").sum())
    healthy_runs = int((history_df["consensus_classification"] == "No Tumor Detected").sum())
    agree_series = history_df["classification_agreement"].astype(str)
    agree_count = int((agree_series == "True").sum())

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Test Exports", f"{total_runs}")
    e2.metric("Tumor Detected", f"{tumor_runs}")
    e3.metric("No Tumor Detected", f"{healthy_runs}")
    e4.metric("Cross-Node Agreement", f"{agree_count}/{total_runs}")

    st.dataframe(history_df, use_container_width=True, hide_index=True)

    history_csv = TEST_EXPORTS_DIR / "classification_history.csv"
    if history_csv.exists():
        st.download_button(
            "Download Full History CSV",
            data=history_csv.read_bytes(),
            file_name="classification_history.csv",
            mime="text/csv",
        )

    st.divider()
    run_ids = history_df["run_id"].tolist()
    chosen_run = st.selectbox("Inspect Exported Run", options=run_ids)
    selected_row = history_df[history_df["run_id"] == chosen_run].iloc[0]
    export_dir = Path(str(selected_row["export_dir"]))
    if not export_dir.exists():
        export_dir = TEST_EXPORTS_DIR / str(chosen_run)

    report_path = export_dir / "report.png"
    if report_path.exists():
        st.image(str(report_path), caption=f"Side-by-Side Report: {chosen_run}", use_container_width=True)

    summary_path = export_dir / "consensus_summary.json"
    if summary_path.exists():
        with st.expander("View `consensus_summary.json`"):
            st.json(json.loads(summary_path.read_text(encoding="utf-8")))


st.title("Distributed Medical Image Processing Dashboard")
st.caption(
    "PyTorch DistributedDataParallel (Gloo CPU Backend) · Oracle VirtualBox Cluster · LGG Brain MRI Segmentation & Classification"
)

running_vms = get_running_vms()
with st.sidebar:
    st.header("Navigation")
    active_page = st.radio(
        "Workspace View",
        [
            "MRI Scan Classifier (Both Nodes)",
            "Test Exports Archive",
            "Scaling & Convergence",
            "Tumor Mask Overlays",
            "Dataset Slice Explorer",
            "Topology & Launch Commands",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.header("Cluster Mode & Status")
    cluster_mode = st.radio(
        "Cluster Mode",
        ["Solo (Local 2-VM)", "Multi-Device (Partner Node 1)"],
        label_visibility="collapsed",
    )
    if running_vms is None:
        st.info("VirtualBox status unavailable on this host.")
    else:
        vms_to_show = (
            ("Ubuntu-DDP-Node0",)
            if cluster_mode.startswith("Multi-Device")
            else ("Ubuntu-DDP-Node0", "Ubuntu-DDP-Node1")
        )
        for vm_name in vms_to_show:
            if vm_name in running_vms:
                st.success(f"{vm_name}: Running")
            else:
                st.warning(f"{vm_name}: Stopped")
    if st.button("Refresh Data & VM Status", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    with st.expander("Node SSH Settings"):
        node0_host_in = st.text_input("Node 0 IP", value=DEFAULT_NODES[0].host)
        node0_user_in = st.text_input("Node 0 SSH User", value=DEFAULT_NODES[0].username)
        node1_host_in = st.text_input(
            "Node 1 IP / Tailscale Name",
            value="medical-node1" if cluster_mode.startswith("Multi-Device") else DEFAULT_NODES[1].host,
        )
        node1_user_in = st.text_input("Node 1 SSH User", value=DEFAULT_NODES[1].username)
        jump_via_node0 = False
        if cluster_mode.startswith("Multi-Device"):
            jump_via_node0 = st.checkbox(
                "Relay Node 1 SSH via Node 0 (use if Tailscale is only inside VMs)",
                value=True,
            )

    st.divider()
    st.markdown("**Quick Launchers**")
    st.code("run_cluster_solo.bat", language="bat")
    st.code("run_cluster_multi.bat", language="bat")
    st.caption("Solo runs both local VMs; Multi-Device boots Node 0 and waits for Partner Node 1.")


proxy_jump_val = (
    f"{(node0_user_in.strip() or DEFAULT_NODES[0].username)}@{(node0_host_in.strip() or DEFAULT_NODES[0].host)}"
    if (cluster_mode.startswith("Multi-Device") and jump_via_node0)
    else ""
)
node_configs = _build_node_configs(
    node0_host_in,
    node1_host_in,
    node0_user_in,
    node1_user_in,
    node1_local_vm=not cluster_mode.startswith("Multi-Device"),
    node1_proxy_jump=proxy_jump_val,
)
combined_runs, summary_df = load_run_metrics()
dataset_index = get_dataset_index()

col1, col2, col3, col4 = st.columns(4)
if not summary_df.empty and "speedup_vs_single" in summary_df.columns:
    ddp_rows = summary_df[summary_df["world_size"] > 1]
    best_speedup = (
        f"{ddp_rows['speedup_vs_single'].max():.2f}x"
        if not ddp_rows.empty and pd.notna(ddp_rows["speedup_vs_single"].max())
        else "n/a"
    )
    peak_tp = f"{summary_df['mean_throughput_img_per_sec'].max():.2f} img/s"
    best_dice = f"{summary_df['best_val_dice'].max():.4f}"
else:
    best_speedup, peak_tp, best_dice = "n/a", "n/a", "n/a"

patient_count = len({item["patient_id"] for item in dataset_index}) if dataset_index else 0
col1.metric("Multi-VM Speedup", best_speedup)
col2.metric("Peak Throughput", peak_tp)
col3.metric("Best Validation Dice", best_dice)
col4.metric("MRI Slices / Patients", f"{len(dataset_index):,} / {patient_count}")

st.divider()

if active_page == "MRI Scan Classifier (Both Nodes)":
    render_classifier_page(node_configs, cluster_mode=cluster_mode)

elif active_page == "Test Exports Archive":
    render_test_exports_page()

elif active_page == "Scaling & Convergence":
    if summary_df.empty or combined_runs.empty:
        st.info(
            "No benchmark CSVs found in `results/` yet. Run `run_cluster.bat` or `train_medical_ddp.py` first."
        )
    else:
        st.subheader("Run Comparison Summary")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            loss_chart = (
                alt.Chart(combined_runs)
                .mark_line(point=True)
                .encode(
                    x=alt.X("epoch:Q", title="Epoch"),
                    y=alt.Y("val_loss:Q", title="Validation Dice-CE Loss"),
                    color=alt.Color("run_label:N", title="Run"),
                    tooltip=["run_label", "epoch", "train_loss", "val_loss", "val_dice"],
                )
                .properties(title="Validation Loss vs. Epoch", height=320)
            )
            st.altair_chart(loss_chart, use_container_width=True)

        with c2:
            dice_chart = (
                alt.Chart(combined_runs)
                .mark_line(point=True)
                .encode(
                    x=alt.X("epoch:Q", title="Epoch"),
                    y=alt.Y("val_dice:Q", title="Validation Dice Score", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("run_label:N", title="Run"),
                    tooltip=["run_label", "epoch", "val_dice", "val_iou", "val_pixel_acc"],
                )
                .properties(title="Validation Dice Score vs. Epoch", height=320)
            )
            st.altair_chart(dice_chart, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            time_chart = (
                alt.Chart(summary_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("label:N", title="Configuration"),
                    y=alt.Y("mean_epoch_time_sec:Q", title="Mean Epoch Time (sec)"),
                    color=alt.Color("label:N", legend=None),
                    tooltip=["label", "world_size", "mean_epoch_time_sec", "speedup_vs_single"],
                )
                .properties(title="Mean Epoch Wall Time (Lower is Better)", height=300)
            )
            st.altair_chart(time_chart, use_container_width=True)

        with c4:
            tp_chart = (
                alt.Chart(summary_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("label:N", title="Configuration"),
                    y=alt.Y("mean_throughput_img_per_sec:Q", title="Throughput (images/sec)"),
                    color=alt.Color("label:N", legend=None),
                    tooltip=["label", "world_size", "mean_throughput_img_per_sec"],
                )
                .properties(title="Training Throughput (Higher is Better)", height=300)
            )
            st.altair_chart(tp_chart, use_container_width=True)

elif active_page == "Tumor Mask Overlays":
    overlay_files = sorted(OVERLAYS_DIR.glob("*.png")) if OVERLAYS_DIR.exists() else []
    if not overlay_files:
        st.info(
            "No prediction overlays found in `results/overlays/` yet. Run `python3 -m scripts.predict_overlay` on Node 0 and sync `results/`."
        )
    else:
        st.subheader(f"Predicted Tumor Overlays ({len(overlay_files)} validation slices)")
        selected_name = st.selectbox(
            "Select Overlay Image",
            options=[p.name for p in overlay_files],
        )
        selected_path = OVERLAYS_DIR / selected_name
        st.image(str(selected_path), caption=selected_name, use_container_width=True)

        with st.expander("View All Overlays"):
            cols = st.columns(2)
            for idx, img_path in enumerate(overlay_files):
                cols[idx % 2].image(str(img_path), caption=img_path.name, use_container_width=True)

elif active_page == "Dataset Slice Explorer":
    if not dataset_index:
        st.warning(f"Dataset not found at `{DATA_DIR}`.")
    else:
        df_idx = pd.DataFrame(dataset_index)
        patients = sorted(df_idx["patient_id"].unique().tolist())
        chosen_patient = st.selectbox("Patient ID", patients)
        patient_slices = df_idx[df_idx["patient_id"] == chosen_patient].reset_index(drop=True)
        slice_idx = st.slider(
            "Slice Index",
            min_value=0,
            max_value=max(0, len(patient_slices) - 1),
            value=min(len(patient_slices) // 2, max(0, len(patient_slices) - 1)),
        )
        row = patient_slices.iloc[slice_idx]
        scan_chw, mask_hw = preprocess_scan_and_mask(
            row["scan_path"], row["mask_path"], image_size=256, in_channels=1, apply_denoise=False
        )
        scan_u8 = np.clip(
            (scan_chw[0] - scan_chw[0].min()) / (scan_chw[0].max() - scan_chw[0].min() + 1e-6) * 255.0,
            0,
            255,
        ).astype(np.uint8)
        rgb = cv2.cvtColor(scan_u8, cv2.COLOR_GRAY2RGB)
        overlay = rgb.copy()
        overlay[mask_hw == 1] = [46, 204, 113]
        blended = cv2.addWeighted(rgb, 0.65, overlay, 0.35, 0)

        sc1, sc2 = st.columns(2)
        sc1.image(scan_u8, caption=f"FLAIR MRI: {row['scan_name']}", use_container_width=True)
        sc2.image(
            blended,
            caption=f"Ground Truth Tumor Mask (tumor pixels: {int(mask_hw.sum())})",
            use_container_width=True,
        )

elif active_page == "Topology & Launch Commands":
    st.subheader("Cluster Launch Command Builder")
    mode = st.radio(
        "Cluster Network Mode",
        ["Host-Only (Single Laptop Multi-VM)", "Bridged LAN (Multi-Laptop / Partner Node 1)"],
        horizontal=True,
    )
    default_ip = "192.168.56.101" if "Host-Only" in mode else "192.168.1.101"
    col_a, col_b, col_c, col_d = st.columns(4)
    master_ip = col_a.text_input("Master IP (Node 0)", value=default_ip)
    nnodes = col_b.number_input("Total VMs (NNODES)", min_value=2, max_value=8, value=2)
    threads = col_c.number_input("OMP_NUM_THREADS", min_value=1, max_value=8, value=1)
    epochs_in = col_d.number_input("Epochs", min_value=1, max_value=100, value=15)

    st.markdown("**Node 0 (Master, Rank 0 — Your Machine):**")
    st.code(
        f"MASTER_ADDR={master_ip} NNODES={nnodes} OMP_NUM_THREADS={threads} bash scripts/run_master.sh --epochs {epochs_in}",
        language="bash",
    )
    st.markdown("**Node 1+ (Worker, Rank 1..N-1 — Second VM or Partner Device):**")
    st.code(
        f"MASTER_ADDR={master_ip} NNODES={nnodes} NODE_RANK=1 OMP_NUM_THREADS={threads} bash scripts/join_cluster.sh --epochs {epochs_in}",
        language="bash",
    )
    if "Bridged" in mode:
        st.info(
            "Partner Setup: Both devices must be on the same LAN/Wi-Fi (VirtualBox Adapter 2 set to Bridged Adapter, or native Ubuntu/WSL). "
            "Allow TCP port `29500` + ephemeral Gloo ports on Master (`sudo ufw allow from 192.168.1.0/24 proto tcp` or disable firewall on the LAN interface). "
            "`join_cluster.sh` auto-detects the active network interface toward `MASTER_ADDR`, verifies PyTorch/dataset, runs `scripts.check_cluster`, and starts training concurrently."
        )
