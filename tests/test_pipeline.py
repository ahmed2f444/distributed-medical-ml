"""Unit tests for dataset discovery, patient splitting, preprocessing, and model/loss."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.preprocessing import (
    discover_mri_pairs,
    preprocess_scan_and_mask,
    preprocess_single_scan,
    split_by_patient,
)


DATASET_ROOT = Path(__file__).resolve().parents[1] / "data" / "lgg-mri-segmentation"


@pytest.mark.skipif(not DATASET_ROOT.exists(), reason="Dataset directory not downloaded.")
def test_discover_and_patient_split_no_leakage() -> None:
    pairs = discover_mri_pairs(DATASET_ROOT)
    assert len(pairs) == 3929

    train_pairs, val_pairs = split_by_patient(pairs, val_split=0.2, seed=42)
    assert len(train_pairs) > 0
    assert len(val_pairs) > 0
    assert len(train_pairs) + len(val_pairs) == 3929

    train_patients = {p.patient_id for p in train_pairs}
    val_patients = {p.patient_id for p in val_pairs}
    assert len(train_patients) + len(val_patients) == 110
    assert train_patients.isdisjoint(val_patients)


@pytest.mark.skipif(not DATASET_ROOT.exists(), reason="Dataset directory not downloaded.")
def test_preprocess_scan_and_mask_shapes_and_normalization() -> None:
    pairs = discover_mri_pairs(DATASET_ROOT)
    sample = pairs[0]
    scan_chw, mask_hw = preprocess_scan_and_mask(
        scan_path=sample.scan_path,
        mask_path=sample.mask_path,
        image_size=128,
        in_channels=1,
        apply_denoise=True,
        augment=False,
    )
    assert scan_chw.shape == (1, 128, 128)
    assert mask_hw.shape == (128, 128)
    assert set(mask_hw.flatten().tolist()).issubset({0, 1})
    assert abs(float(scan_chw.mean())) < 1e-4

    aug_scan, aug_mask = preprocess_scan_and_mask(
        scan_path=sample.scan_path,
        mask_path=sample.mask_path,
        image_size=256,
        in_channels=3,
        apply_denoise=False,
        augment=True,
    )
    assert aug_scan.shape == (3, 256, 256)
    assert aug_mask.shape == (256, 256)
    assert set(aug_mask.flatten().tolist()).issubset({0, 1})


def test_medical_unet_and_loss_when_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    from src.model import DiceCrossEntropyLoss, MedicalUNet

    model = MedicalUNet(in_channels=1, out_classes=2, base_features=8)
    criterion = DiceCrossEntropyLoss(fg_weight=3.0, smooth=1.0)

    scans = torch.randn(2, 1, 64, 64)
    masks = torch.randint(0, 2, (2, 64, 64))
    logits = model(scans)
    assert logits.shape == (2, 2, 64, 64)

    loss = criterion(logits, masks)
    assert float(loss.item()) > 0.0
    loss.backward()

    # Empty-mask batch should produce finite, bounded loss without 1e-5 instability.
    empty_masks = torch.zeros((2, 64, 64), dtype=torch.long)
    empty_loss = criterion(model(scans), empty_masks)
    assert torch.isfinite(empty_loss)
    assert float(empty_loss.item()) >= 0.0

    # Residual + Attention U-Net with 3 multimodal channels and Focal + Sample Dice loss.
    attn_model = MedicalUNet(
        in_channels=3, out_classes=2, base_features=8, residual=True, attention=True, dropout=0.1
    )
    focal_criterion = DiceCrossEntropyLoss(
        fg_weight=2.5, smooth=1.0, focal_gamma=2.0, sample_dice_weight=0.5
    )
    rgb_scans = torch.randn(2, 3, 64, 64)
    attn_logits = attn_model(rgb_scans)
    assert attn_logits.shape == (2, 2, 64, 64)
    focal_loss = focal_criterion(attn_logits, masks)
    assert torch.isfinite(focal_loss) and float(focal_loss.item()) > 0.0
    focal_loss.backward()


def test_benchmark_summary_and_plotting(tmp_path: Path) -> None:
    from scripts.plot_benchmarks import plot_benchmarks, save_summary_csv, summarize_runs

    single_csv = tmp_path / "metrics_single_node.csv"
    single_csv.write_text(
        "epoch,world_size,train_loss,val_loss,val_dice,val_iou,val_pixel_acc,epoch_time_sec,throughput_img_per_sec\n"
        "1,1,0.50,0.45,0.60,0.45,0.95,100.0,30.0\n"
        "2,1,0.40,0.35,0.70,0.55,0.96,100.0,30.0\n",
        encoding="utf-8",
    )
    ddp_csv = tmp_path / "metrics_ddp_w2.csv"
    ddp_csv.write_text(
        "epoch,world_size,train_loss,val_loss,val_dice,val_iou,val_pixel_acc,epoch_time_sec,throughput_img_per_sec\n"
        "1,2,0.50,0.44,0.62,0.46,0.95,55.0,54.5\n"
        "2,2,0.39,0.34,0.72,0.56,0.96,55.0,54.5\n",
        encoding="utf-8",
    )

    loaded, summaries = summarize_runs([single_csv, ddp_csv])
    assert len(summaries) == 2
    assert summaries[0].world_size == 1
    assert summaries[0].speedup_vs_single == pytest.approx(1.0)
    assert summaries[1].world_size == 2
    assert summaries[1].speedup_vs_single == pytest.approx(100.0 / 55.0)

    summary_csv = tmp_path / "benchmark_summary.csv"
    save_summary_csv(summaries, summary_csv)
    conv_path, scale_path = plot_benchmarks(loaded, summaries, tmp_path)
    assert summary_csv.exists()
    assert conv_path.exists()
    assert scale_path.exists()


def test_streamlit_dashboard_renders_without_errors() -> None:
    app_test = pytest.importorskip("streamlit.testing.v1")
    dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
    at = app_test.AppTest.from_file(str(dashboard_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate across all sidebar pages to verify every view renders cleanly.
    for page_name in [
        "Test Exports Archive",
        "Scaling & Convergence",
        "Tumor Mask Overlays",
        "Dataset Slice Explorer",
        "Topology & Launch Commands",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception


def test_preprocess_single_scan_and_system_testing_images() -> None:
    pytest.importorskip("pandas")
    from src.cluster_inference import (
        SYSTEM_TEST_IMAGES_DIR,
        load_system_testing_manifest,
    )

    if not SYSTEM_TEST_IMAGES_DIR.exists():
        pytest.skip("`system testing images/` directory not present on this node.")
    manifest = load_system_testing_manifest(SYSTEM_TEST_IMAGES_DIR)
    assert not manifest.empty
    assert "Tumor Detected" in set(manifest["ground_truth_label"])
    assert "No Tumor Detected" in set(manifest["ground_truth_label"])
    assert "new_scans" in set(manifest["folder"])
    assert "root" in set(manifest["folder"])

    sample_path = SYSTEM_TEST_IMAGES_DIR / str(manifest.iloc[0]["filename"])
    scan_chw, display_u8 = preprocess_single_scan(
        sample_path, image_size=128, in_channels=1, apply_denoise=True
    )
    assert scan_chw.shape == (1, 128, 128)
    assert display_u8.shape == (128, 128)
    assert abs(float(scan_chw.mean())) < 1e-4


def test_cluster_inference_export_and_consensus_pipeline(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    import cv2
    import numpy as np
    from src.cluster_inference import (
        append_export_history,
        build_consensus_summary,
        compute_mask_agreement,
        load_test_exports_history,
        render_dual_node_report,
    )

    export_dir = tmp_path / "run_001"
    export_dir.mkdir(parents=True)

    preview = np.full((128, 128), 100, dtype=np.uint8)
    cv2.imwrite(str(export_dir / "input_preview.png"), preview)

    mask0 = np.zeros((128, 128), dtype=np.uint8)
    mask0[20:40, 20:40] = 255
    mask1 = np.zeros((128, 128), dtype=np.uint8)
    mask1[20:40, 20:40] = 255
    cv2.imwrite(str(export_dir / "node0_mask.png"), mask0)
    cv2.imwrite(str(export_dir / "node1_mask.png"), mask1)

    overlay = np.zeros((256, 256, 3), dtype=np.uint8)
    cv2.imwrite(str(export_dir / "node0_overlay.png"), overlay)
    cv2.imwrite(str(export_dir / "node1_overlay.png"), overlay)

    dice, match_pct = compute_mask_agreement(
        export_dir / "node0_mask.png", export_dir / "node1_mask.png"
    )
    assert dice == pytest.approx(1.0)
    assert match_pct == pytest.approx(100.0)

    n0 = {
        "status": "ok",
        "classification": "Tumor Detected",
        "confidence_pct": 91.5,
        "tumor_pixels": 400,
        "tumor_area_pct": 2.441,
        "inference_time_ms": 42.1,
    }
    n1 = dict(n0)

    consensus = build_consensus_summary(
        run_id="run_001",
        image_name="sample.png",
        source_type="system_testing_images",
        ground_truth_label="Tumor Detected",
        node0_result=n0,
        node1_result=n1,
        mask_dice=dice,
        pixel_match_pct=match_pct,
        export_dir=export_dir,
    )
    assert consensus["classification_agreement"] is True
    assert consensus["consensus_classification"] == "Tumor Detected"

    report_path = export_dir / "report.png"
    render_dual_node_report(
        input_preview_path=export_dir / "input_preview.png",
        node0_overlay_path=export_dir / "node0_overlay.png",
        node1_overlay_path=export_dir / "node1_overlay.png",
        consensus=consensus,
        out_path=report_path,
    )
    assert report_path.exists()

    history_csv = tmp_path / "classification_history.csv"
    append_export_history(consensus, history_csv)
    history_df = load_test_exports_history(tmp_path)
    assert len(history_df) == 1
    assert history_df.iloc[0]["run_id"] == "run_001"


def test_classify_scan_when_torch_installed(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import cv2
    import numpy as np
    from scripts.classify_scan import classify_scan
    from src.model import MedicalUNet

    ckpt_path = tmp_path / "test_ckpt.pt"
    model = MedicalUNet(in_channels=1, out_classes=2, base_features=8)
    torch.save(
        {
            "epoch": 1,
            "val_dice": 0.5,
            "model_state_dict": model.state_dict(),
            "config": {
                "data": {"image_size": 128, "in_channels": 1, "apply_denoise": True},
                "model": {"in_channels": 1, "out_classes": 2, "base_features": 8},
            },
        },
        ckpt_path,
    )
    sample_path = tmp_path / "sample_mri.png"
    rng = np.random.default_rng(0)
    cv2.imwrite(str(sample_path), rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))

    res, overlay_rgb, mask_u8 = classify_scan(
        sample_path, ckpt_path, node_name="test-node", mode="hybrid", fast_checkpoint_path=ckpt_path
    )
    assert res["status"] == "ok"
    assert res["classification"] in {"Tumor Detected", "No Tumor Detected"}
    assert overlay_rgb.shape == (256, 256, 3)
    assert mask_u8.shape == (128, 128)


def test_remote_partner_probe_and_boot_reset_retry(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    import subprocess
    from src import cluster_inference as ci

    partner = ci.NodeConfig(
        node_id="node1",
        display_name="Node 1 (Partner)",
        vm_name="Ubuntu-DDP-Node1",
        host="192.168.1.102",
        username="partner",
    )

    called_ssh = {"count": 0}

    def fake_run_ssh(node, cmd, timeout=45):
        called_ssh["count"] += 1
        return subprocess.CompletedProcess(
            args=[], returncode=0, stdout="PY_OK\nCKPT_OK\nSCRIPT_OK\npartner-laptop\n", stderr=""
        )

    monkeypatch.setattr(ci, "_run_ssh", fake_run_ssh)
    status = ci.probe_node(partner, running_vms=[])
    assert called_ssh["count"] == 1
    assert status.vm_running is None
    assert status.ready_for_inference is True
    assert status.hostname == "partner-laptop"

    # Verify local VM boot reset retry invokes VBoxManage controlvm reset after SSH timeout.
    fake_vbox = tmp_path / "VBoxManage.exe"
    fake_vbox.write_text("", encoding="utf-8")
    monkeypatch.setattr(ci, "VBOXMANAGE", fake_vbox)
    monkeypatch.setattr(ci, "list_running_virtualbox_vms", lambda: [])
    monkeypatch.setattr(ci.time, "sleep", lambda _: None)

    vbox_calls: list[list[str]] = []

    def fake_subproc_run(cmd, **kwargs):
        vbox_calls.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ci.subprocess, "run", fake_subproc_run)
    wait_results = iter([False, True])
    monkeypatch.setattr(ci, "wait_for_ssh_port", lambda *a, **kw: next(wait_results))

    local_node = ci.DEFAULT_NODES[1]
    logs = ci.start_cluster_vms(
        nodes=(local_node, partner), headless=True, ssh_timeout_sec=1, boot_retries=1
    )
    assert any("resetting VM" in line for line in logs)
    assert any("remote partner host" in line for line in logs)
    assert any("controlvm" in cmd and "reset" in cmd for cmd in vbox_calls)

    # Verify active VirtualBox session lock ("already locked by a session") does not fail startup.
    def fake_locked_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr="VBoxManage.exe: error: The machine 'Ubuntu-DDP-Node0' is already locked by a session",
        )

    monkeypatch.setattr(ci.subprocess, "run", fake_locked_run)
    monkeypatch.setattr(ci, "wait_for_ssh_port", lambda *a, **kw: True)
    lock_logs = ci.start_cluster_vms(nodes=(ci.DEFAULT_NODES[0],), headless=True, ssh_timeout_sec=1)
    assert any("session already active" in line for line in lock_logs)

    # Verify tar+SHA256 sync skips uploading checkpoint when remote digest matches.
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    fake_ckpt = ckpt_dir / "best_medical_unet.pt"
    fake_ckpt.write_bytes(b"checkpoint-bytes-for-hash-test")
    expected_sha = ci._sha256_file(fake_ckpt)

    scp_uploads: list[str] = []
    tar_calls: list[int] = []

    def fake_ssh_stdin(node, cmd, stdin_bytes, timeout=60):
        tar_calls.append(len(stdin_bytes))
        sha_out = (
            f"best_medical_unet.pt:{expected_sha}\nbest_medical_unet_128.pt:NO_CKPT"
            if node.node_id == "node0"
            else "best_medical_unet.pt:MISMATCH\nbest_medical_unet_128.pt:NO_CKPT"
        )
        return subprocess.CompletedProcess(
            args=[], returncode=0, stdout=sha_out.encode("utf-8"), stderr=b""
        )

    monkeypatch.setattr(ci, "_run_ssh_stdin", fake_ssh_stdin)
    monkeypatch.setattr(
        ci, "_scp_to_node", lambda node, lp, rp, timeout=60: scp_uploads.append(f"{node.node_id}:{lp.name}")
    )
    sync_logs = ci.sync_cluster_inference_assets(nodes=ci.DEFAULT_NODES, checkpoints_dir=ckpt_dir)
    assert len(tar_calls) == 2 and all(size > 0 for size in tar_calls)
    assert scp_uploads == ["node1:best_medical_unet.pt"]
    assert any("already up to date (SHA256 match)" in line for line in sync_logs)
