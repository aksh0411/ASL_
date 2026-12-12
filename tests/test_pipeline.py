"""Automated tests for aslTEST preprocessing, models, sentence builder, and Ollama polisher."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from asl_features import (  # noqa: E402
    DEFAULT_SEQ_LEN,
    FACE_INDICES,
    NUM_BASE_FEATURES,
    NUM_BASE_LANDMARKS,
    NUM_FEATURES,
    NUM_HAND_FEATURES,
    NUM_LANDMARKS,
    assign_hands_by_pose_wrist,
    augment_sequence,
    extract_from_gislr_dataframe,
    landmarks_list_to_array,
    normalize_frame,
    normalize_single_hand,
    resample_sequence,
)
from asl_model import (  # noqa: E402
    ASLSequenceClassifier,
    AlphabetMLP,
    load_alphabet_checkpoint,
    load_checkpoint,
    save_alphabet_checkpoint,
    save_checkpoint,
)
from ollama_polisher import OllamaSentencePolisher, build_gloss_prompt, polish_once  # noqa: E402
from sentence_builder import SentenceBuilder  # noqa: E402


class _FakeLM:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = x
        self.y = y
        self.z = z


class PipelineTests(unittest.TestCase):
    def test_normalization_translation_and_scale_invariance_v2(self) -> None:
        base = np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
        base[42] = [0.4, 0.5, 0.0]
        base[43] = [0.6, 0.5, 0.0]
        base[21] = [0.5, 0.3, -0.1]
        base[49] = [0.5, 0.35, -0.02]

        shifted_scaled = base.copy()
        valid = ~np.isnan(shifted_scaled).any(axis=1)
        shifted_scaled[valid] *= 1.5
        shifted_scaled[valid] += np.array([0.2, -0.1, 0.05], dtype=np.float32)

        norm1 = normalize_frame(base)
        norm2 = normalize_frame(shifted_scaled)
        np.testing.assert_allclose(norm1, norm2, atol=1e-5)

    def test_normalize_single_hand_aspect_invariance(self) -> None:
        # Same physical square hand shape observed in a 200x200 image vs a 360x480 3:4 webcam crop
        # Raw pixel coords of wrist=(100,100), index_tip=(140,60), middle_mcp=(100,60)
        sq_lms = [_FakeLM(0.5, 0.5, 0.0) for _ in range(21)]
        sq_lms[8] = _FakeLM(0.7, 0.3, 0.0)   # +40px x, -40px y in 200x200
        sq_lms[9] = _FakeLM(0.5, 0.3, 0.0)   # 40px palm length

        crop_lms = [_FakeLM(0.5, 0.5, 0.0) for _ in range(21)]
        crop_lms[8] = _FakeLM(0.5 + 40 / 360.0, 0.5 - 40 / 480.0, 0.0)
        crop_lms[9] = _FakeLM(0.5, 0.5 - 40 / 480.0, 0.0)

        v_sq = normalize_single_hand(sq_lms, width=200.0, height=200.0)
        v_crop = normalize_single_hand(crop_lms, width=360.0, height=480.0)
        self.assertEqual(v_sq.shape, (NUM_HAND_FEATURES,))
        np.testing.assert_allclose(v_sq, v_crop, atol=1e-5)

    def test_assign_hands_by_pose_wrist(self) -> None:
        pose = [_FakeLM(0.5, 0.5, 0.0) for _ in range(17)]
        pose[15] = _FakeLM(0.3, 0.7, 0.0)  # left wrist
        pose[16] = _FakeLM(0.7, 0.7, 0.0)  # right wrist

        hand_near_right = [_FakeLM(0.71, 0.68, 0.0) for _ in range(21)]
        hand_near_left = [_FakeLM(0.29, 0.69, 0.0) for _ in range(21)]

        l_only, r_only = assign_hands_by_pose_wrist([hand_near_right], pose)
        self.assertIsNone(l_only)
        self.assertIs(r_only, hand_near_right)

        l_both, r_both = assign_hands_by_pose_wrist([hand_near_right, hand_near_left], pose)
        self.assertIs(l_both, hand_near_left)
        self.assertIs(r_both, hand_near_right)

    def test_all_nan_frame_returns_zeros(self) -> None:
        for n_lm in (NUM_BASE_LANDMARKS, NUM_LANDMARKS):
            empty = np.full((n_lm, 3), np.nan, dtype=np.float32)
            out = normalize_frame(empty)
            self.assertEqual(out.shape, (n_lm, 3))
            self.assertTrue(np.all(out == 0.0))

    def test_resample_sequence_lengths(self) -> None:
        seq_short = np.ones((10, NUM_FEATURES), dtype=np.float32)
        seq_long = np.ones((75, NUM_BASE_FEATURES), dtype=np.float32)
        seq_single = np.full((1, NUM_FEATURES), 2.5, dtype=np.float32)
        seq_empty = np.zeros((0, NUM_FEATURES), dtype=np.float32)

        self.assertEqual(resample_sequence(seq_short, 32).shape, (32, NUM_FEATURES))
        self.assertEqual(resample_sequence(seq_long, 32).shape, (32, NUM_BASE_FEATURES))
        out_single = resample_sequence(seq_single, 32)
        self.assertEqual(out_single.shape, (32, NUM_FEATURES))
        self.assertTrue(np.allclose(out_single, 2.5))
        self.assertTrue(np.all(resample_sequence(seq_empty, 32) == 0.0))

    def test_gislr_parquet_extraction_and_webcam_parity_with_face(self) -> None:
        rows = []
        pose_coords = {
            11: (0.4, 0.6, 0.0),
            12: (0.6, 0.6, 0.0),
            13: (0.35, 0.75, 0.0),
            14: (0.65, 0.75, 0.0),
            15: (0.42, 0.55, -0.02),
            16: (0.58, 0.52, -0.03),
        }
        face_coords = {f_idx: (0.5 + 0.001 * i, 0.3 + 0.002 * i, -0.01) for i, f_idx in enumerate(FACE_INDICES)}

        for frame in range(12):
            for p_idx, (px, py, pz) in pose_coords.items():
                rows.append({"frame": frame, "type": "pose", "landmark_index": p_idx, "x": px, "y": py, "z": pz})
            for f_idx, (fx, fy, fz) in face_coords.items():
                rows.append({"frame": frame, "type": "face", "landmark_index": f_idx, "x": fx, "y": fy, "z": fz})
            for idx in range(21):
                rows.append(
                    {
                        "frame": frame,
                        "type": "right_hand",
                        "landmark_index": idx,
                        "x": 0.55 + idx * 0.002,
                        "y": 0.5 - frame * 0.01,
                        "z": -0.05,
                    }
                )
        df = pd.DataFrame(rows)

        seq_v2 = extract_from_gislr_dataframe(df, target_len=DEFAULT_SEQ_LEN, include_face=True)
        self.assertEqual(seq_v2.shape, (DEFAULT_SEQ_LEN, NUM_FEATURES))
        self.assertFalse(np.isnan(seq_v2).any())

        seq_v1 = extract_from_gislr_dataframe(df, target_len=DEFAULT_SEQ_LEN, include_face=False)
        self.assertEqual(seq_v1.shape, (DEFAULT_SEQ_LEN, NUM_BASE_FEATURES))

        pose_list = [_FakeLM(0.0, 0.0, 0.0) for _ in range(17)]
        for p_idx, (px, py, pz) in pose_coords.items():
            pose_list[p_idx] = _FakeLM(px, py, pz)

        face_list = [_FakeLM(0.0, 0.0, 0.0) for _ in range(max(FACE_INDICES) + 1)]
        for f_idx, (fx, fy, fz) in face_coords.items():
            face_list[f_idx] = _FakeLM(fx, fy, fz)

        right_list = [_FakeLM(0.55 + idx * 0.002, 0.5, -0.05) for idx in range(21)]
        webcam_v2 = landmarks_list_to_array(
            left_hand=None,
            right_hand=right_list,
            pose=pose_list,
            face=face_list,
            include_face=True,
        )
        np.testing.assert_allclose(seq_v2[0], webcam_v2, atol=1e-5)

    def test_augmentation_preserves_shape_and_mirrors_cleanly(self) -> None:
        seq = np.zeros((DEFAULT_SEQ_LEN, NUM_FEATURES), dtype=np.float32)
        seq[:, 63:126] = 0.5  # only right hand populated
        for seed in range(10):
            aug = augment_sequence(seq, np.random.default_rng(seed))
            self.assertEqual(aug.shape, seq.shape)
            # After augmentation, at most one hand side is populated (either original R or mirrored L)
            left_active = np.any(aug[:, :63] != 0.0)
            right_active = np.any(aug[:, 63:126] != 0.0)
            self.assertFalse(left_active and right_active)
            self.assertTrue(np.all(aug[:, 126:] == 0.0))

    def test_model_train_save_load_roundtrip_192(self) -> None:
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        labels = ["hello", "water", "thanks"]

        X_list, y_list = [], []
        for cls_idx in range(len(labels)):
            for _ in range(12):
                arr = rng.normal(0.0, 0.05, size=(DEFAULT_SEQ_LEN, NUM_FEATURES)).astype(np.float32)
                arr[:, cls_idx * 10 : (cls_idx + 1) * 10] += 1.5
                X_list.append(arr)
                y_list.append(cls_idx)

        X = torch.from_numpy(np.stack(X_list))
        y = torch.tensor(y_list, dtype=torch.long)

        model = ASLSequenceClassifier(num_classes=len(labels), input_dim=NUM_FEATURES, hidden_dim=32, num_layers=2)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        loss_fn = torch.nn.CrossEntropyLoss()

        initial_loss = float(loss_fn(model(X), y).item())
        for _ in range(20):
            opt.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            opt.step()
        final_loss = float(loss_fn(model(X), y).item())
        self.assertLess(final_loss, initial_loss * 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "sign_model.pt"
            lbls = Path(tmp) / "labels.json"
            save_checkpoint(model, labels, ckpt, lbls, seq_len=DEFAULT_SEQ_LEN)

            loaded_model, loaded_labels, cfg = load_checkpoint(ckpt, device="cpu")
            self.assertEqual(loaded_labels, labels)
            self.assertEqual(cfg["input_dim"], NUM_FEATURES)
            self.assertEqual(json.loads(lbls.read_text(encoding="utf-8"))["1"], "water")

            with torch.no_grad():
                model.eval()
                np.testing.assert_allclose(
                    model(X[:3]).numpy(),
                    loaded_model(X[:3]).numpy(),
                    atol=1e-6,
                )

    def test_alphabet_mlp_save_load_roundtrip(self) -> None:
        torch.manual_seed(1)
        letters = ["A", "B", "C"]
        model = AlphabetMLP(num_classes=3, input_dim=NUM_HAND_FEATURES)
        sample = torch.randn(4, NUM_HAND_FEATURES)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "alphabet_model.pt"
            lbls = Path(tmp) / "alphabet_labels.json"
            save_alphabet_checkpoint(model, letters, ckpt, lbls)
            loaded, loaded_letters, cfg = load_alphabet_checkpoint(ckpt, device="cpu")
            self.assertEqual(loaded_letters, letters)
            self.assertEqual(cfg["input_dim"], NUM_HAND_FEATURES)
            with torch.no_grad():
                model.eval()
                np.testing.assert_allclose(model(sample).numpy(), loaded(sample).numpy(), atol=1e-6)

    def test_sentence_builder_debounce_and_pause_reset(self) -> None:
        sb = SentenceBuilder(confidence_threshold=0.8, streak_required=3, pause_reset_frames=2)

        for _ in range(5):
            self.assertIsNone(sb.update("hello", 0.5, True))

        self.assertIsNone(sb.update("hello", 0.9, True))
        self.assertIsNone(sb.update("hello", 0.9, True))
        self.assertEqual(sb.update("hello", 0.9, True), "hello")

        for _ in range(5):
            self.assertIsNone(sb.update("hello", 0.95, True))

        self.assertIsNone(sb.update(None, 0.0, False))
        self.assertIsNone(sb.update(None, 0.0, False))
        self.assertIsNone(sb.update("hello", 0.9, True))
        self.assertIsNone(sb.update("hello", 0.9, True))
        self.assertEqual(sb.update("hello", 0.9, True), "hello")
        self.assertEqual(sb.sentence, "hello hello")

        sb.undo()
        self.assertEqual(sb.sentence, "hello")
        sb.clear()
        self.assertEqual(sb.sentence, "")

    def test_ollama_polisher_prompt_and_async_worker(self) -> None:
        prompt = build_gloss_prompt(["hello", "please", "water"])
        self.assertIn("hello please water", prompt)

        def fake_transport(url: str, payload: dict, timeout: float) -> str:
            self.assertEqual(payload["model"], "llama3.2:3b")
            self.assertEqual(payload["keep_alive"], "10m")
            return '"Hello, could I please have some water?"\nExtra ignored line'

        cleaned = polish_once(["hello", "please", "water"], transport=fake_transport)
        self.assertEqual(cleaned, "Hello, could I please have some water?")

        polisher = OllamaSentencePolisher(model="llama3.2:3b", transport=fake_transport)
        try:
            polisher.request_polish(["hello", "please", "water"])
            deadline = time.monotonic() + 2.0
            english, busy, err = "", True, None
            while time.monotonic() < deadline:
                english, busy, err = polisher.get_state()
                if not busy and english:
                    break
                time.sleep(0.02)
            self.assertIsNone(err)
            self.assertFalse(busy)
            self.assertEqual(english, "Hello, could I please have some water?")
            polisher.clear()
            self.assertEqual(polisher.get_state(), ("", False, None))
        finally:
            polisher.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
