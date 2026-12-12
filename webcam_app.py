"""Live Windows webcam ASL word & optional A-Z fingerspelling translator.

Works with:
- v1/v2 word checkpoints (`sign_model.pt`, 144 or 192 features)
- Optional A-Z alphabet checkpoint (`alphabet_model.pt`, 63 pixel-normalized features)

Run from aslTEST/:
    .\\.venv\\Scripts\\python.exe webcam_app.py

Controls:
    Tab            Toggle WORDS <-> SPELL (A-Z) mode (when alphabet_model.pt is present)
    Space / Enter  Commit spelled word (in SPELL mode) or rewrite via Ollama (in WORDS mode)
    M              Toggle mirror before MediaPipe
    S              Manually swap Left/Right hand slots
    C              Clear sentence
    Backspace      Remove last letter (in SPELL mode) or last word
    Q / Esc        Quit
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import time
import urllib.request

import cv2
import numpy as np
import torch

from asl_features import (
    DEFAULT_SEQ_LEN,
    NUM_FEATURES,
    assign_hands_by_pose_wrist,
    landmarks_list_to_array,
    normalize_single_hand,
    resample_sequence,
)
from asl_model import load_alphabet_checkpoint, load_checkpoint
from ollama_polisher import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL, OllamaSentencePolisher
from sentence_builder import SentenceBuilder

HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
FACE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def ensure_task_bundle(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading MediaPipe bundle: {dest.name} ...")
        urllib.request.urlretrieve(url, dest)
    return dest


class LandmarkExtractor:
    """MediaPipe Tasks VIDEO-mode tracker with legacy mp.solutions fallback."""

    def __init__(self, cache_dir: Path, include_face: bool = True, face_stride: int = 3) -> None:
        import mediapipe as mp

        self.include_face = include_face
        self.face_stride = max(1, int(face_stride))
        self._frame_count = 0
        self._last_ts_ms = 0
        self._cached_face = None
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic")

        if self._use_solutions:
            self._holistic = mp.solutions.holistic.Holistic(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._hand_detector = None
            self._pose_detector = None
            self._face_detector = None
            print("Using MediaPipe legacy Holistic API.")
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            hand_path = ensure_task_bundle(HAND_TASK_URL, cache_dir / "hand_landmarker.task")
            pose_path = ensure_task_bundle(POSE_TASK_URL, cache_dir / "pose_landmarker_lite.task")

            self._mp = mp
            self._hand_detector = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(hand_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
            self._pose_detector = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
            if include_face:
                face_path = ensure_task_bundle(FACE_TASK_URL, cache_dir / "face_landmarker.task")
                self._face_detector = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_faces=1,
                        min_face_detection_confidence=0.5,
                        min_face_presence_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                )
            else:
                self._face_detector = None
            self._holistic = None
            mode = f"Hand + Pose + Face(every {self.face_stride}f)" if include_face else "Hand + Pose"
            print(f"Using MediaPipe Tasks VIDEO mode ({mode}).")

    def _next_timestamp_ms(self) -> int:
        now_ms = int(time.perf_counter() * 1000)
        if now_ms <= self._last_ts_ms:
            now_ms = self._last_ts_ms + 1
        self._last_ts_ms = now_ms
        return now_ms

    def reset_tracking_cache(self) -> None:
        self._cached_face = None

    def process_rgb(
        self,
        rgb_frame: np.ndarray,
        swap_hands: bool = False,
        wrist_match: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, bool, str]:
        """Extract word features (192 or 144), optional single-hand (63,), visibility, and L/R tag."""
        left_hand = None
        right_hand = None
        pose = None
        face = None
        primary_hand = None

        if self._use_solutions:
            res = self._holistic.process(rgb_frame)
            if res.left_hand_landmarks:
                left_hand = res.left_hand_landmarks.landmark
            if res.right_hand_landmarks:
                right_hand = res.right_hand_landmarks.landmark
            if res.pose_landmarks:
                pose = res.pose_landmarks.landmark
            if self.include_face and res.face_landmarks:
                face = res.face_landmarks.landmark
            if swap_hands:
                left_hand, right_hand = right_hand, left_hand
            primary_hand = right_hand or left_hand
        else:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
            ts_ms = self._next_timestamp_ms()

            hand_res = self._hand_detector.detect_for_video(mp_image, ts_ms)
            pose_res = self._pose_detector.detect_for_video(mp_image, ts_ms)

            if self._face_detector is not None:
                if (self._frame_count % self.face_stride == 0) or (self._cached_face is None):
                    face_res = self._face_detector.detect_for_video(mp_image, ts_ms)
                    self._cached_face = face_res.face_landmarks[0] if face_res.face_landmarks else None
                face = self._cached_face
            self._frame_count += 1

            if pose_res.pose_landmarks:
                pose = pose_res.pose_landmarks[0]

            if hand_res.hand_landmarks:
                primary_hand = hand_res.hand_landmarks[0]
                if wrist_match and pose is not None and len(pose) > 16:
                    left_hand, right_hand = assign_hands_by_pose_wrist(hand_res.hand_landmarks, pose)
                    if swap_hands:
                        left_hand, right_hand = right_hand, left_hand
                elif hand_res.handedness:
                    for lms, cats in zip(hand_res.hand_landmarks, hand_res.handedness):
                        side = cats[0].category_name.lower() if cats else ""
                        if swap_hands and side in ("left", "right"):
                            side = "right" if side == "left" else "left"
                        if side == "left" and left_hand is None:
                            left_hand = lms
                        elif side == "right" and right_hand is None:
                            right_hand = lms

        hands_visible = (left_hand is not None) or (right_hand is not None)
        hand_tag = "+".join(
            tag for tag, present in (("L", left_hand is not None), ("R", right_hand is not None)) if present
        ) or "-"
        word_features = landmarks_list_to_array(
            left_hand=left_hand,
            right_hand=right_hand,
            pose=pose,
            face=face,
            include_face=self.include_face,
        )
        hand_for_alpha = right_hand or left_hand or primary_hand
        alpha_features = (
            normalize_single_hand(hand_for_alpha, width=float(rgb_frame.shape[1]), height=float(rgb_frame.shape[0]))
            if hand_for_alpha is not None
            else None
        )
        return word_features, alpha_features, hands_visible, hand_tag

    def close(self) -> None:
        if self._holistic is not None:
            self._holistic.close()
        if self._hand_detector is not None:
            self._hand_detector.close()
        if self._pose_detector is not None:
            self._pose_detector.close()
        if self._face_detector is not None:
            self._face_detector.close()


def center_portrait_crop(frame: np.ndarray, aspect_ratio: float = 0.75) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Center-crop a 3:4 portrait box so webcam framing matches GISLR phone data."""
    h, w = frame.shape[:2]
    crop_w = min(w, int(round(h * aspect_ratio)))
    x0 = max(0, (w - crop_w) // 2)
    x1 = x0 + crop_w
    return frame[:, x0:x1], (x0, 0, x1, h)


def main() -> None:
    model_dir = Path(__file__).resolve().parent / "model"
    parser = argparse.ArgumentParser(description="Live ASL webcam sentence interpreter")
    parser.add_argument("--model", default=str(model_dir / "sign_model.pt"), help="Path to word .pt checkpoint")
    parser.add_argument("--alphabet-model", default=str(model_dir / "alphabet_model.pt"), help="Optional A-Z .pt checkpoint")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--threshold", type=float, default=0.72, help="Word confidence threshold")
    parser.add_argument("--min-margin", type=float, default=0.12, help="Minimum top1 - top2 confidence margin")
    parser.add_argument("--streak", type=int, default=4, help="Consecutive frames needed to commit a word")
    parser.add_argument("--window-frames", type=int, default=16, help="Live capture frames resampled to model seq_len")
    parser.add_argument("--smooth", type=int, default=3, help="Number of recent probability frames to average")
    parser.add_argument("--face-stride", type=int, default=3, help="Run face landmark detection every N frames")
    parser.add_argument("--alpha-threshold", type=float, default=0.80, help="Alphabet confidence threshold")
    parser.add_argument("--alpha-streak", type=int, default=8, help="Consecutive frames to commit a letter")
    parser.add_argument("--no-mirror", action="store_true", help="Feed unflipped frame to MediaPipe")
    parser.add_argument("--swap-hands", action="store_true", help="Manually swap L/R hand slots")
    parser.add_argument("--wrist-match", action="store_true", help="Assign L/R hands by closest pose wrist")
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL, help="Local Ollama model name")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Local Ollama generate endpoint")
    parser.add_argument("--auto-polish-delay", type=float, default=1.5, help="Seconds after hands drop to auto-rewrite")
    parser.add_argument("--no-ollama", action="store_true", help="Disable Ollama English rewriting")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Train on Kaggle first (train_asl_kaggle.ipynb) and place sign_model.pt in aslTEST/model/."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels, cfg = load_checkpoint(model_path, device=device)
    seq_len = int(cfg.get("seq_len", DEFAULT_SEQ_LEN))
    input_dim = int(cfg.get("input_dim", NUM_FEATURES))
    include_face = input_dim == NUM_FEATURES

    alpha_path = Path(args.alphabet_model)
    alpha_model, alpha_labels = (None, [])
    if alpha_path.exists():
        alpha_model, alpha_labels, _ = load_alphabet_checkpoint(alpha_path, device=device)
        print(f"Loaded optional A-Z alphabet model ({len(alpha_labels)} letters). Press Tab to toggle SPELL mode.")

    extractor = LandmarkExtractor(
        cache_dir=model_path.parent / "mediapipe_tasks",
        include_face=include_face,
        face_stride=args.face_stride,
    )
    builder = SentenceBuilder(confidence_threshold=args.threshold, streak_required=args.streak)
    letter_builder = SentenceBuilder(
        confidence_threshold=args.alpha_threshold,
        streak_required=args.alpha_streak,
        pause_reset_frames=8,
        max_words=24,
    )
    polisher = (
        None
        if args.no_ollama
        else OllamaSentencePolisher(model=args.ollama_model, url=args.ollama_url, warmup=True)
    )
    window_len = max(8, min(args.window_frames, seq_len))
    buffer: deque[np.ndarray] = deque(maxlen=window_len)
    prob_history: deque[np.ndarray] = deque(maxlen=max(1, args.smooth))
    mirror_input = not args.no_mirror
    manual_swap = bool(args.swap_hands)
    spell_mode = False

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        extractor.close()
        if polisher is not None:
            polisher.stop()
        raise RuntimeError(f"Could not open webcam index {args.camera}.")

    hands_last_seen = time.monotonic()
    prev_tick = time.perf_counter()
    fps_ema = 0.0

    print(f"Loaded {len(labels)} signs (input_dim={input_dim}, include_face={include_face}).")
    if polisher is not None:
        print(f"Ollama English polish enabled using '{args.ollama_model}'.")

    def commit_spelled_word() -> None:
        if letter_builder.words:
            spelled = "".join(letter_builder.words)
            builder.words.append(spelled)
            letter_builder.clear()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now_tick = time.perf_counter()
            dt = max(1e-4, now_tick - prev_tick)
            prev_tick = now_tick
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            # On mirrored selfie frames, HandLandmarker reports inverted L/R on Windows webcams;
            # flipping L<->R when mirror_input=True keeps physical right hand -> [R] and left -> [L].
            proc_frame = cv2.flip(frame, 1) if mirror_input else frame.copy()
            effective_swap = mirror_input ^ manual_swap
            crop_bgr, (x0, y0, x1, y1) = center_portrait_crop(proc_frame)
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            feat, alpha_feat, hands_visible, hand_tag = extractor.process_rgb(
                crop_rgb,
                swap_hands=effective_swap,
                wrist_match=args.wrist_match,
            )

            if hands_visible:
                hands_last_seen = time.monotonic()
                if not spell_mode:
                    buffer.append(feat)
            else:
                prob_history.clear()
                if len(buffer) > 0:
                    buffer.popleft()

            top2_text = ""
            if spell_mode and alpha_model is not None:
                pred_letter = None
                pred_conf = 0.0
                if alpha_feat is not None:
                    a_tensor = torch.from_numpy(alpha_feat).unsqueeze(0).to(device)
                    with torch.no_grad():
                        probs = torch.softmax(alpha_model(a_tensor), dim=-1)[0].cpu().numpy()
                    top_idxs = np.argsort(probs)[::-1][:2]
                    pred_letter = alpha_labels[int(top_idxs[0])]
                    pred_conf = float(probs[int(top_idxs[0])])
                    top2_text = " | ".join(
                        f"{alpha_labels[int(i)]} {float(probs[int(i)]):.0%}" for i in top_idxs
                    )
                letter_builder.update(pred_letter, pred_conf, hands_visible)
            else:
                pred_label = None
                pred_conf = 0.0
                if hands_visible and len(buffer) == window_len:
                    resampled = resample_sequence(np.stack(buffer, axis=0), target_len=seq_len)
                    seq_tensor = torch.from_numpy(resampled).unsqueeze(0).to(device)
                    with torch.no_grad():
                        probs = torch.softmax(model(seq_tensor), dim=-1)[0].cpu().numpy()
                    prob_history.append(probs)
                    avg_probs = np.mean(prob_history, axis=0)
                    top_idxs = np.argsort(avg_probs)[::-1][: min(2, len(labels))]
                    p1 = float(avg_probs[int(top_idxs[0])])
                    p2 = float(avg_probs[int(top_idxs[1])]) if len(top_idxs) > 1 else 0.0
                    top2_text = " | ".join(
                        f"{labels[int(i)]} {float(avg_probs[int(i)]):.0%}" for i in top_idxs
                    )
                    if (p1 - p2) >= args.min_margin:
                        pred_label = labels[int(top_idxs[0])]
                        pred_conf = p1
                builder.update(pred_label, pred_conf, hands_visible)

            if (
                polisher is not None
                and builder.words
                and not hands_visible
                and not spell_mode
                and (time.monotonic() - hands_last_seen) >= args.auto_polish_delay
            ):
                polisher.request_polish(builder.words)

            display = proc_frame if mirror_input else cv2.flip(proc_frame, 1)
            cv2.rectangle(
                display,
                (x0, y0),
                (x1 - 1, y1 - 1),
                (80, 220, 120) if hands_visible else (120, 120, 120),
                2,
            )

            h, w = display.shape[:2]
            banner_h = 128 if polisher is not None else 92
            cv2.rectangle(display, (0, 0), (w, banner_h), (20, 20, 25), -1)

            mode_tag = "SPELL" if spell_mode else "WORDS"
            status_text = (
                f"[{mode_tag}] {top2_text} [{hand_tag}]"
                if top2_text
                else (
                    f"[{mode_tag}] Hands [{hand_tag}] - buffering ({len(buffer)}/{window_len})..."
                    if hands_visible
                    else f"[{mode_tag}] Show hands inside box to sign"
                )
            )
            cv2.putText(display, status_text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (130, 240, 170), 2)
            cv2.putText(
                display,
                f"FPS: {fps_ema:4.1f}",
                (w - 135, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (235, 220, 120),
                2,
            )
            spelled_preview = f" + [{''.join(letter_builder.words)}]" if letter_builder.words else ""
            cv2.putText(
                display,
                f"Signs:   {(builder.sentence or '(waiting...)')}{spelled_preview}",
                (16, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.74,
                (255, 255, 255),
                2,
            )

            if polisher is not None:
                english, busy, err = polisher.get_state()
                if busy:
                    eng_line = "English: (rewriting with Ollama...)"
                    eng_color = (160, 210, 255)
                elif err and not english:
                    eng_line = f"English: {err}"
                    eng_color = (140, 160, 220)
                else:
                    eng_line = f"English: {english or '(pause 1.5s or press Space)'}"
                    eng_color = (120, 235, 255) if english else (180, 180, 185)
                cv2.putText(display, eng_line, (16, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.70, eng_color, 2)

            tab_hint = "Tab:Mode | " if alpha_model is not None else ""
            cv2.putText(
                display,
                f"{tab_hint}Space:Commit/Rewrite | M:Mirror({'ON' if mirror_input else 'OFF'}) | S:SwapLR({'ON' if manual_swap else 'OFF'}) | C:Clear | Q:Quit",
                (12, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (200, 200, 200),
                1,
            )

            cv2.imshow("ASL Sentence Interpreter", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == 9 and alpha_model is not None:  # Tab
                if spell_mode:
                    commit_spelled_word()
                spell_mode = not spell_mode
                buffer.clear()
                prob_history.clear()
            elif key in (ord("m"), ord("M")):
                mirror_input = not mirror_input
                buffer.clear()
                prob_history.clear()
                extractor.reset_tracking_cache()
            elif key in (ord("s"), ord("S")):
                manual_swap = not manual_swap
                buffer.clear()
                prob_history.clear()
            elif key in (ord("c"), ord("C")):
                builder.clear()
                letter_builder.clear()
                buffer.clear()
                prob_history.clear()
                if polisher is not None:
                    polisher.clear()
            elif key == 8:  # Backspace
                if spell_mode and letter_builder.words:
                    letter_builder.undo()
                else:
                    builder.undo()
                    if polisher is not None:
                        if builder.words:
                            polisher.request_polish(builder.words, force=True)
                        else:
                            polisher.clear()
            elif key in (13, 32):  # Enter or Space
                if spell_mode and letter_builder.words:
                    commit_spelled_word()
                if polisher is not None and builder.words:
                    polisher.request_polish(builder.words, force=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()
        if polisher is not None:
            polisher.stop()


if __name__ == "__main__":
    main()
