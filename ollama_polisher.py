"""Background Ollama client to rewrite ASL gloss words into natural English."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Callable


DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"


def build_gloss_prompt(words: list[str]) -> str:
    gloss = " ".join(w.strip() for w in words if w.strip())
    return (
        "Convert these detected ASL sign words into one short, natural English sentence. "
        "Keep the exact intended meaning, fix grammar and missing small words only, "
        "and do not add explanations, extra facts, or quotes. Output ONLY the sentence.\n"
        f"ASL signs: {gloss}\n"
        "English:"
    )


def _post_ollama(url: str, payload: dict, timeout: float = 35.0) -> str:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    return str(raw.get("response", "")).strip()


def polish_once(
    words: list[str],
    model: str = DEFAULT_OLLAMA_MODEL,
    url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 35.0,
    transport: Callable[[str, dict, float], str] = _post_ollama,
) -> str:
    """Synchronously rewrite a list of ASL gloss words into natural English."""
    clean_words = [w.strip() for w in words if w.strip()]
    if not clean_words:
        return ""

    payload = {
        "model": model,
        "prompt": build_gloss_prompt(clean_words),
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.2,
            "num_predict": 48,
        },
    }
    text = transport(url, payload, timeout).strip()
    # Keep first non-empty line and strip surrounding quotes if the model added any.
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first_line.strip('"\' ')


class OllamaSentencePolisher:
    """Non-blocking worker that polishes ASL glosses without stalling OpenCV FPS."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 35.0,
        transport: Callable[[str, dict, float], str] = _post_ollama,
        warmup: bool = False,
    ) -> None:
        self.model = model
        self.url = url
        self.timeout = timeout
        self._transport = transport
        self._warmup = warmup

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending_words: list[str] | None = None
        self._last_key: tuple[str, ...] = ()
        self._polished: str = ""
        self._busy: bool = False
        self._error: str | None = None

        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def request_polish(self, words: list[str], force: bool = False) -> None:
        """Queue a non-blocking rewrite if the word list changed (or force=True)."""
        clean = [w.strip() for w in words if w.strip()]
        key = tuple(clean)
        if not clean:
            self.clear()
            return

        with self._lock:
            if not force and key == self._last_key:
                return
            self._pending_words = clean
            self._last_key = key
            self._busy = True
            self._error = None
        self._event.set()

    def get_state(self) -> tuple[str, bool, str | None]:
        """Return (latest_english_sentence, is_busy, last_error)."""
        with self._lock:
            return self._polished, self._busy, self._error

    def clear(self) -> None:
        with self._lock:
            self._pending_words = None
            self._last_key = ()
            self._polished = ""
            self._busy = False
            self._error = None

    def stop(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.5)

    def _worker_loop(self) -> None:
        if self._warmup:
            try:
                self._transport(
                    self.url,
                    {"model": self.model, "prompt": "", "stream": False, "keep_alive": "10m"},
                    self.timeout,
                )
            except Exception:
                pass

        while not self._stop:
            self._event.wait(timeout=0.5)
            self._event.clear()
            if self._stop:
                break

            with self._lock:
                words = self._pending_words
                self._pending_words = None
                req_key = tuple(words) if words else ()

            if not words:
                continue

            try:
                result = polish_once(
                    words,
                    model=self.model,
                    url=self.url,
                    timeout=self.timeout,
                    transport=self._transport,
                )
                err = None
            except urllib.error.URLError as exc:
                result = ""
                err = f"Ollama offline ({exc.reason})"
            except Exception as exc:
                result = ""
                err = f"Ollama error: {exc}"

            with self._lock:
                # Only apply if no newer clear/request overwrote it while running.
                if self._last_key == req_key:
                    if result:
                        self._polished = result
                    self._error = err
                    if self._pending_words is None:
                        self._busy = False
                elif self._pending_words is None:
                    self._busy = False
