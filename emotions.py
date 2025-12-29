# MIT License
#
# Copyright (c) 2025 Michelle Pellon
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Emotion analysis using VAD and GoEmotions transformer models.

Optimized for Apple Silicon (M1/M2/M3/M4) via MPS backend with mixed precision.
"""

import json
import platform
import sys
from dataclasses import dataclass

import duckdb
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

VAD_MODEL = "BenRongey/deberta-v3-base-emobank-vad"
GOEMOTIONS_MODEL = "SamLowe/roberta-base-go_emotions"


@dataclass
class EmotionResult:
    """Emotion analysis result for a single text."""
    valence: float
    arousal: float
    emotions: list[dict]
    word_count: int


def _check_environment():
    """Warn if running under Rosetta (x86_64 emulation on ARM Mac)."""
    if platform.system() == "Darwin" and platform.machine() == "x86_64":
        # On ARM Mac but running x86_64 = Rosetta
        print(
            "Warning: Running under Rosetta (x86_64). "
            "Performance will be significantly degraded.",
            file=sys.stderr,
        )
        print(
            "Reinstall Python for ARM64 to use GPU acceleration.",
            file=sys.stderr,
        )


class EmotionAnalyzer:
    """Analyze text for emotional content using transformer models.

    Uses two models, both accelerated on Apple Silicon via MPS:
    - VAD model for valence (sentiment) and arousal (intensity) on 1-5 scale
    - GoEmotions for classification into 28 emotion categories

    Mixed precision (float16) is used automatically when running on GPU.
    """

    def __init__(self, device: str | None = None):
        _check_environment()
        self.device = device or self._detect_device()
        self._vad_model = None
        self._vad_tokenizer = None
        self._emotions_model = None
        self._emotions_tokenizer = None

    def _detect_device(self) -> str:
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load_models(self):
        """Lazy-load models on first use."""
        if self._vad_model is None:
            print(f"Loading {VAD_MODEL}...")
            self._vad_tokenizer = AutoTokenizer.from_pretrained(VAD_MODEL)
            self._vad_model = AutoModelForSequenceClassification.from_pretrained(
                VAD_MODEL
            )
            if self.device != "cpu":
                self._vad_model = self._vad_model.to(self.device)
            self._vad_model.eval()

        if self._emotions_model is None:
            print(f"Loading {GOEMOTIONS_MODEL}...")
            self._emotions_tokenizer = AutoTokenizer.from_pretrained(GOEMOTIONS_MODEL)
            self._emotions_model = AutoModelForSequenceClassification.from_pretrained(
                GOEMOTIONS_MODEL
            )
            if self.device != "cpu":
                self._emotions_model = self._emotions_model.to(self.device)
            self._emotions_model.eval()

        if self.device != "cpu":
            print(f"Using {self.device.upper()} with mixed precision (float16)")
        else:
            print("Using CPU (no GPU acceleration)")

    def _get_autocast_context(self):
        """Get the appropriate autocast context for mixed precision."""
        if self.device == "mps":
            return torch.autocast(device_type="mps", dtype=torch.float16)
        elif self.device == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            # CPU: no autocast, use nullcontext
            import contextlib
            return contextlib.nullcontext()

    def _analyze_vad(self, texts: list[str]) -> list[tuple[float, float]]:
        """Get (valence, arousal) for each text."""
        inputs = self._vad_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad(), self._get_autocast_context():
            outputs = self._vad_model(**inputs)
            scores = outputs.logits.float().cpu().numpy()

        results = []
        for score in scores:
            valence = max(1.0, min(5.0, float(score[0])))
            arousal = max(1.0, min(5.0, float(score[1])))
            results.append((valence, arousal))

        return results

    def _analyze_emotions(self, texts: list[str]) -> list[list[dict]]:
        """Get top-3 emotions for each text."""
        inputs = self._emotions_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad(), self._get_autocast_context():
            outputs = self._emotions_model(**inputs)
            # Apply softmax to get probabilities
            probs = torch.nn.functional.softmax(outputs.logits.float(), dim=-1)
            probs = probs.cpu().numpy()

        # Get label names from model config
        id2label = self._emotions_model.config.id2label

        processed = []
        for prob in probs:
            # Get indices of top 3 scores
            top_indices = prob.argsort()[-3:][::-1]
            top_3 = [
                {"emotion": id2label[idx], "score": round(float(prob[idx]), 4)}
                for idx in top_indices
            ]
            processed.append(top_3)

        return processed

    def analyze_batch(self, texts: list[str]) -> list[EmotionResult]:
        """Analyze a batch of texts for emotions."""
        if not texts:
            return []

        self._load_models()

        vad = self._analyze_vad(texts)
        emotions = self._analyze_emotions(texts)

        return [
            EmotionResult(
                valence=vad[i][0],
                arousal=vad[i][1],
                emotions=emotions[i],
                word_count=len(text.split()),
            )
            for i, text in enumerate(texts)
        ]

    def analyze_messages(
        self,
        conn: duckdb.DuckDBPyConnection,
        batch_size: int = 32,
        force: bool = False,
    ) -> int:
        """Analyze messages in the database.

        Args:
            conn: DuckDB connection
            batch_size: Messages per batch
            force: Re-analyze all messages

        Returns:
            Number of messages analyzed
        """
        self._ensure_columns(conn)

        if force:
            query = """
                SELECT message_id, message_text FROM messages
                WHERE message_type = 'text' ORDER BY message_id
            """
        else:
            query = """
                SELECT message_id, message_text FROM messages
                WHERE message_type = 'text' AND valence IS NULL
                ORDER BY message_id
            """

        rows = conn.execute(query).fetchall()
        total = len(rows)

        if total == 0:
            print("No messages to analyze.")
            return 0

        print(f"Analyzing {total} messages...")
        self._load_models()

        analyzed = 0
        for i in range(0, total, batch_size):
            batch = rows[i:i + batch_size]
            ids = [row[0] for row in batch]
            texts = [row[1] for row in batch]

            results = self.analyze_batch(texts)

            for msg_id, result in zip(ids, results):
                conn.execute(
                    """
                    UPDATE messages
                    SET valence = ?, arousal = ?, word_count = ?, emotions = ?
                    WHERE message_id = ?
                    """,
                    [
                        result.valence,
                        result.arousal,
                        result.word_count,
                        json.dumps(result.emotions),
                        msg_id,
                    ],
                )

            analyzed += len(batch)
            print(f"  {analyzed}/{total} ({analyzed * 100 // total}%)")

        print(f"Done. Analyzed {analyzed} messages.")
        return analyzed

    def _ensure_columns(self, conn: duckdb.DuckDBPyConnection):
        """Add emotion columns if they don't exist."""
        cols = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'messages'"
        ).fetchall()
        existing = {row[0] for row in cols}

        for col, dtype in [
            ("valence", "FLOAT"),
            ("arousal", "FLOAT"),
            ("word_count", "INTEGER"),
            ("emotions", "JSON"),
        ]:
            if col not in existing:
                conn.execute(f"ALTER TABLE messages ADD COLUMN {col} {dtype}")
