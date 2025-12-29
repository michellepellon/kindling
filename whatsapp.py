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
Parser for WhatsApp chat exports.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import duckdb

# Message header: [M/DD/YY, H:MM:SS AM/PM] Sender: text
MESSAGE_RE = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2}),\s+(\d{1,2}:\d{2}:\d{2}\s+[AP]M)\]\s+([^:]+):\s*(.*)$"
)

MEDIA_PATTERNS = {
    "image": re.compile(r"image omitted", re.I),
    "video": re.compile(r"video omitted", re.I),
    "audio": re.compile(r"audio omitted", re.I),
    "document": re.compile(r"document omitted", re.I),
    "sticker": re.compile(r"sticker omitted", re.I),
    "gif": re.compile(r"GIF omitted", re.I),
    "video_call": re.compile(r"Video call", re.I),
    "voice_call": re.compile(r"Voice call", re.I),
    "missed_call": re.compile(r"Missed .* call", re.I),
}

EDITED_RE = re.compile(r"<This message was edited>", re.I)


@dataclass
class Message:
    """A parsed message from a chat export."""
    timestamp: datetime
    sender: str
    text: str
    message_type: str
    is_edited: bool
    source: str


def detect_type(text: str) -> str:
    """Detect message type from content."""
    clean = text.replace("\u200e", "").strip()
    for msg_type, pattern in MEDIA_PATTERNS.items():
        if pattern.search(clean):
            return msg_type
    return "text"


def parse_chat_file(filepath: Path, source: str | None = None) -> list[Message]:
    """Parse a WhatsApp chat export file.

    Args:
        filepath: Path to the .txt export file
        source: Optional source identifier (defaults to filename)

    Returns:
        List of parsed Message objects
    """
    source = source or filepath.stem
    messages = []
    current = None

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            match = MESSAGE_RE.match(line)

            if match:
                if current:
                    messages.append(_build_message(current, source))

                date_str, time_str, sender, text = match.groups()
                current = {
                    "timestamp": datetime.strptime(
                        f"{date_str} {time_str}", "%m/%d/%y %I:%M:%S %p"
                    ),
                    "sender": sender.strip(),
                    "lines": [text],
                }
            elif current:
                current["lines"].append(line.rstrip("\n"))

        if current:
            messages.append(_build_message(current, source))

    return messages


def _build_message(data: dict, source: str) -> Message:
    """Build a Message from accumulated line data."""
    text = "\n".join(data["lines"])
    return Message(
        timestamp=data["timestamp"],
        sender=data["sender"],
        text=text,
        message_type=detect_type(text),
        is_edited=bool(EDITED_RE.search(text)),
        source=source,
    )


def create_database(db_path: Path) -> duckdb.DuckDBPyConnection:
    """Create or open the kindling database."""
    conn = duckdb.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            message_id INTEGER PRIMARY KEY,
            timestamp TIMESTAMP,
            sender VARCHAR,
            message_text VARCHAR,
            message_type VARCHAR,
            is_edited BOOLEAN,
            chat_source VARCHAR
        )
    """)
    return conn


def load_messages(conn: duckdb.DuckDBPyConnection, messages: list[Message]) -> int:
    """Load messages into the database. Returns number inserted."""
    if not messages:
        return 0

    result = conn.execute(
        "SELECT COALESCE(MAX(message_id), 0) FROM messages"
    ).fetchone()
    next_id = (result[0] if result else 0) + 1

    rows = [
        (
            next_id + i,
            m.timestamp,
            m.sender,
            m.text,
            m.message_type,
            m.is_edited,
            m.source,
        )
        for i, m in enumerate(messages)
    ]

    conn.executemany(
        """
        INSERT INTO messages (
            message_id, timestamp, sender, message_text,
            message_type, is_edited, chat_source
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )

    return len(rows)
