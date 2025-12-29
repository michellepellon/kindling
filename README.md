# Kindling

Emotion analytics for digital communications.

This tool ingests message exports from various sources, analyzes emotional 
patterns using transformer-based NLP models, and generates visualizations 
of sentiment over time.

## Installation

```bash
pip install -e .
```

Requires Python 3.13+.

## Quick Start

```bash
# Ingest a sample WhatsApp chat export
kindling ingest sample_chat.txt

# Run emotion analysis
kindling analyze
```

## Supported Sources

- **WhatsApp** - Chat export (.txt)
- More coming soon (Email, Microsoft Teams, Slack, and more)

## How It Works

Kindling uses two transformer models for emotion analysis:

| Model | Purpose | Output |
|-------|---------|--------|
| [DeBERTa-v3 VAD](https://huggingface.co/BenRongey/deberta-v3-base-emobank-vad) | Valence & Arousal | 1-5 scale for sentiment (valence) and intensity (arousal) |
| [RoBERTa GoEmotions](https://huggingface.co/SamLowe/roberta-base-go_emotions) | Emotion Classification | Top 3 emotions from 28 categories |

Both models run on GPU (CUDA or Apple Silicon MPS) with mixed precision (float16) for faster inference.

## Database Schema

Messages are stored in DuckDB with the following schema:

```sql
CREATE TABLE messages (
    message_id INTEGER PRIMARY KEY,
    timestamp TIMESTAMP,
    sender VARCHAR,
    message_text VARCHAR,
    message_type VARCHAR,  -- 'text', 'image', 'video', etc.
    is_edited BOOLEAN,
    chat_source VARCHAR,
    -- Added by analyze:
    valence FLOAT,         -- 1-5 sentiment scale
    arousal FLOAT,         -- 1-5 intensity scale
    word_count INTEGER,
    emotions JSON          -- Top 3 emotions with scores
)
```

Query the database directly:

```bash
duckdb kindling.duckdb "SELECT sender, AVG(valence) FROM messages GROUP BY sender"
```

## Performance

Optimized for Apple Silicon (M1/M2/M3/M4):

- Both models run on MPS (Metal Performance Shaders)
- Mixed precision inference with `torch.autocast`
- Batch processing for throughput
- Lazy model loading

Typical performance on M4: ~500-1000 messages/minute depending on message length.

## License

MIT
