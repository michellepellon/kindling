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
Kindling - Emotion analytics for digital communications.
"""

import click
import duckdb
import json

from pathlib import Path

from emotions import EmotionAnalyzer
from whatsapp import create_database, load_messages, parse_chat_file


__version__ = "0.1.0"


@click.group()
@click.version_option(version=__version__)
def cli():
    """Emotion analytics for digital communications.

    Ingest message exports from various sources and analyze emotional
    patterns using NLP models.

    Currently supports: WhatsApp
    """
    pass


@cli.command()
@click.argument("files", type=click.Path(exists=True), nargs=-1, required=True)
@click.option(
    "-d", "--database",
    type=click.Path(),
    default="kindling.duckdb",
    help="Path to DuckDB database.",
)
@click.option("--json", "output_json", is_flag=True, help="Output results as JSON.")
def ingest(files, database, output_json):
    """Ingest message exports into the database.

    Parses one or more export files and loads messages into DuckDB.

    Example:

        kindling ingest chat.txt
        kindling ingest *.txt --database my.duckdb
    """
    db = create_database(Path(database))
    results = []

    try:
        for filepath in files:
            path = Path(filepath)
            messages = parse_chat_file(path)
            count = load_messages(db, messages)
            results.append({"file": path.name, "messages": count})
            if not output_json:
                click.echo(f"{path.name}: {count} messages")
    finally:
        db.close()

    total = sum(r["messages"] for r in results)

    if output_json:
        click.echo(json.dumps({"files": results, "total": total}, indent=2))
    else:
        click.echo(f"\nTotal: {total} messages -> {database}")


@cli.command()
@click.option(
    "-d", "--database",
    type=click.Path(exists=True),
    default="kindling.duckdb",
    help="Path to DuckDB database.",
)
@click.option(
    "-b", "--batch-size",
    type=int,
    default=32,
    help="Number of messages to process at once.",
)
@click.option("--force", is_flag=True, help="Re-analyze all messages.")
@click.option("--json", "output_json", is_flag=True, help="Output results as JSON.")
def analyze(database, batch_size, force, output_json):
    """Run emotion analysis on ingested messages.

    Processes messages through NLP models to extract valence,
    arousal, and emotion classifications.

    Example:

        kindling analyze
        kindling analyze --batch-size 64 --force
    """
    conn = duckdb.connect(database)

    try:
        analyzer = EmotionAnalyzer()
        count = analyzer.analyze_messages(conn, batch_size=batch_size, force=force)

        if output_json:
            click.echo(json.dumps({"analyzed": count}))
        elif count >= 0:
            click.echo(f"Analyzed {count} messages")
    finally:
        conn.close()


if __name__ == "__main__":
    cli()
