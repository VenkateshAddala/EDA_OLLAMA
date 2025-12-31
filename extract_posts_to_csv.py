"""
extract_posts_to_csv.py

Pure local extractor for Canvas-style discussion .docx files.
No Gemini / no external API calls.

It does:
  - Read all .docx files in INPUT_DIR
  - Infer topic (discussion title) from the first non-empty paragraph
  - For each "Reply from <Name>" block, collect the student's reply text
  - Infer year and assignment type from the filename
  - Write everything to discussions_raw.csv

Columns:
  file, reply_id, topic, student_name, reply_text, year, assignment_type
"""

from pathlib import Path
from docx import Document
import csv

# ---------- CONFIG ----------

# Change this to the folder where your .docx files live
# Example on your local machine:
#   INPUT_DIR = Path("word_docs")
# For the files you uploaded here it is "/mnt/data", but locally set your own path.
INPUT_DIR = Path("./")   # <-- CHANGE THIS

OUTPUT_CSV = Path("discussions_raw.csv")


# ---------- HELPERS ----------

def infer_metadata(path: Path):
    """
    Derive 'year' and 'assignment_type' from filenames like:
      '2023 assignment 1 no images.docx'
      '2024 assignment 2  no images.docx'

    Returns:
      (year: int | None, assignment_type: str)
    """
    # Normalize a bit: remove "no images" noise
    stem = (
        path.stem
        .replace("  no images", "")
        .replace(" no images", "")
        .strip()
    )
    parts = stem.split()

    year = None
    assignment_type = ""

    # If first token looks like a 4-digit year, use it
    if parts and parts[0].isdigit() and len(parts[0]) == 4:
        year = int(parts[0])
        assignment_type = " ".join(parts[1:]).strip()
    else:
        # Fallback: treat the whole stem as assignment_type
        assignment_type = stem

    return year, assignment_type


def infer_topic(paras):
    """
    Determine the discussion topic from the paragraphs before the first reply.
    Accepts headers that start with 'Topic', 'Topic:', 'Discussion Topic:', etc.
    """
    import re

    def _is_noise(text: str) -> bool:
        low = text.lower().strip()
        if not low:
            return True
        if low.startswith("reply from "):
            return True
        if low in {"reply", "replyreply"}:
            return True
        if low.startswith("expand discussion thread"):
            return True
        if "unread" in low and "repl" in low:
            return True
        if re.match(r"^\d+\s+repl", low):
            return True
        return False

    def _strip_prefix(text: str) -> str:
        low = text.lower()
        prefixes = [
            "discussion topic:",
            "discussion topic",
            "topic:",
            "topic",
        ]
        for p in prefixes:
            if low.startswith(p):
                return text[len(p):].lstrip(" :-").strip()
        return text.strip()

    for t in paras:
        if t.startswith("Reply from "):
            break
        if _is_noise(t):
            continue
        return _strip_prefix(t.strip())
    return ""


def parse_canvas_discussion_docx(path: Path):
    """
    Parse a single Canvas discussion .docx export.

    Assumptions (matching your docs):
      - The main topic/title is the first non-empty paragraph.
      - Each reply starts with a line like:
            "Reply from <Student Name>"
      - The actual reply content continues until we hit:
            - another "Reply from ..."
            - "Reply to post from ..."
            - "Manage Discussion by ..."
      - Canvas UI noise lines like "Reply", "ReplyReply",
        "Mark as Unread", and lines ending with "View History"
        should be ignored.

    Returns:
      list[dict] with keys:
        file, reply_id, topic, student_name, reply_text, year, assignment_type
    """
    doc = Document(path)
    paras = [p.text.strip() for p in doc.paragraphs]

    topic = infer_topic(paras)

    year, assignment_type = infer_metadata(path)

    rows = []
    i = 0
    n = len(paras)
    reply_counter = 0

    while i < n:
        text = paras[i]

        # Start of a reply block
        if text.startswith("Reply from "):
            reply_counter += 1
            student_name = text[len("Reply from "):].strip()

            content_lines = []
            j = i + 1

            while j < n:
                t = paras[j]

                # End of this reply when we encounter:
                if t.startswith("Reply from "):
                    break
                if t.startswith("Reply to post from "):
                    break
                if t.startswith("Manage Discussion by "):
                    break

                # Skip obvious Canvas UI noise
                if not t:
                    j += 1
                    continue
                if t.endswith("View History"):
                    j += 1
                    continue
                if t.startswith("Mark as Unread"):
                    j += 1
                    continue
                if t in ("Reply", "ReplyReply"):
                    j += 1
                    continue

                # Otherwise treat as part of the student's reply
                content_lines.append(t)
                j += 1

            reply_text = "\n".join(content_lines).strip()

            rows.append(
                {
                    "file": path.name,
                    "reply_id": reply_counter,
                    "topic": topic,
                    "student_name": student_name,
                    "reply_text": reply_text,
                    "year": year,
                    "assignment_type": assignment_type,
                }
            )

            i = j  # jump to next block
        else:
            i += 1

    return rows


def split_posts_by_assignment_year(input_path: str | Path = OUTPUT_CSV):
    """
    Convenience helper to load discussions_raw.csv and return a dict mapping
    (year, assignment_type) -> DataFrame. Leaves the extraction logic untouched.

    Example key: (2023, "assignment 1")
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required for split_posts_by_assignment_year") from exc

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    df = pd.read_csv(path)

    required_cols = {"year", "assignment_type"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in {path}: {', '.join(sorted(missing))}"
        )

    sort_cols = [c for c in ("file", "reply_id") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)

    grouped = df.groupby(["year", "assignment_type"], dropna=False)
    return {key: subset.reset_index(drop=True) for key, subset in grouped}


# Optional: eagerly materialize splits for importers if the CSV exists.
try:
    _splits = split_posts_by_assignment_year(OUTPUT_CSV)
    df_2023_assignment_1 = _splits.get((2023, "assignment 1"))
    df_2023_assignment_2 = _splits.get((2023, "assignment 2"))
    df_2024_assignment_1 = _splits.get((2024, "assignment 1"))
    df_2024_assignment_2 = _splits.get((2024, "assignment 2"))
except Exception:
    # If the CSV isn't there yet or pandas isn't installed, just skip globals.
    df_2023_assignment_1 = None
    df_2023_assignment_2 = None
    df_2024_assignment_1 = None
    df_2024_assignment_2 = None


# ---------- MAIN ----------

def main():
    all_rows = []

    docx_files = sorted(INPUT_DIR.glob("*.docx"))
    if not docx_files:
        print(f"No .docx files found in {INPUT_DIR.resolve()}")
        return

    for path in docx_files:
        print(f"Parsing {path.name} ...")
        rows = parse_canvas_discussion_docx(path)
        print(f"  -> found {len(rows)} replies")
        all_rows.extend(rows)

    fieldnames = [
        "file",
        "reply_id",
        "topic",
        "student_name",
        "reply_text",
        "year",
        "assignment_type",
    ]

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Wrote {len(all_rows)} rows to {OUTPUT_CSV.resolve()}")

    # Build in-memory splits for immediate downstream use and print them
    splits = split_posts_by_assignment_year(OUTPUT_CSV)
    print("Split DataFrames ready:", ", ".join(f"{k}" for k in splits.keys()))

    globals().update({
        "df_2023_assignment_1": splits.get((2023, "assignment 1")),
        "df_2023_assignment_2": splits.get((2023, "assignment 2")),
        "df_2024_assignment_1": splits.get((2024, "assignment 1")),
        "df_2024_assignment_2": splits.get((2024, "assignment 2")),
    })

    # Print the DataFrames to stdout
    for key, df in splits.items():
        print(f"\n=== {key} ===")
        print(df)


if __name__ == "__main__":
    main()
