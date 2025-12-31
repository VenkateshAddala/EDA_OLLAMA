"""
analyze_posts_by_year_assignment_multistage.py

Pipeline:

1. Load full discussion posts CSV (e.g., discussions_raw.csv).
2. Split into subdatasets grouped by (year, assignment_type).
3. For each subdataset:
   - Add an internal _row_id for merging.
   - Run multiple "stages" of LLM analysis.
     Each stage asks ONLY for 2-3 columns.
   - Each stage is processed with a ThreadPoolExecutor (default 5 threads).
   - Intermediate results from each stage are merged on _row_id.
4. Concatenate all enriched subdatasets into one combined DataFrame.

Labels (final columns we want to infer):

    destination_or_context
    tools_used
    tool_selection_context
    ai_integration_depth
    reasoning_pattern
    critical_thinking_level
    skill_level_category
    creativity_score
    attitude_toward_ai
    tone_sentiment
    emotional_valence
    perception_of_ai_impact
    adaptability_to_evolving_tech
    perceived_opportunities
    perceived_challenges
    ai_application_domain
    advanced_ai_usage
    domain_alignment_score
    ai_skill_assessment
    communication_clarity
    dominant_theme
    products_tools_mentioned

Each LLM call only handles a small subset (2-3) of these.

Requirements:
    pip install pandas requests tqdm
    + a local LLM endpoint (default: Ollama at http://localhost:11434)

Example:
    python analyze_posts_by_year_assignment_multistage.py \
        --input discussions_raw.csv \
        --output discussions_enriched_all.csv \
        --model-name "llama3.2:3b" \
        --max-workers 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import requests
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Group the target fields so each LLM call only handles 2–3 labels
GROUP_SPECS: List[Dict[str, Any]] = [
    {
        "name": "context",
        "fields": ["destination_or_context", "ai_application_domain"],
        "description": """
- destination_or_context: Short phrase describing the main context or goal
  of the student's post (e.g., "using AI to summarize articles",
  "applying AI to hotel reviews").

- ai_application_domain: Short phrase for the primary domain
  (e.g., "hospitality", "education", "marketing", "software development", "healthcare").
  Use "general" if no specific domain is obvious.
""",
    },
    {
        "name": "tools",
        "fields": ["tools_used", "tool_selection_context", "products_tools_mentioned"],
        "description": """
- tools_used: Comma-separated list of AI tools or platforms the student uses or clearly
  implies using (e.g., "ChatGPT, Google Docs"). Use null if no tools are mentioned.

- tool_selection_context: 1–2 sentences explaining WHY they use those tools
  or how they fit into their workflow, if this is described.

- products_tools_mentioned: Comma-separated list of any concrete products, platforms,
  or tools referenced (including non-AI tools). null if none.
""",
    },
    {
        "name": "reasoning",
        "fields": ["ai_integration_depth", "reasoning_pattern", "critical_thinking_level"],
        "description": """
- ai_integration_depth: One of "none", "basic", "moderate", "deep" indicating
  how deeply AI is integrated into their described activity.

- reasoning_pattern: One of "descriptive", "analytical", "comparative",
  "reflective", "narrative", "procedural" (pick the dominant style).

- critical_thinking_level: "low", "medium", or "high" based on how much
  they question, compare, or evaluate ideas.
""",
    },
    {
        "name": "skills",
        "fields": ["skill_level_category", "ai_skill_assessment", "domain_alignment_score"],
        "description": """
- skill_level_category: One of "beginner", "intermediate", or "advanced"
  for general technical/AI skill.

- ai_skill_assessment: One of "novice", "developing", "competent",
  "proficient", "expert" for more fine-grained AI skill.

- domain_alignment_score: Integer 1–5 indicating how well their described AI use
  fits the domain or problem they are discussing.
""",
    },
    {
        "name": "creativity_attitude_tone",
        "fields": ["creativity_score", "attitude_toward_ai", "tone_sentiment"],
        "description": """
- creativity_score: Integer 1–5 where 1 = very conventional and 5 = highly creative
  use of AI or ideas.

- attitude_toward_ai: One of "negative", "mixed", "neutral", "positive", "enthusiastic"
  based on their expressed attitude toward AI.

- tone_sentiment: One of "negative", "neutral", "positive" summarizing the tone of the post.
""",
    },
    {
        "name": "affect_impact",
        "fields": ["emotional_valence", "perception_of_ai_impact"],
        "description": """
- emotional_valence: One of "negative", "slightly_negative", "neutral",
  "slightly_positive", "positive".

- perception_of_ai_impact: Short phrase summarizing how they think AI will affect
  work, learning, or society.
""",
    },
    {
        "name": "adaptability_opportunities_challenges",
        "fields": [
            "adaptability_to_evolving_tech",
            "perceived_opportunities",
            "perceived_challenges",
        ],
        "description": """
- adaptability_to_evolving_tech: "low", "medium", or "high" indicating how open and ready
  they seem to adapt to new technologies.

- perceived_opportunities: Short phrase or semicolon-separated list of the opportunities
  they see in AI.

- perceived_challenges: Short phrase or semicolon-separated list of the risks or challenges
  they see in AI.
""",
    },
    {
        "name": "communication_theme_advanced",
        "fields": [
            "communication_clarity",
            "dominant_theme",
            "advanced_ai_usage",
        ],
        "description": """
- communication_clarity: "low", "medium", or "high", based on how clearly the student
  expresses ideas.

- dominant_theme: Short phrase capturing the main theme of the post
  (e.g., "ethical concerns", "productivity gains", "learning with AI").

- advanced_ai_usage: true if they describe advanced or sophisticated AI usage
  (e.g., fine-tuning models, prompt engineering strategies, automation pipelines,
  coding agents); otherwise false.
""",
    },
]

DEFAULT_INPUT = "discussions_raw.csv"
DEFAULT_OUTPUT = "discussions_enriched_all.csv"
DEFAULT_MODEL_NAME = "gpt-oss"       # adjust to your local model
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MAX_WORKERS = 5

# Truncate long posts to keep prompts small
MAX_TEXT_CHARS = 5000


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _truncate(text: Any, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Truncate long text to avoid huge prompts."""
    s = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "... [TRUNCATED]"


# ---------------------------------------------------------------------------
# Local model / Ollama call with retries
# ---------------------------------------------------------------------------

def call_local_model(
    prompt: str,
    model: str = DEFAULT_MODEL_NAME,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout_sec: int = 1000,
    max_retries: int = 3,
) -> str:
    """
    Call a local model endpoint and return its raw text response.

    Default assumes Ollama:
        POST {base_url}/api/generate
        JSON: {"model": model, "prompt": prompt, "stream": false, "options": {...}}

    - num_predict is limited to keep outputs short.
    - Retries on timeouts / connection errors with exponential backoff.
    """
    url = f"{base_url.rstrip('/')}/api/generate"

    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 512,   # reduce if needed for speed (e.g., 256)
            "temperature": 0.2,
        },
    }

    backoff = 5  # seconds
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")
        except (requests.exceptions.Timeout,
                requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectionError) as e:
            if attempt == max_retries - 1:
                # give up on last attempt
                raise
            print(
                f"[WARN] Model call failed (attempt {attempt+1}/{max_retries}): {e}. "
                f"Retrying in {backoff} seconds..."
            )
            time.sleep(backoff)
            backoff *= 2


def parse_json_from_response(text: str, expected_keys: List[str]) -> Dict[str, Any]:
    """
    Extract and parse a JSON object from the model's response.

    - We slice between the first '{' and last '}'.
    - If parsing fails, we return a dict with all keys set to None.
    """
    fallback = {k: None for k in expected_keys}

    if not text:
        return fallback

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return fallback

    snippet = text[start : end + 1]

    try:
        data = json.loads(snippet)
    except Exception:
        return fallback

    if not isinstance(data, dict):
        return fallback

    out: Dict[str, Any] = {}
    for k in expected_keys:
        out[k] = data.get(k, None)
    return out


# ---------------------------------------------------------------------------
# Prompt construction for each group
# ---------------------------------------------------------------------------

GENERAL_INSTRUCTIONS = """
You are an educational researcher analyzing university student discussion posts
about AI, technology, and related topics. For each post, infer a SMALL set of
labels based only on the post text and its metadata.

If a label truly cannot be inferred, set it to null rather than guessing wildly.
"""

def build_prompt_for_row_group(
    row: pd.Series,
    text_columns: List[str],
    fields: List[str],
    group_description: str,
) -> str:
    """
    Build the prompt for a single row and a specific group of labels.
    Each group only asks for 2–3 fields to keep the task small.
    """
    blocks: List[str] = []
    for col in text_columns:
        if col in row:
            value = _truncate(row[col])
            if value:
                blocks.append(f"{col}: {value}")
    text_content = "\n".join(blocks) if blocks else ""

    topic = row.get("topic", "")
    year = row.get("year", "")
    assignment_type = row.get("assignment_type", "")

    topic = "" if pd.isna(topic) else str(topic)
    year = "" if pd.isna(year) else str(year)
    assignment_type = "" if pd.isna(assignment_type) else str(assignment_type)

    field_list_inline = ", ".join(fields)
    field_list_json = ", ".join(f'"{f}"' for f in fields)

    prompt = f"""{GENERAL_INSTRUCTIONS}

For THIS task, you only need to infer the following fields:
{field_list_inline}

Guidelines:
{group_description}

[METADATA]
year: {year}
assignment_type: {assignment_type}
topic: {topic}

[STUDENT_POST]
{text_content}

Output:
- A SINGLE JSON object with EXACTLY these keys: {field_list_json}
- No extra keys, no explanations, no backticks.
- Use null for any value you truly cannot infer.
"""
    return prompt


# ---------------------------------------------------------------------------
# Multithreaded group analysis
# ---------------------------------------------------------------------------

def analyze_row_group_worker(
    idx_and_row: Tuple[int, pd.Series],
    model_name: str,
    base_url: str,
    text_columns: List[str],
    fields: List[str],
    description: str,
) -> Dict[str, Any]:
    """
    Worker for a SINGLE group of fields on a SINGLE row.
    Returns a dict with _row_id + group fields.
    """
    _, row = idx_and_row
    row_id = row["_row_id"]

    prompt = build_prompt_for_row_group(
        row=row,
        text_columns=text_columns,
        fields=fields,
        group_description=description,
    )

    try:
        raw_response = call_local_model(
            prompt,
            model=model_name,
            base_url=base_url,
        )
        labels = parse_json_from_response(raw_response, expected_keys=fields)
    except Exception as e:
        print(f"[ERROR] Model call failed for _row_id={row_id}: {e}", file=sys.stderr)
        labels = {k: None for k in fields}

    result: Dict[str, Any] = {"_row_id": row_id}
    result.update(labels)
    return result


def analyze_group_multithread(
    df: pd.DataFrame,
    group_spec: Dict[str, Any],
    model_name: str,
    base_url: str,
    text_columns: List[str],
    max_workers: int,
) -> pd.DataFrame:
    """
    Analyze a single group (2–3 fields) across all rows of a subdataset
    using a ThreadPoolExecutor.

    Returns a DataFrame with columns: _row_id + group_spec["fields"].
    """
    fields = group_spec["fields"]
    description = group_spec["description"]
    group_name = group_spec["name"]

    print(f"  -> Running group '{group_name}' for {len(df)} rows "
          f"(fields: {', '.join(fields)})")

    items = list(df.iterrows())
    results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                analyze_row_group_worker,
                item,
                model_name,
                base_url,
                text_columns,
                fields,
                description,
            )
            for item in items
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"    Group '{group_name}'",
        ):
            results.append(future.result())

    group_df = pd.DataFrame(results)
    return group_df


# ---------------------------------------------------------------------------
# Full pipeline: year × assignment subdatasets + multi-stage analysis
# ---------------------------------------------------------------------------

def analyze_full_dataset_by_year_assignment_multistage(
    df: pd.DataFrame,
    model_name: str,
    base_url: str,
    text_columns: List[str],
    max_workers: int,
) -> Tuple[pd.DataFrame, Dict[Tuple[Any, Any], pd.DataFrame]]:
    """
    1. Group df by (year, assignment_type).
    2. For each group, reset index & assign _row_id.
    3. For each group, run all GROUP_SPECS stages and merge on _row_id.
    4. Return:
       - combined_enriched_df: concatenated across all groups.
       - per_group_enriched: dict[(year, assignment_type)] = enriched subgroup.
    """
    if "year" not in df.columns or "assignment_type" not in df.columns:
        raise ValueError("Input DataFrame must contain 'year' and 'assignment_type' columns.")

    per_group_enriched: Dict[Tuple[Any, Any], pd.DataFrame] = {}
    combined_list: List[pd.DataFrame] = []

    grouped = df.groupby(["year", "assignment_type"], dropna=False)

    for (year, assignment_type), subdf0 in grouped:
        if pd.isna(year) or pd.isna(assignment_type):
            # skip malformed groups
            continue

        print(f"\n=== Processing group: year={year}, assignment_type={assignment_type} "
              f"(rows={len(subdf0)}) ===")

        # base subdataset for this group
        subdf = subdf0.reset_index(drop=True).copy()
        subdf["_row_id"] = subdf.index  # internal key for merging

        enriched = subdf.copy()

        # For each group of labels, run analysis and join back on _row_id
        for group_spec in GROUP_SPECS:
            group_df = analyze_group_multithread(
                df=enriched,            # pass enriched or subdf; _row_id is present in both
                group_spec=group_spec,
                model_name=model_name,
                base_url=base_url,
                text_columns=text_columns,
                max_workers=max_workers,
            )
            # Merge new label columns
            enriched = enriched.merge(group_df, on="_row_id", how="left")

        # Drop internal key before saving/storing
        enriched = enriched.drop(columns=["_row_id"])

        # Save in dict
        per_group_enriched[(year, assignment_type)] = enriched
        combined_list.append(enriched)

        print(f"\nHead of enriched group (year={year}, assignment_type={assignment_type}):")
        print(enriched.head())

    if combined_list:
        combined_enriched_df = pd.concat(combined_list, ignore_index=True)
    else:
        combined_enriched_df = pd.DataFrame()

    return combined_enriched_df, per_group_enriched


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-stage analysis of discussion posts by year × assignment.\n"
                    "Each LLM call only infers 2–3 labels and results are merged at the end."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=DEFAULT_INPUT,
        help=f"Path to full discussions CSV (default: {DEFAULT_INPUT}).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"Path to combined enriched CSV (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Local model name to use (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help=f"Base URL for local model (default: {DEFAULT_OLLAMA_URL}).",
    )
    parser.add_argument(
        "--text-cols",
        nargs="+",
        default=["reply_text"],
        help="Text columns to send to the model (default: reply_text). "
             "Example: --text-cols reply_text topic",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Number of threads per group (default: {DEFAULT_MAX_WORKERS}).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="If set, do not write combined CSV; only run analysis and print previews.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input CSV not found: {input_path}")

    print(f"Loading full discussions CSV from: {input_path}")
    df = pd.read_csv(input_path)

    combined_enriched_df, per_group_enriched = \
        analyze_full_dataset_by_year_assignment_multistage(
            df=df,
            model_name=args.model_name,
            base_url=args.ollama_url,
            text_columns=args.text_cols,
            max_workers=args.max_workers,
        )

    print("\n=== Combined enriched DataFrame (head) ===")
    print(combined_enriched_df.head())

    if not args.no_save and not combined_enriched_df.empty:
        output_path = Path(args.output)
        combined_enriched_df.to_csv(output_path, index=False, encoding="utf-8")
        print(f"\nSaved combined enriched CSV to: {output_path}")


if __name__ == "__main__":
    main()
