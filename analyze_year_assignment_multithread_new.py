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
You are classifying the student's post into a concise usage context and domain.

Definitions and rules:

- destination_or_context:
  - A SHORT phrase (5–15 words) that describes the main practical purpose, task, or outcome
    the student is aiming for in this post.
  - Focus on WHAT they are trying to do or produce with AI or technology.
  - Examples: "promoting Grammarly as a writing assistant on social media",
    "using AI images to market a dog activity monitor", "reflecting on AI for hospitality training".
  - Do NOT describe their opinion or emotions here; describe the concrete activity or goal.

- ai_application_domain:
  - A SHORT phrase naming the primary real-world domain or field in which the activity fits.
  - Choose the most specific domain you can reasonably infer from the text.
  - Examples: "education", "hospitality", "marketing", "pet care", "healthcare",
    "software development", "creative writing", "human resources".
  - If the post is clearly cross-domain, pick the dominant domain (the one discussed most).
  - If no specific domain is clear from the text, use "general".

Output requirements:
- destination_or_context: a short phrase (no full sentences).
- ai_application_domain: a single domain phrase, all lowercase (e.g., "education").
- Use null for a field only if it truly cannot be inferred from the text.
""",
    },
    {
        "name": "tools",
        "fields": ["tools_used", "tool_selection_context", "products_tools_mentioned"],
        "description": """
You are identifying tools and how/why they are used.

Definitions and rules:

- tools_used:
  - Comma-separated list of AI tools, AI platforms, or clearly implied AI assistants
    that the student USES in this post or for the described task.
  - Include tools even if they are embedded in another product (e.g., "Grammarly", "ChatGPT").
  - Include generic AI labels if no brand is given but the text clearly implies an AI system
    (e.g., "AI image generator").
  - Do NOT include non-AI tools here (e.g., "Twitter", "Instagram").
  - Format: "ToolA, ToolB, ToolC" or null if no AI tools are mentioned.

- tool_selection_context:
  - 1–2 clear sentences in plain English explaining WHY or HOW the student uses these tools,
    based ONLY on what is stated or strongly implied.
  - Mention motivations such as: improving writing quality, generating images quickly,
    saving time, getting ideas, exploring a new technology, etc.
  - If the text does not explain why or how, use null.

- products_tools_mentioned:
  - Comma-separated list of ANY concrete products, platforms, apps, or tools mentioned in the text,
    including both AI and non-AI (e.g., "Grammarly, Kotch, Canva, ChatGPT, Twitter, Instagram").
  - Include named hardware or branded services if relevant (e.g., "FitBark").
  - Use each product name at most once; do not repeat duplicates.
  - Use null if no concrete products or tools are mentioned.

Output requirements:
- tools_used: comma-separated names or null.
- tool_selection_context: 1–2 full sentences or null.
- products_tools_mentioned: comma-separated names or null.
""",
    },
    {
        "name": "reasoning",
        "fields": ["ai_integration_depth", "reasoning_pattern", "critical_thinking_level"],
        "description": """
You are evaluating how deeply AI is woven into the described activity and how the student reasons about it.

Definitions and rules:

- ai_integration_depth:
  - "none": AI is not used in the described activity OR only mentioned abstractly.
  - "basic": AI is used in a simple, one-step way (e.g., basic proofreading, single image generation)
    without much customization or iteration.
  - "moderate": AI is used in multiple steps or with some adaptation, tweaking prompts,
    comparing outputs, or integrating AI results with human work.
  - "deep": AI is central to a multi-step workflow, automation, or complex system
    (e.g., simulation environment, pipeline, or advanced configuration).

- reasoning_pattern:
  - Pick the SINGLE dominant style from:
    - "descriptive": mainly describing what they did or what a tool does.
    - "analytical": comparing, evaluating, or breaking down pros/cons in detail.
    - "comparative": explicitly comparing AI vs human work or different tools/options.
    - "reflective": focusing on their own learning, feelings, or changed perspective.
    - "narrative": telling a story or sequence of events in a personal, story-like way.
    - "procedural": step-by-step instructions or process description.
  - Choose the style that best matches most of the post, not occasional sentences.

- critical_thinking_level:
  - "low": little or no questioning; mostly acceptance or surface-level description.
  - "medium": some evaluation, noticing limitations, or weighing pros and cons.
  - "high": clear, frequent evaluation of strengths and weaknesses, tradeoffs,
    implications, or conditions under which AI works or fails.

Output requirements:
- ai_integration_depth: one of "none", "basic", "moderate", "deep".
- reasoning_pattern: one of the specified categories exactly.
- critical_thinking_level: "low", "medium", or "high".
""",
    },
    {
        "name": "skills",
        "fields": ["skill_level_category", "ai_skill_assessment", "domain_alignment_score"],
        "description": """
You are assessing the student's apparent AI skill and how well their AI use fits the domain.

Definitions and rules:

- skill_level_category:
  - Overall technical/AI skill level inferred from how they describe using tools.
  - "beginner": basic usage, little control of settings or workflows; often first-time use.
  - "intermediate": can choose tools intentionally, adjust prompts/settings, and reflect
    on results with some sophistication.
  - "advanced": confident, systematic use of AI with clear strategies or complex setups.

- ai_skill_assessment:
  - Finer-grained classification of AI skill:
    - "novice": just starting; unsure, experimental, or learning basics.
    - "developing": beyond first use; can get useful results but still limited.
    - "competent": can reliably use AI to accomplish tasks and troubleshoot.
    - "proficient": uses AI strategically and efficiently, often optimizing workflows.
    - "expert": displays deep understanding of AI capabilities/limits, possibly designing
      advanced workflows or solutions.
  - Align this with evidence in the text; do not guess beyond what is shown.

- domain_alignment_score:
  - Integer 1–5 rating how well their AI use matches the needs of the domain/problem:
    - 1: poorly aligned or inappropriate.
    - 2: somewhat misaligned or naive.
    - 3: moderate fit; partially appropriate but limited.
    - 4: good fit; clearly appropriate and useful.
    - 5: excellent fit; very well matched to domain needs and context.
  - Base this ONLY on the described task and domain, not on writing quality.

Output requirements:
- skill_level_category: "beginner", "intermediate", or "advanced".
- ai_skill_assessment: one of "novice", "developing", "competent", "proficient", "expert".
- domain_alignment_score: integer 1–5.
""",
    },
    {
        "name": "creativity_attitude_tone",
        "fields": ["creativity_score", "attitude_toward_ai", "tone_sentiment"],
        "description": """
You are evaluating creativity of ideas, expressed attitude toward AI, and overall tone.

Definitions and rules:

- creativity_score:
  - Rate from 1 to 5 based on how original or imaginative the AI use or ideas are:
    - 1: very conventional (standard, routine, generic use).
    - 2: slightly beyond basic but still common.
    - 3: some originality or interesting combination of tools/ideas.
    - 4: clearly creative, with distinctive or novel applications.
    - 5: highly creative or innovative, unusual combinations or concepts.
  - Judge the creativity of their *ideas and use of AI*, not writing style alone.

- attitude_toward_ai:
  - Overall expressed attitude in the post:
    - "negative": mainly skeptical, critical, or fearful; few positives.
    - "mixed": clearly mentions both positives and negatives with no clear leaning.
    - "neutral": mostly factual or detached; little emotion or judgment.
    - "positive": generally favorable with some enthusiasm but also some caution.
    - "enthusiastic": very excited, strongly positive, and optimistic.
  - Base this on explicit statements and overall emphasis.

- tone_sentiment:
  - General emotional tone of the writing:
    - "negative": frustrated, disappointed, or strongly critical in tone.
    - "neutral": matter-of-fact, informational, or balanced without strong emotion.
    - "positive": warm, optimistic, or appreciative tone.
  - Focus on how the text feels to read, not just the attitude toward AI.

Output requirements:
- creativity_score: integer 1–5.
- attitude_toward_ai: one of "negative", "mixed", "neutral", "positive", "enthusiastic".
- tone_sentiment: "negative", "neutral", or "positive".
""",
    },
    {
        "name": "affect_impact",
        "fields": ["emotional_valence", "perception_of_ai_impact"],
        "description": """
You are capturing emotional flavor and perceived impact of AI.

Definitions and rules:

- emotional_valence:
  - Overall emotional leaning of the post:
    - "negative": mainly negative feelings (fear, frustration, disappointment).
    - "slightly_negative": mild concerns or discomfort mixed with some positives.
    - "neutral": little emotional expression; mostly factual or analytical.
    - "slightly_positive": mild excitement or appreciation with some reservations.
    - "positive": clearly strong positive feelings or enthusiasm.
  - Consider the entire post, including reflections and conclusions.

- perception_of_ai_impact:
  - A SHORT phrase or single concise sentence summarizing how the student believes
    AI will affect their work, learning, creativity, or society.
  - Examples: "AI will boost productivity but still needs human oversight",
    "AI is a helpful tool for inspiration, not a replacement for human creativity",
    "AI may risk quality but can save time in routine tasks".
  - Base this on explicit or strongly implied statements about future effects or roles.
  - Use null if there is no clear statement about impact.

Output requirements:
- emotional_valence: one of the specified categories exactly.
- perception_of_ai_impact: short phrase or single sentence, or null.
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
You are assessing openness to new technology and the student's view of AI's pros and cons.

Definitions and rules:

- adaptability_to_evolving_tech:
  - How willing and ready they seem to adopt or experiment with new technologies:
    - "low": strong resistance, fear, or unwillingness; avoids or rejects AI.
    - "medium": cautious but willing to try; some hesitation, some interest.
    - "high": eager to explore, experiment, and continue learning new tools.

- perceived_opportunities:
  - Short phrase or semicolon-separated list summarizing the main BENEFITS or
    positive possibilities they see in AI.
  - Examples: "faster content creation; improved writing quality; new creative ideas",
    "more engaging training simulations; flexible learning; better feedback".
  - Only include opportunities that are clearly described or strongly implied.

- perceived_challenges:
  - Short phrase or semicolon-separated list summarizing the main RISKS,
    difficulties, or limitations they see in AI.
  - Examples: "limited creativity; unrealistic images; need for human refinement",
    "risk of overreliance; loss of human voice; quality inconsistencies".
  - Only include challenges that are clearly mentioned or strongly implied.

Output requirements:
- adaptability_to_evolving_tech: "low", "medium", or "high".
- perceived_opportunities: phrase or list separated by semicolons, or null.
- perceived_challenges: phrase or list separated by semicolons, or null.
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
You are rating clarity of communication, identifying the main theme, and flagging advanced AI usage.

Definitions and rules:

- communication_clarity:
  - How clearly the student expresses ideas in this post:
    - "low": hard to follow, very disorganized, frequent confusion or missing connections.
    - "medium": mostly understandable but with some repetition, vagueness, or jumps.
    - "high": clear, logically structured, easy to follow.

- dominant_theme:
  - Short phrase capturing the single main theme or focus of the post:
    - Examples: "AI-enhanced writing productivity", "AI image generation for marketing",
      "human-AI collaboration in learning", "limitations of generative AI creativity".
  - Focus on the central message, not side comments.

- advanced_ai_usage:
  - true if they describe advanced or sophisticated AI usage, such as:
    - building or configuring AI systems or pipelines,
    - systematic prompt engineering strategies,
    - using APIs, automations, coding agents, or fine-tuning models,
    - integrating multiple AI tools into a complex workflow.
  - false if they only describe basic use (e.g., checking grammar, generating a few images,
    simple Q&A, drafting content).
  - Decide based ONLY on the level of usage described in the text.

Output requirements:
- communication_clarity: "low", "medium", or "high".
- dominant_theme: a short phrase (not a full paragraph).
- advanced_ai_usage: boolean true or false.
""",
    },
]

DEFAULT_INPUT = "discussions_raw.csv"
DEFAULT_OUTPUT = "discussions_enriched_all.csv"
DEFAULT_MODEL_NAME = "gpt-oss"       # adjust to your local model
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MAX_WORKERS = 5

# Truncate long posts to keep prompts small
MAX_TEXT_CHARS = 50000  # effectively "no truncation" for typical student posts


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _truncate(text: Any, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Return text as-is up to a very large max_chars.

    This is mainly a safety valve for pathological inputs while still
    preserving essentially the full student reply for normal posts.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text)
    if len(s) <= max_chars:
        return s
    # In practice this should rarely trigger; we keep a small marker.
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
    """Call a local LLM endpoint (e.g., Ollama) and return the raw response text.

    - Uses POST {base_url}/api/generate with JSON body
      {"model": model, "prompt": prompt, "stream": false, "options": {...}}
    - Retries on transient network errors with exponential backoff.
    """
    url = f"{base_url.rstrip('/')}/api/generate"

    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 512,
            "temperature": 0.2,
        },
    }

    backoff = 5.0
    last_err: Exception | None = None

    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            # Ollama returns {"response": "..."}
            if isinstance(data, dict) and "response" in data:
                return str(data["response"])
            # Fallback: if the whole body is the text
            if isinstance(data, str):
                return data
            return json.dumps(data)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries - 1:
                sleep_for = backoff * (2**attempt)
                print(
                    f"[WARN] call_local_model failed (attempt {attempt + 1}/{max_retries}): {exc}. "
                    f"Retrying in {sleep_for:.1f}s...",
                    file=sys.stderr,
                )
                time.sleep(sleep_for)
            else:
                break

    raise RuntimeError(f"Local model call failed after {max_retries} attempts: {last_err}")


def parse_json_from_response(text: str, expected_keys: List[str]) -> Dict[str, Any]:
    """Extract a JSON object from the LLM response and map it to expected_keys.

    Strategy:
    - Locate the first '{' and last '}' and parse the substring.
    - On failure, return all keys as None.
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
    except Exception:  # noqa: BLE001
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

Follow these rules carefully:
- Read and consider the ENTIRE student reply text and topic text provided.
- Base your labels ONLY on information that is clearly supported by the text.
- If a label truly cannot be inferred from the text, set it to null.
- Be consistent and conservative rather than over-interpreting.
"""


def build_prompt_for_row_group(
    row: pd.Series,
    text_columns: List[str],
    fields: List[str],
    group_description: str,
) -> str:
    """Build an instruction prompt for a single row and label group.

    The prompt explicitly includes:
    - topic text
    - year and assignment type
    - the full student reply text (and any additional text columns requested)
    so the model has full context for accurate labeling.
    """
    blocks: List[str] = []
    for col in text_columns:
        col_text = _truncate(row.get(col, ""))
        blocks.append(f"[{col.upper()}]\n{col_text}")

    text_content = "\n\n".join(blocks) if blocks else ""

    topic = row.get("topic", "")
    year = row.get("year", "")
    assignment_type = row.get("assignment_type", "")

    topic = "" if pd.isna(topic) else str(topic)
    year = "" if pd.isna(year) else str(year)
    assignment_type = "" if pd.isna(assignment_type) else str(assignment_type)

    field_list_inline = ", ".join(fields)
    field_list_json = ", ".join(f'"{f}"' for f in fields)

    prompt = f"""{GENERAL_INSTRUCTIONS}

For THIS task, infer ONLY the following fields for the given student post:
{field_list_inline}

Detailed label definitions and guidelines for this task:
{group_description}

[METADATA]
year: {year}
assignment_type: {assignment_type}
topic: {topic}

[STUDENT_POST_AND_CONTEXT]
{text_content}

Now produce your final answer strictly as:
- A SINGLE JSON object with EXACTLY these keys: {field_list_json}
- No extra keys, no extra fields, no comments, and no surrounding backticks.
- Use null for any value that cannot be reliably inferred from the text.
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
    """Analyze a single group (2–3 fields) across all rows of a subdataset
    using a ThreadPoolExecutor.

    Returns a DataFrame with columns: _row_id + group_spec["fields"].
    """
    fields = group_spec["fields"]
    description = group_spec["description"]
    group_name = group_spec["name"]

    print(f"  -> Running group '{group_name}' for {len(df)} rows "
          f"(fields: {', '.join(fields)})")

    # Use the index provided by iterrows; the worker only relies on row["_row_id"].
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
