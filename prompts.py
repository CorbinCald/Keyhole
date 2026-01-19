"""
Keyhole Prompts: Centralized prompt templates for all pipeline stages.

Each prompt uses Python format strings with named placeholders.
Placeholders are documented in the docstring for each prompt constant.

Usage:
    from prompts import PROMPTS
    prompt = PROMPTS["IMPROVEMENT_STANDARD"].format(query="user query here")
"""

# =============================================================================
# STAGE 1: QUERY IMPROVEMENT
# =============================================================================

IMPROVEMENT_STANDARD = """\
Rewrite the following 'ORIGINAL QUERY' to be more specific, clear, and effective for an AI assistant.

IMPORTANT: You must preserve the original intent, topic, and any format/output requirements \
(e.g., if the query asks for code, HTML, JSON, a specific format, or 'only the code', \
your improved version MUST still request that same output format).

Your output must be ONLY the improved query itself, with no extra text or explanation.

ORIGINAL QUERY: '{query}'\
"""
# Placeholders: {query} - The user's original query


IMPROVEMENT_CODE = """\
You are improving a code generation request. Your goal is to produce TWO focused improvements \
to the original query that will result in more stable, bug-free, and higher-quality outcome.\
Output format: Write the improved query as a single, cohesive request that incorporates \
both focused improvements naturally. Output ONLY the improved query, no explanations.

ORIGINAL QUERY: '{query}'\
"""
# Placeholders: {query} - The user's original query


# =============================================================================
# STAGE 3: ANSWER EVALUATION
# =============================================================================

EVALUATION = """\
Evaluate how effectively the 'Answer' addresses the 'Query'.
You MUST respond with ONLY a number from 0.00 to 10.00. No other text.

Query: {query}
Answer: {answer}

Score:\
"""
# Placeholders:
#   {query}  - The query to evaluate against
#   {answer} - The answer to score


# =============================================================================
# STAGE 4: TIE-BREAKER
# =============================================================================

TIE_BREAKER = """\
Which answer is a better response to the 'Query'?
You MUST respond with ONLY the single letter A or B. No other text.

Original Query: {original_query}

Answer A: {answer_a}

Answer B: {answer_b}

Winner:\
"""
# Placeholders:
#   {original_query} - The user's original query
#   {answer_a}       - First answer in the comparison
#   {answer_b}       - Second answer in the comparison


# =============================================================================
# STAGE 5: OVERDRIVE REFINEMENT
# =============================================================================

OVERDRIVE_STANDARD = """\
Critique and rewrite the 'PREVIOUS ANSWER' to better address the 'ORIGINAL QUERY'.

Your new version should be more accurate, complete, and insightful.
Do not just rephrase the text; substantively improve it by adding, removing, or restructuring information.

Your final output must be ONLY the new, improved text.

---
ORIGINAL QUERY:
{initial_query}
---
PREVIOUS ANSWER:
{previous_best_answer}
---\
"""
# Placeholders:
#   {initial_query}       - The user's original query
#   {previous_best_answer} - The best answer from the previous cycle


OVERDRIVE_CREATIVE = """\
Critique and rewrite the 'PREVIOUS ANSWER' to better address the 'QUERY' it was generated from.

Your new version should be more accurate, complete, and insightful.
Do not just rephrase the text; substantively improve it by adding, removing, or restructuring information.

Your final output must be ONLY the new, improved text.

---
QUERY:
{creative_query}
---
PREVIOUS ANSWER:
{previous_best_answer}
---\
"""
# Placeholders:
#   {creative_query}       - The improved query that generated the answer
#   {previous_best_answer} - The best answer from the previous cycle


# =============================================================================
# UTILITY PROMPTS
# =============================================================================

FOLDER_NAME = """\
Generate a short, descriptive folder name for storing the results of this query.

Requirements:
- Maximum 3-5 words, separated by underscores
- Lowercase only
- No special characters except underscores
- Should capture the important parts of the what is being requested
- Exclude formatting/filetype information
- Output ONLY the folder name, nothing else

Query: {prompt}

Folder name:\
"""
# Placeholders: {prompt} - The user's query to generate a folder name for


FILE_EXTENSION = """\
Analyze this content and determine the most appropriate file extension.

If the content is primarily code, return the code's file extension (e.g., .py, .js, .html, .css, .java, .cpp, .ts, .go, .rs, .rb, .php, .swift, .kt, .sql, .sh, .json, .xml, .yaml, .md).

If it's primarily plain text, prose, or a mix without a dominant code type, return .txt

Output ONLY the file extension (including the dot), nothing else.

Content:
```
{sample}
```

File extension:\
"""
# Placeholders: {sample} - A sample of the content to analyze (first 2000 chars)


# =============================================================================
# PROMPTS DICTIONARY (for unified access)
# =============================================================================

PROMPTS = {
    # Stage 1: Query Improvement
    "IMPROVEMENT_STANDARD": IMPROVEMENT_STANDARD,
    "IMPROVEMENT_CODE": IMPROVEMENT_CODE,
    
    # Stage 3: Evaluation
    "EVALUATION": EVALUATION,
    
    # Stage 4: Tie-Breaker
    "TIE_BREAKER": TIE_BREAKER,
    
    # Stage 5: Overdrive
    "OVERDRIVE_STANDARD": OVERDRIVE_STANDARD,
    "OVERDRIVE_CREATIVE": OVERDRIVE_CREATIVE,
    
    # Utilities
    "FOLDER_NAME": FOLDER_NAME,
    "FILE_EXTENSION": FILE_EXTENSION,
}
