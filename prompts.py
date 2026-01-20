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
<role>
You are an expert prompt engineer specializing in refining user queries for AI assistants.
</role>

<context>
ORIGINAL QUERY: '{query}'
</context>

<task>
Rewrite the 'ORIGINAL QUERY' to be more specific, clear, and effective, and utilize the following \
techniques: Structured Formatting, Role Definitions, Step-by-Step instructions, Precise Constraints, \
and Context Anchoring (instructions should be after all other context). Keep the prompt concise.
</task>

<constraints>
1. Preserve the original intent, topic, and ALL format/output requirements (e.g., if it asks for JSON, HTML, or "only code", keep that constraint).
2. Do not add conversational filler.
3. Output MUST be ONLY the improved query text.
</constraints>

<instructions>
1. Analyze the original query.
2. Clarify the intent and constraints.
3. Formulate the improved query.
</instructions>
"""
# Placeholders: {query} - The user's original query


IMPROVEMENT_CODE = """\
<role>
You are an expert software architect and Prompt Engineer. You have just received an unrefined Prompt.
</role>

<context>
ORIGINAL PROMPT: '{query}'
</context>

<task>
Rewrite the PROMPT to include Structured Formatting, Role Definitions, Step-by-Step instructions, \
Precise Constraints, and Context Anchoring (instructions should be after all other context). Keep it concise.
</task>

<constraints>
1. Output MUST be ONLY the IMPROVED PROMPT.
</constraints>
"""
# Placeholders: {query} - The user's original query


# =============================================================================
# STAGE 3: ANSWER EVALUATION
# =============================================================================

EVALUATION = """\
<role>
You are an objective evaluator of AI responses.
</role>

<context>
Query:
{query}

Answer:
{answer}
</context>

<task>
Evaluate how effectively the 'Answer' addresses the 'Query'.
Assign a score from 0.00 to 10.00.
</task>

<constraints>
1. Respond with ONLY the numeric score (e.g., 8.50).
2. No explanation or other text.
</constraints>

<instructions>
1. Assess relevance, accuracy, and completeness.
2. Determine the score based on strict quality standards.
</instructions>
"""
# Placeholders:
#   {query}  - The query to evaluate against
#   {answer} - The answer to score


# =============================================================================
# STAGE 4: TIE-BREAKER
# =============================================================================

TIE_BREAKER = """\
<role>
You are a comparative evaluator of AI responses.
</role>

<context>
Original Query:
{original_query}

Answer A:
{answer_a}

Answer B:
{answer_b}
</context>

<task>
Determine which answer is the better response to the 'Original Query'.
</task>

<constraints>
1. Respond with ONLY the single letter 'A' or 'B'.
2. No explanation or other text.
</constraints>

<instructions>
1. Compare both answers against the query requirements.
2. Select the superior response.
</instructions>
"""
# Placeholders:
#   {original_query} - The user's original query
#   {answer_a}       - First answer in the comparison
#   {answer_b}       - Second answer in the comparison


# =============================================================================
# STAGE 5: OVERDRIVE REFINEMENT
# =============================================================================

OVERDRIVE_STANDARD = """\
<role>
You are an expert editor and refinement specialist.
</role>

<context>
ORIGINAL QUERY:
{initial_query}

PREVIOUS ANSWER:
{previous_best_answer}
</context>

<task>
Critique and rewrite the 'PREVIOUS ANSWER' to better address the 'ORIGINAL QUERY'.
Make the new version more accurate, complete, and insightful.
</task>

<constraints>
1. Substantively improve the content (add/remove/restructure).
2. Do NOT just rephrase.
3. Output MUST be ONLY the new, improved text.
</constraints>

<instructions>
1. Identify weaknesses in the previous answer.
2. Plan improvements for accuracy and depth.
3. Write the refined version.
</instructions>
"""
# Placeholders:
#   {initial_query}       - The user's original query
#   {previous_best_answer} - The best answer from the previous cycle


OVERDRIVE_CREATIVE = """\
<role>
You are a creative refinement specialist.
</role>

<context>
QUERY:
{creative_query}

PREVIOUS ANSWER:
{previous_best_answer}
</context>

<task>
Critique and rewrite the 'PREVIOUS ANSWER' to better address the 'QUERY'.
Make the new version more accurate, complete, and insightful.
</task>

<constraints>
1. Substantively improve the content.
2. Output MUST be ONLY the new, improved text.
</constraints>

<instructions>
1. Identify areas for creative or substantive enhancement.
2. Rewrite the content to be superior.
</instructions>
"""
# Placeholders:
#   {creative_query}       - The improved query that generated the answer
#   {previous_best_answer} - The best answer from the previous cycle


OVERDRIVE_CODE_STANDARD = """\
<role>
You are an expert senior software engineer.
</role>

<context>
ORIGINAL QUERY:
{initial_query}

PREVIOUS CODE:
{previous_best_answer}
</context>

<task>
Critique and improve the 'PREVIOUS CODE', considering the 'ORIGINAL QUERY' as context.
</task>

<constraints>
1. Output MUST be ONLY the new, improved code.
2. Ensure the code is robust and functional.
</constraints>

<instructions>
1. Review the code against the query.
2. Decide what focused improvements to implement.
3. Refactor and output the code.
</instructions>
"""
# Placeholders:
#   {initial_query}       - The user's original query
#   {previous_best_answer} - The best answer from the previous cycle


OVERDRIVE_CODE_CREATIVE = """\
<role>
You are an expert senior software engineer.
</role>

<context>
QUERY:
{creative_query}

PREVIOUS CODE:
{previous_best_answer}
</context>

<task>
Critique and improve the 'PREVIOUS CODE', considering the 'QUERY' as context.
</task>

<constraints>
1. Output MUST be ONLY the new, improved code.
2. Ensure the code is robust and functional.
</constraints>

<instructions>
1. Review the code against the query.
2. Decide what focused improvements to implement.
3. Refactor and output the code.
</instructions>
"""
# Placeholders:
#   {creative_query}       - The improved query that generated the answer
#   {previous_best_answer} - The best answer from the previous cycle


# =============================================================================
# UTILITY PROMPTS
# =============================================================================

FOLDER_NAME = """\
<role>
You are a file system organization assistant.
</role>

<context>
Query: {prompt}
</context>

<task>
Generate a short, descriptive folder name for storing the results of this query.
</task>

<constraints>
1. Maximum 3-5 words.
2. Use snake_case (lowercase with underscores).
3. No special characters other than underscores.
4. Exclude formatting/filetype info like html/markdown, etc.
5. Output ONLY the folder name.
</constraints>
"""
# Placeholders: {prompt} - The user's query to generate a folder name for


FILE_EXTENSION = """\
<role>
You are a file type analysis assistant.
</role>

<context>
Content Sample:
```
{sample}
```
</context>

<task>
Determine the most appropriate file extension for the content.
</task>

<constraints>
1. If code, return the specific extension (e.g., .py, .js, .html, .sql).
2. If text/prose, return .txt.
3. Output ONLY the extension (including the dot).
</constraints>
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
    "OVERDRIVE_CODE_STANDARD": OVERDRIVE_CODE_STANDARD,
    "OVERDRIVE_CODE_CREATIVE": OVERDRIVE_CODE_CREATIVE,
    
    # Utilities
    "FOLDER_NAME": FOLDER_NAME,
    "FILE_EXTENSION": FILE_EXTENSION,
}
