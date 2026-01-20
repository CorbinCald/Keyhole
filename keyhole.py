"""
Keyhole: A multi-stage LLM query pipeline for generating high-quality answers.

This module implements a sophisticated query pipeline that:
1. Improves/rewrites the user's initial query into multiple variations
2. Generates answers for each variation in parallel
3. Evaluates and scores each answer
4. Uses tie-breaker tournaments (ELO-style) when scores are equal
5. Optionally runs "overdrive" cycles to iteratively refine the best answer

Supports multiple modes:
- Standard Mode: Evaluates answers against the original query
- Creative Mode: Evaluates answers against the improved queries (allows drift)
- Code Mode: Uses specialized prompts for code generation tasks
- Comparison Mode: Saves results from each overdrive level for analysis
"""

import os
import asyncio
import re
import random
import sys
import threading
import time
from typing import List, Tuple

from google import genai
from google.genai import types
from dotenv import load_dotenv

from prompts import PROMPTS


# =============================================================================
# TERMINAL DISPLAY UTILITIES
# =============================================================================

class Display:
    """
    Dynamic terminal display with subtle animations and visual hierarchy.
    Uses Unicode symbols for a polished, professional appearance.
    """
    
    # Spinner frames for async operations
    SPINNER_FRAMES = [".", "..", "...", "....", ".....", "......"]
    SPINNER_FAST = ["|", "/", "-", "\\"]
    SPINNER_DOTS = ["   ", ".  ", ".. ", "..."]
    
    # Box-drawing characters
    BOX_H = "─"
    BOX_V = "│"
    BOX_TL = "┌"
    BOX_TR = "┐"
    BOX_BL = "└"
    BOX_BR = "┘"
    BOX_T = "┬"
    BOX_B = "┴"
    BOX_L = "├"
    BOX_R = "┤"
    
    # Status symbols
    SYM_ARROW = ">"
    SYM_CHECK = "*"
    SYM_WARN = "!"
    SYM_ERROR = "x"
    SYM_INFO = "-"
    SYM_BULLET = "o"
    SYM_STAR = "*"
    SYM_PROGRESS = "#"
    
    def __init__(self):
        self._spinner_active = False
        self._spinner_thread = None
        self._spinner_message = ""
        self._lock = threading.Lock()
    
    @staticmethod
    def clear_line():
        """Clear the current line."""
        sys.stdout.write("\r" + " " * 80 + "\r")
        sys.stdout.flush()
    
    @staticmethod
    def header(title: str, width: int = 60):
        """Print a styled section header."""
        padding = (width - len(title) - 2) // 2
        line = Display.BOX_H * width
        print(f"\n{Display.BOX_TL}{line}{Display.BOX_TR}")
        print(f"{Display.BOX_V}{' ' * padding}{title}{' ' * (width - padding - len(title))}{Display.BOX_V}")
        print(f"{Display.BOX_BL}{line}{Display.BOX_BR}")
    
    @staticmethod
    def subheader(title: str, char: str = "-"):
        """Print a subtle subheader."""
        print(f"\n{char * 3} {title} {char * (50 - len(title))}")
    
    @staticmethod
    def stage(name: str, detail: str = ""):
        """Print a pipeline stage marker."""
        detail_str = f" ({detail})" if detail else ""
        print(f"\n{Display.SYM_ARROW} {name}{detail_str}")
    
    @staticmethod
    def status(message: str, symbol: str = None):
        """Print a status message with optional symbol."""
        sym = symbol if symbol else Display.SYM_INFO
        print(f"  {sym} {message}")
    
    @staticmethod
    def success(message: str):
        """Print a success message."""
        print(f"  {Display.SYM_CHECK} {message}")
    
    @staticmethod
    def warn(message: str):
        """Print a warning message."""
        print(f"  {Display.SYM_WARN} {message}")
    
    @staticmethod
    def error(message: str):
        """Print an error message."""
        print(f"  {Display.SYM_ERROR} {message}")
    
    @staticmethod
    def progress_bar(current: int, total: int, width: int = 30, prefix: str = ""):
        """Print a progress bar."""
        filled = int(width * current / total)
        bar = Display.SYM_PROGRESS * filled + "." * (width - filled)
        percent = current / total * 100
        sys.stdout.write(f"\r  {prefix}[{bar}] {current}/{total} ({percent:.0f}%)")
        sys.stdout.flush()
        if current >= total:
            print()
    
    @staticmethod
    def table_row(items: List[str], widths: List[int] = None):
        """Print a formatted table row."""
        if widths is None:
            widths = [15] * len(items)
        row = Display.BOX_V
        for item, width in zip(items, widths):
            row += f" {str(item):<{width}} {Display.BOX_V}"
        print(row)
    
    @staticmethod
    def divider(char: str = "-", width: int = 60):
        """Print a divider line."""
        print(char * width)
    
    def start_spinner(self, message: str, frames: List[str] = None):
        """Start an animated spinner in a background thread."""
        # Stop any existing spinner first
        if self._spinner_active:
            self.stop_spinner()
        
        if frames is None:
            frames = self.SPINNER_DOTS
        
        self._spinner_active = True
        self._spinner_message = message
        
        def spin():
            idx = 0
            try:
                while self._spinner_active:
                    with self._lock:
                        if not self._spinner_active:
                            break
                        frame = frames[idx % len(frames)]
                        sys.stdout.write(f"\r  {Display.SYM_ARROW} {self._spinner_message}{frame}")
                        sys.stdout.flush()
                    idx += 1
                    time.sleep(0.15)
            except Exception:
                pass  # Silently handle any output errors
        
        self._spinner_thread = threading.Thread(target=spin, daemon=True)
        self._spinner_thread.start()
    
    def stop_spinner(self, final_message: str = None):
        """Stop the spinner and optionally print a final message."""
        self._spinner_active = False
        if self._spinner_thread and self._spinner_thread.is_alive():
            self._spinner_thread.join(timeout=0.3)
        self._spinner_thread = None
        self.clear_line()
        if final_message:
            print(f"  {Display.SYM_CHECK} {final_message}")
    
    @staticmethod
    def result_box(title: str, content: str, score: float = None, width: int = 60):
        """Print content in a styled result box."""
        line = Display.BOX_H * width
        score_str = f" [Score: {score:.1f}]" if score is not None else ""
        print(f"\n{Display.BOX_TL}{line}{Display.BOX_TR}")
        print(f"{Display.BOX_V} {title}{score_str}{' ' * (width - len(title) - len(score_str) - 1)}{Display.BOX_V}")
        print(f"{Display.BOX_L}{line}{Display.BOX_R}")
        
        # Print content with word wrap
        for line_content in content.split('\n'):
            while len(line_content) > width - 2:
                print(f"{Display.BOX_V} {line_content[:width-2]} {Display.BOX_V}")
                line_content = line_content[width-2:]
            print(f"{Display.BOX_V} {line_content:<{width-1}}{Display.BOX_V}")
        
        print(f"{Display.BOX_BL}{Display.BOX_H * width}{Display.BOX_BR}")
    
    @staticmethod
    def tournament_bracket(standings: List[Tuple[int, int, int]], winner_idx: int):
        """
        Display tournament results as a bracket-style visualization.
        standings: List of (rank, answer_idx, wins)
        """
        box_width = 43
        print(f"\n  {Display.BOX_TL}{Display.BOX_H * box_width}{Display.BOX_TR}")
        print(f"  {Display.BOX_V}{'Tournament Standings':^{box_width}}{Display.BOX_V}")
        print(f"  {Display.BOX_L}{Display.BOX_H * box_width}{Display.BOX_R}")
        
        for rank, idx, wins in standings:
            marker = " << WINNER" if idx == winner_idx else ""
            bar_len = min(wins, 12)
            bar = Display.SYM_PROGRESS * bar_len + "." * (12 - bar_len)
            print(f"  {Display.BOX_V}  #{rank} Answer {idx+1:2d} [{bar}] {wins:2d}w{marker:<10}{Display.BOX_V}")
        
        print(f"  {Display.BOX_BL}{Display.BOX_H * box_width}{Display.BOX_BR}")


# Global display instance
display = Display()


# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    # Number of parallel query variations/answer generations per stage
    "NUM_PARALLEL_CALLS": 7,
    
    # Enable verbose debug output
    "DEBUG": True,

    # Model Configuration Per Stage
    "MODELS": {
        "IMPROVEMENT": "gemini-3-flash-preview",      # Query rewriting and overdrive refinement
        "ANSWER_GENERATION": "gemini-3-flash-preview",  # Main answer generation
        "EVALUATION": "gemini-3-flash-preview",       # Answer scoring (analytical)
        "TIE_BREAKER": "gemini-3-flash-preview",      # Head-to-head comparison
    },

    # Temperature settings per stage (higher = more creative, lower = more deterministic)
    "TEMPERATURES": {
        "IMPROVEMENT": 1,   # Higher for creative query variations
        "ANSWER": 1,          # Balanced for content generation
        "EVALUATION": 1,    # Low for consistent scoring
        "TIE_BREAKER": 1,   # Low for deterministic comparisons
    },

    # Thinking level for Gemini 3 models (LOW, MEDIUM, HIGH)
    "THINKING_LEVELS": {
        "IMPROVEMENT": "HIGH",
        "ANSWER": "HIGH",
        "EVALUATION": "HIGH",
        "TIE_BREAKER": "HIGH",
    },
    
    # API call timeout settings (in seconds)
    "TIMEOUTS": {
        "DEFAULT": 300,     # 5 minutes for standard models
        "PRO_MODEL": 600,   # 10 minutes for Pro models
        "UTILITY": 20,      # Quick timeout for non-essential LLM calls
    },
    
    # Retry configuration with exponential backoff
    "RETRY": {
        "MAX_ATTEMPTS": 3,        # Maximum number of retry attempts
        "BASE_DELAY": 2,          # Initial delay between retries (seconds)
        "MAX_DELAY": 30,          # Maximum delay cap (seconds)
        "EXPONENTIAL_BASE": 2,    # Backoff multiplier (delay = base * multiplier^attempt)
    }
}


# =============================================================================
# CONTENT EXTRACTION UTILITIES
# =============================================================================

def extract_code_from_markdown(content: str) -> str:
    """
    Extract code content from markdown code fences.
    
    LLMs often wrap code in markdown fences like ```html ... ``` even when asked
    not to. This function extracts the actual code content.
    
    Args:
        content: The raw LLM output that may contain markdown code fences
    
    Returns:
        The extracted code content, or original content if no fences found
    """
    if not content:
        return content
    
    # Pattern to match markdown code fences: ```language\n...content...\n```
    # Captures the content inside the fences
    code_fence_pattern = r'```(?:\w+)?\s*\n(.*?)```'
    
    matches = re.findall(code_fence_pattern, content, re.DOTALL)
    
    if matches:
        # Return the largest code block (most likely the main content)
        return max(matches, key=len).strip()
    
    # No code fence found - check if content starts with common preamble patterns
    # and try to find where actual code begins
    lines = content.split('\n')
    
    # Look for common code start indicators
    code_start_patterns = [
        r'^<!DOCTYPE',      # HTML
        r'^<\?xml',         # XML
        r'^<html',          # HTML
        r'^{',              # JSON
        r'^\[',             # JSON array
        r'^#!',             # Shebang (scripts)
        r'^import\s',       # Python/JS imports
        r'^from\s+\w+\s+import', # Python imports
        r'^package\s',      # Go/Java
        r'^using\s',        # C#
        r'^#include',       # C/C++
        r'^def\s',          # Python function
        r'^class\s',        # Python/JS class
        r'^function\s',     # JS function
        r'^const\s',        # JS const
        r'^let\s',          # JS let
        r'^var\s',          # JS var
    ]
    
    for i, line in enumerate(lines):
        for pattern in code_start_patterns:
            if re.match(pattern, line.strip(), re.IGNORECASE):
                # Found code start - return from here to end, trimming trailing explanation
                code_content = '\n'.join(lines[i:])
                # Try to trim trailing markdown/explanation (lines starting with ### or similar)
                trimmed_lines = []
                for code_line in code_content.split('\n'):
                    # Stop if we hit a markdown header that's clearly explanation
                    if re.match(r'^#{1,4}\s+\w', code_line):
                        break
                    trimmed_lines.append(code_line)
                return '\n'.join(trimmed_lines).strip()
    
    # No patterns matched - return original content
    return content.strip()


# =============================================================================
# QUERY PIPELINE
# =============================================================================

class QueryPipeline:
    """
    Multi-stage LLM pipeline for generating and selecting the best answer.
    
    Pipeline stages:
        1. Improvement: Rewrite user query into multiple variations
        2. Answer Generation: Generate answers for each variation in parallel
        3. Evaluation: Score each answer (0-10 scale)
        4. Tie-Breaker: ELO-style tournament if multiple answers have top score
        5. Overdrive (optional): Iteratively refine the best answer
    
    Attributes:
        client: The Google Generative AI client instance
    """
    
    def __init__(self):
        """
        Initialize the pipeline with Gemini API client.
        
        Loads configuration from environment variables:
            - GEMINI_API_KEY: Required API key for Google Generative AI
            - KEYHOLE_DEBUG: Optional override for debug mode (1/true/yes to enable)
        
        Raises:
            ValueError: If GEMINI_API_KEY is not set
        """
        try:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            
            # Allow environment variable to override debug setting
            debug_env = os.getenv("KEYHOLE_DEBUG", "")
            if debug_env:
                CONFIG["DEBUG"] = debug_env.lower() in ("1", "true", "yes")
            
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable not found.")

            self.client = genai.Client(api_key=api_key)
            display.success("Gemini client initialized")

        except Exception as e:
            display.error(f"Initialization failed: {e}")
            raise

    def _debug(self, message: str):
        """Conditional debug logging."""
        if CONFIG.get("DEBUG"):
            print(message)

    async def _make_llm_call_async(self, prompt: str, temperature: float, model_name: str, thinking_level: str = None) -> str:
        """
        Make an async API call to Gemini with retry logic and timeout handling.
        
        Args:
            prompt: The prompt text to send to the model
            temperature: Sampling temperature (0.0-2.0)
            model_name: Name of the Gemini model to use
            thinking_level: For Gemini 3 models, the thinking level (LOW/MEDIUM/HIGH)
        
        Returns:
            The model's text response, or empty string on failure
        
        Notes:
            - Uses exponential backoff for retries on transient errors
            - Pro models get longer timeout windows
            - Automatically filters out non-text response parts (e.g., thought_signatures)
        """
        # Pro models may need more time for complex reasoning
        is_pro_model = "pro" in model_name.lower()
        timeout = CONFIG["TIMEOUTS"]["PRO_MODEL"] if is_pro_model else CONFIG["TIMEOUTS"]["DEFAULT"]
        
        # Unpack retry configuration
        retry_config = CONFIG["RETRY"]
        max_attempts = retry_config["MAX_ATTEMPTS"]
        base_delay = retry_config["BASE_DELAY"]
        max_delay = retry_config["MAX_DELAY"]
        exp_base = retry_config["EXPONENTIAL_BASE"]
        
        last_error = None
        
        for attempt in range(max_attempts):
            try:
                config_params = {"temperature": temperature}
                
                # Enable thinking mode for Gemini 3 models when specified
                if "gemini-3" in model_name.lower() and thinking_level:
                    config_params["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

                # Execute API call with timeout protection
                response = await asyncio.wait_for(
                    self.client.aio.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**config_params)
                    ),
                    timeout=timeout
                )
                
                # Extract text from response, filtering out non-text parts
                if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
                    return "".join([part.text for part in response.candidates[0].content.parts if part.text]).strip()
                return ""
                
            except asyncio.TimeoutError:
                last_error = f"Timeout after {timeout}s"
                if attempt < max_attempts - 1:
                    delay = min(base_delay * (exp_base ** attempt), max_delay)
                    display.warn(f"Timeout ({attempt + 1}/{max_attempts}) ~ retrying in {delay:.1f}s")
                    await asyncio.sleep(delay)
                else:
                    display.warn(f"Timed out after {max_attempts} attempts")
                    
            except Exception as e:
                last_error = str(e)
                # Identify transient errors that warrant retry
                error_str = str(e).lower()
                retryable_indicators = ['rate', 'limit', '429', '500', '502', '503', '504', 'timeout', 'overloaded']
                is_retryable = any(indicator in error_str for indicator in retryable_indicators)
                
                if is_retryable and attempt < max_attempts - 1:
                    delay = min(base_delay * (exp_base ** attempt), max_delay)
                    display.warn(f"Retry ({attempt + 1}/{max_attempts}) ~ {delay:.1f}s")
                    await asyncio.sleep(delay)
                else:
                    display.warn(f"API call failed: {str(e)[:60]}")
                    break
        
        return ""  # Return empty string on failure

    async def run_improvement_stage_async(self, query: str, model_name: str, temperature: float, run_thinking: dict = None) -> List[str]:
        """
        Stage 1: Rewrite the user's query into multiple improved variations.
        
        Generates NUM_PARALLEL_CALLS variations of the input query, each potentially
        emphasizing different aspects while preserving the original intent.
        
        Args:
            query: The original user query to improve
            model_name: Gemini model to use for improvements
            temperature: Sampling temperature (higher = more variation)
            run_thinking: Dict of thinking levels for Gemini 3 models
        
        Returns:
            List of improved query strings (may be fewer than NUM_PARALLEL_CALLS if some fail)
        """
        display.stage("QUERY EXPANSION", f"{CONFIG['NUM_PARALLEL_CALLS']} variations")
        display.start_spinner("Generating query variations")
        
        # Select prompt
        prompt_template = PROMPTS["IMPROVEMENT_STANDARD"]
        
        tasks = [
            self._make_llm_call_async(
                prompt_template.format(query=query),
                temperature,
                model_name,
                thinking_level=run_thinking["IMPROVEMENT"] if run_thinking else None
            ) for _ in range(CONFIG['NUM_PARALLEL_CALLS'])
        ]
        
        # Execute all improvement tasks concurrently
        improved_queries_raw = await asyncio.gather(*tasks)
        
        # Post-process results: clean up and validate
        improved_queries = []
        for q_raw in improved_queries_raw:
            if not q_raw:
                continue
            q_stripped = q_raw.strip()
            
            # Remove wrapper quotes that LLMs sometimes add around the output
            if (q_stripped.startswith('"') and q_stripped.endswith('"')) or \
               (q_stripped.startswith("'") and q_stripped.endswith("'")):
                q_stripped = q_stripped[1:-1].strip()
            improved_queries.append(q_stripped)

        # Remove any empty results from failed calls
        improved_queries = [q for q in improved_queries if q]
        
        display.stop_spinner(f"Generated {len(improved_queries)} query variations")
        if CONFIG.get("DEBUG"):
            for idx, q in enumerate(improved_queries, 1):
                self._debug(f"    {idx}. {q[:80]}{'...' if len(q) > 80 else ''}")
        return improved_queries

    async def run_answer_generation_stage_async(self, queries: List[str], model_name: str, temperature: float, run_thinking: dict = None) -> List[str]:
        """
        Stage 2: Generate answers for each improved query in parallel.
        
        Each query variation gets its own dedicated answer generation call,
        allowing the pipeline to explore multiple response approaches.
        
        Args:
            queries: List of improved queries to generate answers for
            model_name: Gemini model to use for generation
            temperature: Sampling temperature for response generation
            run_thinking: Dict of thinking levels for Gemini 3 models
        
        Returns:
            List of answer strings (same order as input queries)
        """
        display.stage("ANSWER GENERATION", f"{len(queries)} candidates")
        display.start_spinner("Generating answers")
        
        tasks = [
            self._make_llm_call_async(
                query,
                temperature,
                model_name,
                thinking_level=run_thinking["ANSWER"] if run_thinking else None
            )
            for query in queries
        ]
        
        answers = await asyncio.gather(*tasks)
        if CONFIG.get("DEBUG"):
            empty_idxs = [i + 1 for i, ans in enumerate(answers) if not ans or not ans.strip()]
            if empty_idxs:
                self._debug(f"    Empty responses at index: {empty_idxs}")
        display.stop_spinner(f"Generated {len(answers)} candidate answers")
        return answers

    async def run_evaluation_stage_async(self, evaluation_queries: List[str], answers: List[str], model_name: str, temperature: float, run_thinking: dict = None) -> List[Tuple[float, str, str]]:
        """
        Stage 3: Score each answer on a 0-10 scale.
        
        Each answer is evaluated against its corresponding query to determine
        how well it addresses the question/task.
        
        Args:
            evaluation_queries: Queries to evaluate against (one per answer)
                - Standard mode: All are the original user query
                - Creative mode: Each is the improved query that generated that answer
            answers: List of answers to evaluate
            model_name: Gemini model to use for evaluation
            temperature: Low temperature recommended for consistent scoring
            run_thinking: Dict of thinking levels for Gemini 3 models
            
        Returns:
            List of (score, answer, query_used) tuples, where score is 0.0-10.0
        """
        display.stage("EVALUATION", f"{len(answers)} candidates")
        display.start_spinner("Scoring answers")
        
        tasks = [
            self._make_llm_call_async(
                PROMPTS["EVALUATION"].format(query=query, answer=ans),
                temperature,
                model_name,
                thinking_level=run_thinking["EVALUATION"] if run_thinking else None
            ) for query, ans in zip(evaluation_queries, answers)
        ]
        
        scores_text = await asyncio.gather(*tasks)
        
        # Parse numeric scores from LLM responses
        results = []
        parse_failures = 0
        for i, (score_str, answer, query) in enumerate(zip(scores_text, answers, evaluation_queries)):
            try:
                if CONFIG.get("DEBUG"):
                    self._debug(f"    Score {i+1}: '{score_str[:30]}' (len={len(answer)})")
                
                # Extract first numeric value from response (handles "8.5", "Score: 8.5", etc.)
                match = re.search(r"(\d+\.?\d*)", score_str)
                if match:
                    score = float(match.group(1))
                else:
                    raise ValueError("No number found")
                
                # Clamp to valid range
                score = max(0.0, min(10.0, score))
            except (ValueError, TypeError):
                display.warn(f"Score parse failed for answer {i+1}, defaulting to 0.0")
                parse_failures += 1
                score = 0.0
            
            results.append((score, answer, query))

        display.stop_spinner(f"Evaluated {len(answers)} candidates")
        
        if CONFIG.get("DEBUG"):
            if parse_failures:
                self._debug(f"    Parse failures: {parse_failures}/{len(answers)}")
            if all(score == 0.0 for score, _, _ in results):
                self._debug("    All scores 0.0 - tie-breaker will select")

        return results

    async def _run_tiebreaker_stage_async(self, original_query: str, tied_answers: List[str], model_name: str, temperature: float, run_thinking: dict = None) -> str:
        """
        Stage 4 (conditional): Break ties using ELO-style round-robin tournament.
        
        When multiple answers share the top score, this stage runs head-to-head
        comparisons between all tied answers. Each pair is compared once in each
        direction (A vs B, then B vs A) to reduce order bias.
        
        Args:
            original_query: The user's original query (used for all comparisons)
            tied_answers: List of answers that share the top score
            model_name: Gemini model to use for comparisons
            temperature: Low temperature recommended for consistent judging
            run_thinking: Dict of thinking levels for Gemini 3 models
        
        Returns:
            The answer with the most tournament wins
        """
        num_tied = len(tied_answers)
        display.stage("TIE-BREAKER TOURNAMENT", f"{num_tied} contenders")

        if num_tied < 2:
            return tied_answers[0]

        # Index answers for tracking
        answers_map = {i: answer for i, answer in enumerate(tied_answers)}
        matchups = []
        tasks = []

        # Create all pairwise matchups (both directions to reduce position bias)
        for i in answers_map:
            for j in answers_map:
                if i == j:
                    continue
                
                matchups.append((i, j))
                tasks.append(self._make_llm_call_async(
                    PROMPTS["TIE_BREAKER"].format(
                        original_query=original_query,
                        answer_a=answers_map[i],
                        answer_b=answers_map[j]
                    ),
                    temperature,
                    model_name,
                    thinking_level=run_thinking["TIE_BREAKER"] if run_thinking else None
                ))

        display.start_spinner(f"Running {len(matchups)} matchups")
        
        # Execute all matchups concurrently
        results = await asyncio.gather(*tasks)

        # Tally wins for each answer
        elo_scores = {i: 0 for i in answers_map.keys()}
        invalid_responses = 0
        for matchup, winner_char in zip(matchups, results):
            competitor_a_idx, competitor_b_idx = matchup
            winner_char_raw = winner_char.strip()
            winner_char_upper = winner_char_raw.upper()
            
            # Find the first occurrence of A or B to handle verbose responses
            # e.g., "The better response is **A**..." should pick A
            # e.g., "B is better, although A had merits..." should pick B (first mention)
            pos_a = winner_char_upper.find('A')
            pos_b = winner_char_upper.find('B')
            
            winner = None
            if pos_a >= 0 and (pos_b < 0 or pos_a < pos_b):
                winner = 'A'
                elo_scores[competitor_a_idx] += 1
            elif pos_b >= 0:
                winner = 'B'
                elo_scores[competitor_b_idx] += 1
            
            if winner:
                if CONFIG.get("DEBUG"):
                    # Truncate verbose responses in debug output
                    display_raw = winner_char_raw[:40] + "..." if len(winner_char_raw) > 40 else winner_char_raw
                    self._debug(f"    {competitor_a_idx+1} vs {competitor_b_idx+1} -> {winner}")
            else:
                invalid_responses += 1
                if CONFIG.get("DEBUG"):
                    self._debug(f"    {competitor_a_idx+1} vs {competitor_b_idx+1} -> INVALID")

        # Build sorted results
        elo_results = []
        for i, total_score in elo_scores.items():
            elo_results.append((total_score, i))
        elo_results.sort(key=lambda x: x[0], reverse=True)

        display.stop_spinner(f"Tournament complete: {len(matchups)} matchups")
        
        if invalid_responses > 0:
            display.warn(f"{invalid_responses}/{len(matchups)} invalid matchup responses")
        
        # Determine winner (handle ties at top)
        if len(elo_results) > 1 and elo_results[0][0] == elo_results[1][0]:
            top_elo_score = elo_results[0][0]
            elo_winners = [item for item in elo_results if item[0] == top_elo_score]
            display.warn(f"Tournament tie ({len(elo_winners)} answers with {top_elo_score} wins) - random selection")
            _, winning_index = random.choice(elo_winners)
        else:
            _, winning_index = elo_results[0]
        
        # Display tournament bracket
        standings = [(rank, idx, wins) for rank, (wins, idx) in enumerate(elo_results, 1)]
        display.tournament_bracket(standings, winning_index)
        
        winner_answer = answers_map[winning_index]
        return winner_answer

    async def run_overdrive_generation_stage_async(self, initial_query: str, previous_best_answer: str, model_name: str, temperature: float, run_thinking: dict = None, creative_query: str = None, code_mode: bool = False) -> List[str]:
        """
        Stage 5 (optional): Iteratively refine the best answer through critique.
        
        Generates multiple improved versions of the previous best answer by
        asking the LLM to critique and substantively improve upon it.
        
        Args:
            initial_query: The user's original query (for context)
            previous_best_answer: The best answer from the previous cycle to improve
            model_name: Gemini model to use for refinement
            temperature: Sampling temperature for generating variations
            run_thinking: Dict of thinking levels for Gemini 3 models
            creative_query: In creative mode, the improved query that produced the answer
                           (provides additional context for refinement)
            code_mode: If True, adds a maintenance change and a new feature per iteration
        
        Returns:
            List of refined answer variations
        """
        display.stage("OVERDRIVE REFINEMENT", f"{CONFIG['NUM_PARALLEL_CALLS']} variants")
        display.start_spinner("Critiquing and rewriting")
        
        # Select prompt based on creative/code mode
        if code_mode:
            if creative_query and creative_query != initial_query:
                prompt_template = PROMPTS["OVERDRIVE_CODE_CREATIVE"]
            else:
                prompt_template = PROMPTS["OVERDRIVE_CODE_STANDARD"]
        else:
            if creative_query and creative_query != initial_query:
                prompt_template = PROMPTS["OVERDRIVE_CREATIVE"]
            else:
                prompt_template = PROMPTS["OVERDRIVE_STANDARD"]
        
        tasks = [
            self._make_llm_call_async(
                prompt_template.format(
                    initial_query=initial_query, 
                    previous_best_answer=previous_best_answer,
                    creative_query=creative_query or ""
                ),
                temperature,
                model_name,
                thinking_level=run_thinking["IMPROVEMENT"] if run_thinking else None
            ) for _ in range(CONFIG['NUM_PARALLEL_CALLS'])
        ]
        
        new_answers = await asyncio.gather(*tasks)
        new_answers = [ans for ans in new_answers if ans]
        
        display.stop_spinner(f"Generated {len(new_answers)} refined candidates")
        return new_answers

    async def run(self, initial_query: str, overdrive_cycles: int = 0, comparison_mode: bool = False, creative_mode: bool = False, code_mode: bool = False, output_dir: str = None):
        """
        Execute the full query pipeline.
        
        Orchestrates all pipeline stages:
        1. Initial cycle: improve query -> generate answers -> evaluate -> select best
        2. Overdrive cycles (if enabled): refine best answer -> re-evaluate -> select best
        
        Args:
            initial_query: The user's query to process
            overdrive_cycles: Number of refinement cycles (0-3)
            comparison_mode: If True, runs 3 overdrive cycles and returns all results
            creative_mode: If True, evaluates answers against improved queries
                          (allows creative drift from original intent)
            code_mode: If True, uses code-focused overdrive prompts
            output_dir: Directory for saving results incrementally (comparison mode)
        
        Returns:
            - comparison_mode=True: Dict mapping level names to {answer, score}
            - comparison_mode=False: Tuple of (best_answer, best_score)
        """
        # -------------------------------------------------------------------------
        # Configuration Setup
        # -------------------------------------------------------------------------
        
        # Comparison mode always runs full 3 overdrive cycles
        if comparison_mode:
            overdrive_cycles = 3
        
        # Use configuration settings
        run_models = CONFIG["MODELS"]
        run_temps = CONFIG["TEMPERATURES"]
        run_thinking = CONFIG["THINKING_LEVELS"]
        
        # Build mode description for logging
        mode_parts = []
        if creative_mode:
            mode_parts.append("Creative")
        if code_mode:
            mode_parts.append("Code")
        mode_str = " + ".join(mode_parts) if mode_parts else "Standard"
        
        display.header("KEYHOLE PIPELINE")
        display.status(f"Mode: {mode_str}")
        display.status(f"Model: {run_models['ANSWER_GENERATION']}")
        display.status(f"Thinking: {run_thinking['ANSWER']}")

        # Track best results across all cycles
        best_overall_answer = ""
        best_overall_score = -1.0
        best_overall_query = initial_query  # For creative mode: track which query produced the best answer
        
        # Comparison mode collects results from each stage
        comparison_results = {} if comparison_mode else None
        
        # Code mode and comparison mode both save results incrementally
        save_incrementally = comparison_mode or (code_mode and output_dir is not None)

        # -------------------------------------------------------------------------
        # Main Pipeline Loop (Initial + Overdrive Cycles)
        # -------------------------------------------------------------------------
        
        for i in range(overdrive_cycles + 1):
            is_overdrive = i > 0
            answers = []
            evaluation_queries = []  # Queries to evaluate each answer against

            # -----------------------------------------------------------------
            # Overdrive Cycles: Refine the previous best answer
            # -----------------------------------------------------------------
            if is_overdrive:
                display.subheader(f"OVERDRIVE CYCLE {i}/{overdrive_cycles}", "~")
                if not best_overall_answer:
                    display.error("No previous answer to improve upon")
                    continue
                
                answers = await self.run_overdrive_generation_stage_async(
                    initial_query,
                    best_overall_answer,
                    run_models["IMPROVEMENT"],
                    run_temps["IMPROVEMENT"],
                    run_thinking,
                    creative_query=best_overall_query if creative_mode else None,
                    code_mode=code_mode
                )
                # In overdrive, evaluate against initial query (normal) or the best query from previous cycle (creative)
                if creative_mode:
                    evaluation_queries = [best_overall_query] * len(answers)
                else:
                    evaluation_queries = [initial_query] * len(answers)
            # -----------------------------------------------------------------
            # Initial Cycle: Improve query -> Generate answers
            # -----------------------------------------------------------------
            else:
                display.subheader("INITIAL GENERATION CYCLE", "=")
                improved_queries = await self.run_improvement_stage_async(
                    initial_query,
                    run_models["IMPROVEMENT"],
                    run_temps["IMPROVEMENT"],
                    run_thinking
                )
                if not improved_queries:
                    display.error("No improved queries were generated")
                    continue

                answers = await self.run_answer_generation_stage_async(
                    improved_queries,
                    run_models["ANSWER_GENERATION"],
                    run_temps["ANSWER"],
                    run_thinking
                )
                # In creative mode, evaluate each answer against its improved query
                # In normal mode, evaluate all answers against the original query
                if creative_mode:
                    evaluation_queries = improved_queries
                else:
                    evaluation_queries = [initial_query] * len(answers)

            if not answers:
                display.error("No answers were generated")
                continue

            # -----------------------------------------------------------------
            # Evaluation and Selection
            # -----------------------------------------------------------------
            scored_answers = await self.run_evaluation_stage_async(
                evaluation_queries, 
                answers,
                run_models["EVALUATION"],
                run_temps["EVALUATION"],
                run_thinking
            )
            if not scored_answers:
                display.error("No answers were evaluated")
                continue

            scored_answers.sort(key=lambda x: x[0], reverse=True)

            if CONFIG.get("DEBUG"):
                scores_list = [f"{score:.1f}" for score, _, _ in scored_answers]
                self._debug(f"    Scores: {' | '.join(scores_list)}")
            
            top_score = scored_answers[0][0]
            top_scorers = [(ans, query) for score, ans, query in scored_answers if score == top_score]

            cycle_best_answer = ""
            cycle_best_query = initial_query
            cycle_best_score = top_score

            # If multiple answers tied for top score, run tournament to select winner
            if len(top_scorers) > 1:
                top_scorer_answers = [ans for ans, _ in top_scorers]
                cycle_best_answer = await self._run_tiebreaker_stage_async(
                    initial_query, 
                    top_scorer_answers,
                    run_models["TIE_BREAKER"],
                    run_temps["TIE_BREAKER"],
                    run_thinking
                )
                # Find the query that corresponds to the winning answer
                for ans, query in top_scorers:
                    if ans == cycle_best_answer:
                        cycle_best_query = query
                        break
            else:
                cycle_best_answer = scored_answers[0][1]
                cycle_best_query = scored_answers[0][2]

            display.success(f"Cycle {i+1} complete | Best score: {cycle_best_score:.1f}/10")

            # Save result for comparison mode or code mode
            level_name = "no_overdrive" if i == 0 else f"overdrive_{i}"
            
            if comparison_mode:
                comparison_results[level_name] = {
                    "answer": cycle_best_answer,
                    "score": cycle_best_score
                }
            
            # Save immediately if output_dir is provided (comparison mode or code mode)
            if save_incrementally and output_dir:
                await save_result_to_file(
                    self, output_dir, level_name, i,
                    cycle_best_answer, cycle_best_score,
                    initial_query, creative_mode, code_mode
                )
            elif comparison_mode:
                display.status(f"Captured {level_name} | score: {cycle_best_score:.1f}", Display.SYM_BULLET)

            if cycle_best_score >= best_overall_score:
                best_overall_score = cycle_best_score
                best_overall_answer = cycle_best_answer
                best_overall_query = cycle_best_query

        # Clean up markdown artifacts from final answer
        cleaned_answer = extract_code_from_markdown(best_overall_answer)
        
        display.header("PIPELINE COMPLETE")
        display.success(f"Final Score: {best_overall_score:.1f}/10")
        print()
        display.divider(Display.BOX_H)
        print(cleaned_answer)
        display.divider(Display.BOX_H)
        
        if comparison_mode:
            return comparison_results
        return cleaned_answer, best_overall_score


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

async def save_result_to_file(pipeline: 'QueryPipeline', output_dir: str, level_name: str, level_idx: int, 
                              answer: str, score: float, initial_query: str, creative_mode: bool, code_mode: bool):
    """
    Save a single pipeline result to disk.
    
    Creates two files per result:
    - {level_name}_meta.txt: Metadata (query, score, settings)
    - {level_name}.{ext}: The actual answer content (extension auto-detected)
    
    Args:
        pipeline: QueryPipeline instance (for file extension detection)
        output_dir: Directory to save files in
        level_name: Result identifier (e.g., "no_overdrive", "overdrive_1")
        level_idx: Numeric overdrive level (0 = initial)
        answer: The answer content to save
        score: The evaluation score
        initial_query: The original user query
        creative_mode: Whether creative mode was enabled
        code_mode: Whether code mode was enabled
    """
    # Extract actual content from markdown wrappers if present
    cleaned_answer = extract_code_from_markdown(answer) if answer else ""
    
    # Detect file extension based on cleaned content
    ext = await detect_file_extension(pipeline, cleaned_answer) if cleaned_answer else ".txt"
    
    # Save metadata file
    meta_file = os.path.join(output_dir, f"{level_name}_meta.txt")
    with open(meta_file, 'w', encoding='utf-8') as f:
        f.write(f"Query: {initial_query}\n")
        f.write(f"Overdrive Level: {level_idx}\n")
        f.write(f"Score: {score:.2f}\n")
        f.write(f"Model: {CONFIG['MODELS']['ANSWER_GENERATION']}\n")
        f.write(f"Creative Mode: {creative_mode}\n")
        f.write(f"Code Mode: {code_mode}\n")
        f.write(f"Content Type: {ext}\n")
    
    # Save content file with detected extension (using cleaned content)
    content_file = os.path.join(output_dir, f"{level_name}{ext}")
    with open(content_file, 'w', encoding='utf-8') as f:
        f.write(cleaned_answer if cleaned_answer else "[No answer generated]")
    
    display.status(f"Saved: {level_name}{ext} (score: {score:.1f})", Display.SYM_CHECK)


def sanitize_folder_name(name: str) -> str:
    """
    Sanitize a string for use as a folder name.
    
    Removes/replaces characters that are invalid in Windows/Unix paths,
    converts spaces to underscores, and limits length.
    
    Args:
        name: The raw folder name to sanitize
    
    Returns:
        A safe, valid folder name (max 50 characters)
    """
    # Remove characters invalid in Windows paths: < > : " / \ | ? *
    sanitized = re.sub(r'[<>:"/\\|?*]', '', name)
    sanitized = sanitized.replace(' ', '_')
    sanitized = sanitized.strip().strip('.')
    
    # Fallback for empty result
    if not sanitized:
        sanitized = "output"
    
    return sanitized[:50]


async def generate_folder_name(pipeline: 'QueryPipeline', prompt: str) -> str:
    """
    Generate a descriptive folder name for storing results using LLM.
    
    Uses Gemini to analyze the query and create a short, meaningful name
    that captures the essence of the task.
    
    Args:
        pipeline: QueryPipeline instance for making LLM calls
        prompt: The user's query to generate a name for
    
    Returns:
        A sanitized folder name (3-5 words, lowercase, underscores)
    """
    display.start_spinner("Generating folder name")
    result = None
    
    try:
        result = await asyncio.wait_for(
            pipeline._make_llm_call_async(
                PROMPTS["FOLDER_NAME"].format(prompt=prompt),
                temperature=0.3,
                model_name=CONFIG["MODELS"]["IMPROVEMENT"],
                thinking_level=None  # No thinking needed for simple task
            ),
            timeout=CONFIG["TIMEOUTS"]["UTILITY"]
        )
    except asyncio.TimeoutError:
        display.stop_spinner()
        display.warn("Folder name generation timed out; using fallback")
    except Exception as e:
        display.stop_spinner()
        display.warn(f"Folder name generation failed: {e}")
    else:
        display.stop_spinner()
    
    if result:
        # Clean up the result
        folder_name = result.strip().lower()
        folder_name = sanitize_folder_name(folder_name)
        display.success(f"Output folder: {folder_name}")
        return folder_name
    
    # Fallback to first three words
    cleaned = re.sub(r'[^\w\s]', '', prompt)
    words = cleaned.split()[:3]
    fallback = '_'.join(words).lower() if words else "output"
    display.status(f"Using fallback name: {fallback}")
    return sanitize_folder_name(fallback)


async def detect_file_extension(pipeline: 'QueryPipeline', content: str) -> str:
    """
    Auto-detect the appropriate file extension for content using LLM analysis.
    
    Analyzes a sample of the content to determine if it's primarily code
    (returning the language-specific extension) or text (returning .txt).
    
    Args:
        pipeline: QueryPipeline instance for making LLM calls
        content: The content to analyze
    
    Returns:
        File extension including dot (e.g., ".py", ".js", ".txt")
    """
    # Short/empty content defaults to plain text
    if not content or len(content.strip()) < 10:
        return ".txt"
    
    # Sample first 2000 chars (sufficient for language detection)
    sample = content[:2000] if len(content) > 2000 else content
    
    try:
        result = await asyncio.wait_for(
            pipeline._make_llm_call_async(
                PROMPTS["FILE_EXTENSION"].format(sample=sample),
                temperature=0.1,
                model_name=CONFIG["MODELS"]["IMPROVEMENT"],
                thinking_level=None
            ),
            timeout=CONFIG["TIMEOUTS"]["UTILITY"]
        )
        
        if result:
            # Clean up and validate the extension
            ext = result.strip().lower()
            # Ensure it starts with a dot
            if not ext.startswith('.'):
                ext = '.' + ext
            # Validate it's a reasonable extension (alphanumeric, 1-10 chars after dot)
            if re.match(r'^\.[a-z0-9]{1,10}$', ext):
                return ext
    except asyncio.TimeoutError:
        display.warn("File extension detection timed out; defaulting to .txt")
    except Exception as e:
        display.warn(f"File extension detection failed: {e}")
    
    return ".txt"


async def run_code_mode(pipeline: 'QueryPipeline', initial_query: str, overdrive_cycles: int = 0, creative_mode: bool = False):
    """
    Run pipeline in code mode with automatic file saving at each stage.
    
    Creates a dedicated output folder and saves results incrementally,
    allowing inspection of outputs at each overdrive level.
    
    Args:
        pipeline: Initialized QueryPipeline instance
        initial_query: The user's query to process
        overdrive_cycles: Number of overdrive refinement cycles (0-3)
        creative_mode: If True, enables creative evaluation mode
    """
    # Generate folder name using LLM
    folder_name = await generate_folder_name(pipeline, initial_query)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, folder_name)
    
    os.makedirs(output_dir, exist_ok=True)
    
    mode_parts = ["Code"]
    if creative_mode:
        mode_parts.append("Creative")
    mode_str = " + ".join(mode_parts)
    
    display.header(f"CODE MODE: {mode_str}")
    display.status(f"Output: {output_dir}")
    display.status(f"Overdrive cycles: {overdrive_cycles}")
    display.status("Saving results at each stage")
    
    # Run pipeline with output_dir so results are saved as we go
    result, final_score = await pipeline.run(
        initial_query,
        overdrive_cycles=overdrive_cycles,
        comparison_mode=False,
        creative_mode=creative_mode,
        code_mode=True,
        output_dir=output_dir
    )
    
    # Save final summary
    summary_file = os.path.join(output_dir, "code_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(f"Code Generation Summary\n")
        f.write(f"{'='*50}\n")
        f.write(f"Query: {initial_query}\n")
        f.write(f"Model: {CONFIG['MODELS']['ANSWER_GENERATION']}\n")
        f.write(f"Creative Mode: {creative_mode}\n")
        f.write(f"Overdrive Cycles: {overdrive_cycles}\n")
        f.write(f"Final Score: {final_score:.2f}\n")
    
    display.success(f"All results saved to: {output_dir}")


async def run_comparison_mode(pipeline: 'QueryPipeline', initial_query: str, creative_mode: bool = False, code_mode: bool = False):
    """
    Run pipeline in comparison mode, capturing and saving results at each overdrive level.
    
    Executes the full pipeline with 3 overdrive cycles, saving results incrementally
    to prevent data loss on timeouts. Creates a dedicated output folder with:
    - Individual result files for each level (no_overdrive, overdrive_1, 2, 3)
    - Metadata files with scores and settings
    - A summary file comparing all results
    
    Args:
        pipeline: Initialized QueryPipeline instance
        initial_query: The user's query to process
        creative_mode: If True, enables creative evaluation mode
        code_mode: If True, enables code-focused overdrive prompts
    """
    # Generate folder name using LLM FIRST, before running the pipeline
    folder_name = await generate_folder_name(pipeline, initial_query)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, folder_name)
    
    os.makedirs(output_dir, exist_ok=True)
    mode_parts = []
    if creative_mode:
        mode_parts.append("Creative")
    if code_mode:
        mode_parts.append("Code")
    mode_str = " + ".join(mode_parts) if mode_parts else "Standard"
    
    display.header(f"COMPARISON MODE: {mode_str}")
    display.status(f"Output: {output_dir}")
    display.status("Saving results incrementally")
    
    # Run pipeline with output_dir so results are saved as we go
    results = await pipeline.run(
        initial_query, 
        comparison_mode=True, 
        creative_mode=creative_mode, 
        code_mode=code_mode,
        output_dir=output_dir
    )
    
    if not results:
        display.error("No results captured from comparison run")
        return
    
    # Build level order
    level_order = ["no_overdrive", "overdrive_1", "overdrive_2", "overdrive_3"]
    
    # Save summary file at the end
    summary_file = os.path.join(output_dir, "comparison_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(f"Comparison Summary\n")
        f.write(f"{'='*50}\n")
        f.write(f"Query: {initial_query}\n")
        f.write(f"Model: {CONFIG['MODELS']['ANSWER_GENERATION']}\n")
        f.write(f"Creative Mode: {creative_mode}\n")
        f.write(f"Code Mode: {code_mode}\n\n")
        f.write("Results:\n")
        f.write("-" * 30 + "\n")
        
        for level_name in level_order:
            if level_name in results:
                f.write(f"{level_name}: Score {results[level_name]['score']:.2f}\n")
        
        # Find best result
        if results:
            best_level = max(results.items(), key=lambda x: x[1]['score'])
            f.write(f"\nBest Result: {best_level[0]} (Score: {best_level[1]['score']:.2f})\n")
    
    display.header("COMPARISON COMPLETE")
    display.success(f"Results saved to: {output_dir}")
    
    # Print summary with visual score bars
    print()
    display.subheader("SCORE SUMMARY")
    for level_name in level_order:
        if level_name in results:
            score = results[level_name]['score']
            bar_len = int(score * 2)  # Scale 0-10 to 0-20
            bar = Display.SYM_PROGRESS * bar_len + "." * (20 - bar_len)
            print(f"  {level_name:<15} [{bar}] {score:.1f}")
    
    if results:
        best_level = max(results.items(), key=lambda x: x[1]['score'])
        print()
        display.success(f"Best: {best_level[0]} (Score: {best_level[1]['score']:.1f}/10)")


# =============================================================================
# ENTRY POINT
# =============================================================================

async def main():
    """
    Interactive CLI entry point for the Keyhole pipeline.
    
    Prompts user for:
    - Query text
    - Overdrive level (0-3) or comparison mode ('c')
    - Creative mode toggle (y/n)
    - Code mode toggle (y/n)
    """
    try:
        # ASCII art header
        print()
        print("  " + Display.BOX_H * 40)
        print("       K E Y H O L E   P I P E L I N E")
        print("       Multi-stage LLM Query Processor")
        print("  " + Display.BOX_H * 40)
        print()
        
        pipeline = QueryPipeline()
        
        # Get query from user
        print(f"\n{Display.SYM_ARROW} Enter your query:")
        initial_query = input("  > ")

        # Get overdrive configuration
        print(f"\n{Display.SYM_ARROW} Overdrive cycles (0=none, 1-3=cycles, c=compare):")
        while True:
            try:
                overdrive_str = input("  > ").lower().strip()
                if overdrive_str == 'c':
                    overdrive_cycles = 'compare'
                    display.status("Comparison mode selected")
                    break
                overdrive_cycles = int(overdrive_str)
                if 0 <= overdrive_cycles <= 3:
                    display.status(f"Overdrive: {overdrive_cycles} cycle(s)")
                    break
                else:
                    display.warn("Enter 0-3 or 'c'")
            except ValueError:
                display.warn("Invalid input")

        # Creative mode: evaluate against improved queries (allows more drift)
        print(f"\n{Display.SYM_ARROW} Creative mode? (y/n, default: n):")
        creative_input = input("  > ").lower().strip()
        creative_mode = creative_input in ('y', 'yes')
        if creative_mode:
            display.status("Creative mode: ON (drift allowed)")

        # Code mode: specialized prompts for code generation tasks
        print(f"\n{Display.SYM_ARROW} Code mode? (y/n, default: n):")
        code_input = input("  > ").lower().strip()
        code_mode = code_input in ('y', 'yes')
        if code_mode:
            display.status("Code mode: ON")

        print()
        display.divider("=")
        
        # Execute the appropriate pipeline mode
        if overdrive_cycles == 'compare':
            await run_comparison_mode(pipeline, initial_query, creative_mode=creative_mode, code_mode=code_mode)
        elif code_mode:
            # Code mode always saves files at each stage
            await run_code_mode(pipeline, initial_query, overdrive_cycles=overdrive_cycles, creative_mode=creative_mode)
        else:
            await pipeline.run(initial_query, overdrive_cycles, creative_mode=creative_mode, code_mode=code_mode)

    except KeyboardInterrupt:
        print()
        display.warn("Pipeline interrupted")
    except Exception as e:
        display.error(f"Unexpected error: {e}")

if __name__ == "__main__":
    asyncio.run(main())