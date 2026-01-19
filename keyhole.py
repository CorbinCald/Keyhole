import os
import asyncio
import re
import random
from typing import List, Tuple

from google import genai
from google.genai import types
from dotenv import load_dotenv

# Configuration
CONFIG = {
    "NUM_PARALLEL_CALLS": 7,
    "DEBUG": True,

    # Model Configuration Per Stage
    "MODELS": {
        # For rewriting the initial query and for overdrive cycles.
        "IMPROVEMENT": "gemini-2.5-pro",

        # For generating the main answers from the improved queries.
        "ANSWER_GENERATION": "gemini-2.5-flash",

        # For scoring answers. Should be a powerful, analytical model.
        "EVALUATION": "gemini-2.5-pro",

        # For head-to-head comparison in case of a tie.
        "TIE_BREAKER": "gemini-2.5-pro",
    },

    "TEMPERATURES": {
        "IMPROVEMENT": 1.1,    # Higher for creative query variations
        "ANSWER": 1,       # Standard for generating content
        "EVALUATION": 0.1,   # Lower for deterministic, consistent scoring
        "TIE_BREAKER": 0.1,  # Lower for deterministic head-to-head comparison
    },

    # Thinking Level Configuration (Gemini 3 Only)
    "THINKING_LEVELS": {
        "IMPROVEMENT": "HIGH",
        "ANSWER": "HIGH",
        "EVALUATION": "HIGH",
        "TIE_BREAKER": "HIGH",
    },
    
    # Timeout and Retry Configuration
    "TIMEOUTS": {
        "DEFAULT": 300,      # Default timeout in seconds (5 minutes)
        "PRO_MODEL": 300,    # Longer timeout for Pro models (5 minutes)
    },
    "RETRY": {
        "MAX_ATTEMPTS": 3,           # Maximum retry attempts
        "BASE_DELAY": 2,             # Base delay in seconds
        "MAX_DELAY": 30,             # Maximum delay between retries
        "EXPONENTIAL_BASE": 2,       # Exponential backoff multiplier
    }
}


class QueryPipeline:
    """
    A pipeline to ingest a query, improve it, generate answers,
    evaluate them, break ties, and return the best one.
    """
    def __init__(self):
        """Initializes the Gemini client."""
        try:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            debug_env = os.getenv("KEYHOLE_DEBUG", "")
            if debug_env:
                CONFIG["DEBUG"] = debug_env.lower() in ("1", "true", "yes")
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable not found.")

            self.client = genai.Client(api_key=api_key)
            
            # Create model instances on-the-fly for async calls
            # with specific temperatures, so no default model is needed here.
            print("Gemini client configured successfully.")

        except Exception as e:
            print(f"[ERROR] Error during initialization: {e}")
            raise

    def _debug(self, message: str):
        """Conditional debug logging."""
        if CONFIG.get("DEBUG"):
            print(message)

    async def _make_llm_call_async(self, prompt: str, temperature: float, model_name: str, thinking_level: str = None) -> str:
        """
        A helper function to make a single asynchronous call to the Gemini API
        using a specified model. Includes timeout handling and retry logic with
        exponential backoff.
        """
        # Determine timeout based on model type
        is_pro_model = "pro" in model_name.lower()
        timeout = CONFIG["TIMEOUTS"]["PRO_MODEL"] if is_pro_model else CONFIG["TIMEOUTS"]["DEFAULT"]
        
        retry_config = CONFIG["RETRY"]
        max_attempts = retry_config["MAX_ATTEMPTS"]
        base_delay = retry_config["BASE_DELAY"]
        max_delay = retry_config["MAX_DELAY"]
        exp_base = retry_config["EXPONENTIAL_BASE"]
        
        last_error = None
        
        for attempt in range(max_attempts):
            try:
                config_params = {"temperature": temperature}
                
                # Apply thinking config only for Gemini 3 models
                if "gemini-3" in model_name.lower() and thinking_level:
                    config_params["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

                # Wrap the API call with a timeout
                response = await asyncio.wait_for(
                    self.client.aio.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**config_params)
                    ),
                    timeout=timeout
                )
                
                # Helper to extract text and avoid warnings about non-text parts (like thought_signatures)
                if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
                    return "".join([part.text for part in response.candidates[0].content.parts if part.text]).strip()
                return ""
                
            except asyncio.TimeoutError:
                last_error = f"Timeout after {timeout}s"
                if attempt < max_attempts - 1:
                    delay = min(base_delay * (exp_base ** attempt), max_delay)
                    print(f"[RETRY] Timeout for '{model_name}' (attempt {attempt + 1}/{max_attempts}). Retrying in {delay:.1f}s...")
                    await asyncio.sleep(delay)
                else:
                    print(f"[WARN] API call timed out for model '{model_name}' after {max_attempts} attempts ({timeout}s timeout)")
                    
            except Exception as e:
                last_error = str(e)
                # Check if it's a retryable error (rate limit, server error, etc.)
                error_str = str(e).lower()
                is_retryable = any(x in error_str for x in ['rate', 'limit', '429', '500', '502', '503', '504', 'timeout', 'overloaded'])
                
                if is_retryable and attempt < max_attempts - 1:
                    delay = min(base_delay * (exp_base ** attempt), max_delay)
                    print(f"[RETRY] Error for '{model_name}' (attempt {attempt + 1}/{max_attempts}): {e}. Retrying in {delay:.1f}s...")
                    await asyncio.sleep(delay)
                else:
                    print(f"[WARN] API call failed for model '{model_name}': {e}")
                    break
        
        return "" # Return empty string on failure

    async def run_improvement_stage_async(self, query: str, model_name: str, temperature: float, run_thinking: dict = None, code_mode: bool = False) -> List[str]:
        """
        Creates and runs query improvement calls in parallel.
        
        If code_mode is True, uses a specialized prompt that requests two focused improvements
        with special care for stability and overall quality.
        """
        print(f"Improving original query ({CONFIG['NUM_PARALLEL_CALLS']} variations)...")
        
        if code_mode:
            prompt_template = (
                "You are improving a code generation request. Your goal is to produce TWO focused improvements "
                "to the original query that will result in more stable, bug-free, and higher-quality outcome."
                "Output format: Write the improved query as a single, cohesive request that incorporates "
                "both focused improvements naturally. Output ONLY the improved query, no explanations.\n\n"
                "ORIGINAL QUERY: '{query}'"
            )
        else:
            prompt_template = (
                "Rewrite the following 'ORIGINAL QUERY' to be more specific, clear, and effective for an AI assistant.\n\n"
                "IMPORTANT: You must preserve the original intent, topic, and any format/output requirements "
                "(e.g., if the query asks for code, HTML, JSON, a specific format, or 'only the code', "
                "your improved version MUST still request that same output format).\n\n"
                "Your output must be ONLY the improved query itself, with no extra text or explanation.\n\n"
                "ORIGINAL QUERY: '{query}'"
            )
        
        tasks = [
            self._make_llm_call_async(
                prompt_template.format(query=query),
                temperature,
                model_name,
                thinking_level=run_thinking["IMPROVEMENT"] if run_thinking else None
            ) for _ in range(CONFIG['NUM_PARALLEL_CALLS'])
        ]
        
        improved_queries_raw = await asyncio.gather(*tasks)
        
        improved_queries = []
        for q_raw in improved_queries_raw:
            if not q_raw:
                continue
            q_stripped = q_raw.strip()
            # Only strip outer quotes if the ENTIRE response is wrapped in them
            if (q_stripped.startswith('"') and q_stripped.endswith('"')) or \
               (q_stripped.startswith("'") and q_stripped.endswith("'")):
                q_stripped = q_stripped[1:-1].strip()
            improved_queries.append(q_stripped)

        # Filter out empty results
        improved_queries = [q for q in improved_queries if q]
        
        print(f"Generated {len(improved_queries)} unique queries.")
        if CONFIG.get("DEBUG"):
            for idx, q in enumerate(improved_queries, 1):
                self._debug(f"[DEBUG] Improved query {idx}: {q[:150]}{'...' if len(q) > 150 else ''}")
        return improved_queries

    async def run_answer_generation_stage_async(self, queries: List[str], model_name: str, temperature: float, run_thinking: dict = None) -> List[str]:
        """
        Generates answers for each improved query in parallel.
        """
        print(f"Generating answers for {len(queries)} variations...")
        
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
                self._debug(f"[DEBUG] Empty answer(s) at index: {empty_idxs}")
        print(f"Generated {len(answers)} answers.")
        return answers

    async def run_evaluation_stage_async(self, evaluation_queries: List[str], answers: List[str], model_name: str, temperature: float, run_thinking: dict = None) -> List[Tuple[float, str, str]]:
        """
        Evaluates each answer against its corresponding query.
        
        Args:
            evaluation_queries: List of queries to evaluate against (one per answer).
                               In normal mode, this is [original_query] * len(answers).
                               In creative mode, this is the improved queries.
            answers: List of answers to evaluate.
            
        Returns:
            List of (score, answer, query_used) tuples.
        """
        print(f"Evaluating {len(answers)} answers...")
        
        prompt_template = (
            "Evaluate how effectively and appropriately the 'Answer' addresses the 'Query'.\n"
            "Provide ONLY a single score from 0.00 (bad) to 10.00 (perfect).\n\n"
            "Query: {query}\n"
            "Answer: {answer}\n\n"
            "Score:"
        )
        
        tasks = [
            self._make_llm_call_async(
                prompt_template.format(query=query, answer=ans),
                temperature,
                model_name,
                thinking_level=run_thinking["EVALUATION"] if run_thinking else None
            ) for query, ans in zip(evaluation_queries, answers)
        ]
        
        scores_text = await asyncio.gather(*tasks)
        
        results = []
        parse_failures = 0
        for i, (score_str, answer, query) in enumerate(zip(scores_text, answers, evaluation_queries)):
            try:
                if CONFIG.get("DEBUG"):
                    self._debug(f"[DEBUG] Raw score for answer {i+1}: '{score_str}' (answer_len={len(answer)})")
                match = re.search(r"(\d+\.?\d*)", score_str)
                if match:
                    score = float(match.group(1))
                else:
                    raise ValueError("No number found")
                score = max(0.0, min(10.0, score)) # Clamp score
            except (ValueError, TypeError):
                print(f"[WARN] Could not parse score for answer {i+1}. Defaulting to 0.0. (Received: '{score_str}')")
                parse_failures += 1
                score = 0.0
            
            results.append((score, answer, query))

        if CONFIG.get("DEBUG"):
            if parse_failures:
                self._debug(f"[DEBUG] Score parse failures: {parse_failures}/{len(answers)}")
            if all(score == 0.0 for score, _, _ in results):
                self._debug("[DEBUG] All scores are 0.0; tie-breaker will choose among all answers.")

        return results

    async def _run_tiebreaker_stage_async(self, original_query: str, tied_answers: List[str], model_name: str, temperature: float, run_thinking: dict = None) -> str:
        """
        Tie-breaker stage using ELO-style matchups.
        """
        num_tied = len(tied_answers)
        print(f"TIE: Initiating tie-breaker for {num_tied} answers...")

        if num_tied < 2:
            return tied_answers[0]

        prompt_template = (
            "Which answer is a better response to the 'Query'?\n"
            "Respond with only the single letter: 'A' or 'B'.\n\n"
            "Original Query: {original_query}\n\n"
            "Answer A: {answer_a}\n\n"
            "Answer B: {answer_b}\n\n"
            "Better Answer (A or B):"
        )

        answers_map = {i: answer for i, answer in enumerate(tied_answers)}
        matchups = []
        tasks = []

        for i in answers_map:
            for j in answers_map:
                if i == j:
                    continue
                
                matchups.append((i, j))
                tasks.append(self._make_llm_call_async(
                    prompt_template.format(
                        original_query=original_query,
                        answer_a=answers_map[i],
                        answer_b=answers_map[j]
                    ),
                    temperature,
                    model_name,
                    thinking_level=run_thinking["TIE_BREAKER"] if run_thinking else None
                ))

        results = await asyncio.gather(*tasks)

        elo_scores = {i: 0 for i in answers_map.keys()}
        invalid_responses = 0
        for matchup, winner_char in zip(matchups, results):
            competitor_a_idx, competitor_b_idx = matchup
            winner_char_raw = winner_char.strip()
            winner_char_upper = winner_char_raw.upper()
            
            if 'A' in winner_char_upper:
                elo_scores[competitor_a_idx] += 1
                if CONFIG.get("DEBUG"):
                    self._debug(f"[DEBUG] Matchup {competitor_a_idx+1} vs {competitor_b_idx+1}: '{winner_char_raw}' -> Answer {competitor_a_idx+1} wins")
            elif 'B' in winner_char_upper:
                elo_scores[competitor_b_idx] += 1
                if CONFIG.get("DEBUG"):
                    self._debug(f"[DEBUG] Matchup {competitor_a_idx+1} vs {competitor_b_idx+1}: '{winner_char_raw}' -> Answer {competitor_b_idx+1} wins")
            else:
                invalid_responses += 1
                if CONFIG.get("DEBUG"):
                    self._debug(f"[DEBUG] Matchup {competitor_a_idx+1} vs {competitor_b_idx+1}: '{winner_char_raw}' -> INVALID (no winner)")

        # Build sorted results
        elo_results = []
        for i, total_score in elo_scores.items():
            elo_results.append((total_score, i))
        elo_results.sort(key=lambda x: x[0], reverse=True)

        # Log tournament standings
        total_matchups = len(matchups)
        print(f"TIE: Tournament complete ({total_matchups} matchups)")
        if invalid_responses > 0:
            print(f"[WARN] {invalid_responses}/{total_matchups} matchups had invalid responses (no winner)")
        
        # Show standings (always in normal mode, more detail in debug)
        print("TIE: Standings:")
        for rank, (wins, idx) in enumerate(elo_results, 1):
            marker = " <-- WINNER" if rank == 1 else ""
            print(f"  #{rank}: Answer {idx+1} with {wins} wins{marker}")
        
        # Determine winner (handle ties at top)
        if len(elo_results) > 1 and elo_results[0][0] == elo_results[1][0]:
            top_elo_score = elo_results[0][0]
            elo_winners = [item for item in elo_results if item[0] == top_elo_score]
            print(f"[WARN] ELO tie at top ({len(elo_winners)} answers with {top_elo_score} wins). Picking randomly.")
            _, winning_index = random.choice(elo_winners)
        else:
            _, winning_index = elo_results[0]
        
        winner_answer = answers_map[winning_index]
        print(f"TIE: Winner is Answer {winning_index+1}.")
        return winner_answer

    async def run_overdrive_generation_stage_async(self, initial_query: str, previous_best_answer: str, model_name: str, temperature: float, run_thinking: dict = None, creative_query: str = None) -> List[str]:
        """
        Critiques and rewrites the best answer during an overdrive cycle.
        
        Args:
            initial_query: The user's original query.
            previous_best_answer: The best answer from the previous cycle.
            creative_query: In creative mode, the improved query that produced the best answer.
                           Used alongside initial_query for context.
        """
        print(f"Overdrive: Critiquing and rewriting best answer...")
        
        if creative_query and creative_query != initial_query:
            # Creative mode: include both original intent and the specific improved query
            prompt_template = """
Critique and rewrite the 'PREVIOUS ANSWER' to better address both the user's original intent and the specific query it was generated from.

Your new version should be more accurate, complete, and insightful.
Do not just rephrase the text; substantively improve it by adding, removing, or restructuring information.

Your final output must be ONLY the new, improved text.

---
ORIGINAL USER INTENT:
{initial_query}
---
SPECIFIC QUERY (improved version that generated this answer):
{creative_query}
---
PREVIOUS ANSWER:
{previous_best_answer}
---
"""
        else:
            prompt_template = """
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
---
"""
        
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
        
        print(f"Generated {len(new_answers)} improved candidates.")
        return new_answers

    async def run(self, initial_query: str, overdrive_cycles: int = 0, comparison_mode: bool = False, creative_mode: bool = False, code_mode: bool = False, output_dir: str = None):
        """
        Runs the full pipeline, including optional Overdrive loops.
        
        If comparison_mode is True, runs with overdrive_cycles=3 and returns
        a dict with results from each stage (no_overdrive, overdrive_1, overdrive_2, overdrive_3).
        
        If creative_mode is True, evaluates answers against the improved query that generated
        them (rather than the original query). This allows more creative drift but may produce
        answers that diverge from the user's original intent.
        
        If code_mode is True, the improvement stage uses a specialized prompt that requests
        two focused improvements with special care for stability and overall code quality.
        
        If output_dir is provided (used with comparison_mode), results are saved incrementally
        to that directory as each stage completes.
        
        Uses Gemini 3.0 Flash for all stages.
        """
        # Force overdrive 3 in comparison mode
        if comparison_mode:
            overdrive_cycles = 3
        
        # Always use Gemini 3.0 mode
        run_models = {k: "gemini-3-flash-preview" for k in CONFIG["MODELS"]}
        run_temps = {k: 1.0 for k in CONFIG["TEMPERATURES"]}
        run_temps["ANSWER"] = 1.0 
        run_thinking = CONFIG["THINKING_LEVELS"]
        mode_parts = []
        if creative_mode:
            mode_parts.append("Creative")
        if code_mode:
            mode_parts.append("Code")
        mode_str = " + ".join(mode_parts) if mode_parts else "Standard"
        print(f"Mode: Gemini 3.0 {mode_str} (Model: gemini-3-flash-preview, Thinking: {run_thinking['ANSWER']})")

        best_overall_answer = ""
        best_overall_score = -1.0
        best_overall_query = initial_query  # Track the query that produced the best answer (for creative mode overdrive)
        
        # For comparison mode: collect results at each stage
        comparison_results = {} if comparison_mode else None

        for i in range(overdrive_cycles + 1):
            is_overdrive = i > 0
            answers = []
            evaluation_queries = []  # Queries to evaluate against (one per answer)

            if is_overdrive:
                print(f"\n--- Overdrive Cycle {i} / {overdrive_cycles} ---")
                if not best_overall_answer:
                    print("[ERROR] No previous answer to improve upon.")
                    continue
                
                answers = await self.run_overdrive_generation_stage_async(
                    initial_query, 
                    best_overall_answer,
                    run_models["IMPROVEMENT"],
                    run_temps["IMPROVEMENT"],
                    run_thinking,
                    creative_query=best_overall_query if creative_mode else None
                )
                # In overdrive, evaluate against initial query (normal) or the best query from previous cycle (creative)
                if creative_mode:
                    evaluation_queries = [best_overall_query] * len(answers)
                else:
                    evaluation_queries = [initial_query] * len(answers)
            else:
                print("\n--- Initial Generation Cycle ---")
                improved_queries = await self.run_improvement_stage_async(
                    initial_query,
                    run_models["IMPROVEMENT"],
                    run_temps["IMPROVEMENT"],
                    run_thinking,
                    code_mode=code_mode
                )
                if not improved_queries:
                    print("[ERROR] No improved queries were generated.")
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
                print("[ERROR] No answers were generated.")
                continue

            scored_answers = await self.run_evaluation_stage_async(
                evaluation_queries, 
                answers,
                run_models["EVALUATION"],
                run_temps["EVALUATION"],
                run_thinking
            )
            if not scored_answers:
                print("[ERROR] No answers were evaluated.")
                continue

            scored_answers.sort(key=lambda x: x[0], reverse=True)

            if CONFIG.get("DEBUG"):
                scored_summary = [(idx + 1, score) for idx, (score, _, _) in enumerate(scored_answers)]
                self._debug(f"[DEBUG] Scored answers (index, score): {scored_summary}")
            
            top_score = scored_answers[0][0]
            top_scorers = [(ans, query) for score, ans, query in scored_answers if score == top_score]

            cycle_best_answer = ""
            cycle_best_query = initial_query
            cycle_best_score = top_score

            if len(top_scorers) > 1:
                # Tie-breaker always uses original query (per requirements)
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

            print(f"Cycle {i+1} complete. Best score: {cycle_best_score:.2f}")

            # Save result for comparison mode
            if comparison_mode:
                level_name = "no_overdrive" if i == 0 else f"overdrive_{i}"
                comparison_results[level_name] = {
                    "answer": cycle_best_answer,
                    "score": cycle_best_score
                }
                # Save immediately if output_dir is provided
                if output_dir:
                    await save_result_to_file(
                        self, output_dir, level_name, i,
                        cycle_best_answer, cycle_best_score,
                        initial_query, creative_mode, code_mode
                    )
                else:
                    print(f"[COMPARISON] Captured {level_name} result (score: {cycle_best_score:.2f})")

            if cycle_best_score >= best_overall_score:
                best_overall_score = cycle_best_score
                best_overall_answer = cycle_best_answer
                best_overall_query = cycle_best_query

        print(f"\n[DONE] Pipeline complete. Final Score: {best_overall_score:.2f}")
        print("-" * 30 + "\n")
        print(best_overall_answer)
        
        if comparison_mode:
            return comparison_results
        return best_overall_answer, best_overall_score


async def save_result_to_file(pipeline: 'QueryPipeline', output_dir: str, level_name: str, level_idx: int, 
                              answer: str, score: float, initial_query: str, creative_mode: bool, code_mode: bool):
    """
    Saves a single result to the output directory with detected file extension.
    Called incrementally as each stage completes.
    """
    # Detect file extension
    ext = await detect_file_extension(pipeline, answer) if answer else ".txt"
    
    # Save metadata file
    meta_file = os.path.join(output_dir, f"{level_name}_meta.txt")
    with open(meta_file, 'w', encoding='utf-8') as f:
        f.write(f"Query: {initial_query}\n")
        f.write(f"Overdrive Level: {level_idx}\n")
        f.write(f"Score: {score:.2f}\n")
        f.write(f"Model: Gemini 3.0 Flash\n")
        f.write(f"Creative Mode: {creative_mode}\n")
        f.write(f"Code Mode: {code_mode}\n")
        f.write(f"Content Type: {ext}\n")
    
    # Save content file with detected extension
    content_file = os.path.join(output_dir, f"{level_name}{ext}")
    with open(content_file, 'w', encoding='utf-8') as f:
        f.write(answer if answer else "[No answer generated]")
    
    print(f"[SAVED] {level_name}{ext} (score: {score:.2f})")


def sanitize_folder_name(name: str) -> str:
    """
    Sanitizes a folder name by removing invalid characters and ensuring it's valid.
    """
    # Remove or replace invalid characters for folder names
    sanitized = re.sub(r'[<>:"/\\|?*]', '', name)
    # Replace spaces with underscores
    sanitized = sanitized.replace(' ', '_')
    # Remove leading/trailing whitespace and dots
    sanitized = sanitized.strip().strip('.')
    # Ensure we have a valid folder name
    if not sanitized:
        sanitized = "output"
    # Limit length to 50 characters
    return sanitized[:50]


async def generate_folder_name(pipeline: 'QueryPipeline', prompt: str) -> str:
    """
    Uses Gemini 3.0 Flash to generate a concise, descriptive folder name for the prompt.
    """
    print("[FOLDER] Generating folder name...")
    
    folder_prompt = f"""Generate a short, descriptive folder name for storing the results of this query.

Requirements:
- Maximum 3-5 words, separated by underscores
- Lowercase only
- No special characters except underscores
- Should capture the essence of what's being requested
- Output ONLY the folder name, nothing else

Query: {prompt}

Folder name:"""
    
    try:
        result = await pipeline._make_llm_call_async(
            folder_prompt,
            temperature=0.3,
            model_name="gemini-3-flash-preview",
            thinking_level=None  # No thinking needed for simple task
        )
        
        if result:
            # Clean up the result
            folder_name = result.strip().lower()
            folder_name = sanitize_folder_name(folder_name)
            print(f"[FOLDER] Generated name: {folder_name}")
            return folder_name
    except Exception as e:
        print(f"[WARN] Failed to generate folder name: {e}")
    
    # Fallback to first three words
    cleaned = re.sub(r'[^\w\s]', '', prompt)
    words = cleaned.split()[:3]
    fallback = '_'.join(words).lower() if words else "output"
    print(f"[FOLDER] Using fallback name: {fallback}")
    return sanitize_folder_name(fallback)


async def detect_file_extension(pipeline: 'QueryPipeline', content: str) -> str:
    """
    Uses Gemini 3.0 Flash to analyze content and determine if it's primarily code,
    returning the appropriate file extension.
    """
    if not content or len(content.strip()) < 10:
        return ".txt"
    
    # Take a sample of the content (first 2000 chars should be enough to detect)
    sample = content[:2000] if len(content) > 2000 else content
    
    detect_prompt = f"""Analyze this content and determine the most appropriate file extension.

If the content is primarily code, return the code's file extension (e.g., .py, .js, .html, .css, .java, .cpp, .ts, .go, .rs, .rb, .php, .swift, .kt, .sql, .sh, .json, .xml, .yaml, .md).

If it's primarily plain text, prose, or a mix without a dominant code type, return .txt

Output ONLY the file extension (including the dot), nothing else.

Content:
```
{sample}
```

File extension:"""
    
    try:
        result = await pipeline._make_llm_call_async(
            detect_prompt,
            temperature=0.1,
            model_name="gemini-3-flash-preview",
            thinking_level=None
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
    except Exception as e:
        print(f"[WARN] Failed to detect file extension: {e}")
    
    return ".txt"


async def run_comparison_mode(pipeline: 'QueryPipeline', initial_query: str, creative_mode: bool = False, code_mode: bool = False):
    """
    Runs a single overdrive 3 pipeline and captures results at each stage
    (no_overdrive, overdrive_1, overdrive_2, overdrive_3), saving each to a file.
    Files are saved incrementally as each stage completes to prevent data loss on timeout.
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
    print(f"\n[COMPARISON MODE - {mode_str}] Output folder: {output_dir}")
    print(f"[COMPARISON MODE] Running pipeline, saving results incrementally...")
    
    # Run pipeline with output_dir so results are saved as we go
    results = await pipeline.run(
        initial_query, 
        comparison_mode=True, 
        creative_mode=creative_mode, 
        code_mode=code_mode,
        output_dir=output_dir
    )
    
    if not results:
        print("[ERROR] No results captured from comparison run.")
        return
    
    # Build level order
    level_order = ["no_overdrive", "overdrive_1", "overdrive_2", "overdrive_3"]
    
    # Save summary file at the end
    summary_file = os.path.join(output_dir, "comparison_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(f"Comparison Summary\n")
        f.write(f"{'='*50}\n")
        f.write(f"Query: {initial_query}\n")
        f.write(f"Model: Gemini 3.0 Flash\n")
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
    
    print(f"\n{'='*50}")
    print("[COMPARISON MODE] Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*50}")
    
    # Print summary
    print("\nScore Summary:")
    for level_name in level_order:
        if level_name in results:
            print(f"  {level_name}: {results[level_name]['score']:.2f}")
    
    if results:
        best_level = max(results.items(), key=lambda x: x[1]['score'])
        print(f"\nBest Result: {best_level[0]} (Score: {best_level[1]['score']:.2f})")


async def main():
    """Main function to run the pipeline."""
    try:
        pipeline = QueryPipeline()
        
        initial_query = input("Please enter your query: ")

        while True:
            try:
                overdrive_str = input("Enable Overdrive Mode? (0 for none, 1-3 for cycles, 'c' for comparison): ").lower().strip()
                if overdrive_str == 'c':
                    overdrive_cycles = 'compare'
                    break
                overdrive_cycles = int(overdrive_str)
                if 0 <= overdrive_cycles <= 3:
                    break
                else:
                    print("Please enter a number between 0 and 3, or 'c' for comparison mode.")
            except ValueError:
                print("Invalid input. Please enter a number (0-3) or 'c' for comparison mode.")

        # Ask about creative mode
        creative_input = input("Enable Creative Mode? (y/n, default: n): ").lower().strip()
        creative_mode = creative_input in ('y', 'yes')
        if creative_mode:
            print("[INFO] Creative Mode enabled: answers will be evaluated against improved queries.")

        # Ask about code mode
        code_input = input("Enable Code Mode? (y/n, default: n): ").lower().strip()
        code_mode = code_input in ('y', 'yes')
        if code_mode:
            print("[INFO] Code Mode enabled")

        if overdrive_cycles == 'compare':
            await run_comparison_mode(pipeline, initial_query, creative_mode=creative_mode, code_mode=code_mode)
        else:
            await pipeline.run(initial_query, overdrive_cycles, creative_mode=creative_mode, code_mode=code_mode)

    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    asyncio.run(main())