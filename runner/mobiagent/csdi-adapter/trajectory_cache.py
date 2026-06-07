"""
Trajectory caching and replay for MobiAgent OpenHarmony execution.

Records completed action sequences keyed by task description + app package.
On repeated similar tasks, the cached sequence is replayed directly without
any LLM decider/grounder calls, cutting latency proportional to step count.

Three similarity matching strategies are provided:

- LexicalMatcher  — stdlib SequenceMatcher + token Jaccard; no API calls.
- LLMMatcher      — calls an OpenAI-compatible LLM to judge semantic similarity;
                    handles synonyms and paraphrases that fool token matching.
- HybridMatcher   — uses lexical scoring as a fast pre-filter and invokes the
                    LLM only for the ambiguous middle range, combining speed
                    with semantic accuracy.
"""

import json
import logging
import os
import re
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from difflib import SequenceMatcher

CACHE_VERSION = 1


# ---------------------------------------------------------------------------
# Lexical helpers (shared across matchers)
# ---------------------------------------------------------------------------

def _token_set(text):
    """Split CJK + ASCII words from text into a lower-cased set."""
    return set(re.findall(r'[\w一-鿿]+', text.lower()))


def text_similarity(text1, text2):
    """Return a lexical similarity score in [0.0, 1.0].

    Combines character-level SequenceMatcher with token-level Jaccard and
    returns the higher of the two scores.  Works for mixed CJK/ASCII text
    without any external dependency.
    """
    if not text1 or not text2:
        return 0.0
    if text1 == text2:
        return 1.0

    seq_ratio = SequenceMatcher(None, text1, text2).ratio()

    t1, t2 = _token_set(text1), _token_set(text2)
    union = t1 | t2
    jaccard = len(t1 & t2) / len(union) if union else 0.0

    return max(seq_ratio, jaccard)


# ---------------------------------------------------------------------------
# Matcher abstraction
# ---------------------------------------------------------------------------

class SimilarityMatcher(ABC):
    """Abstract base for task-description similarity scorers."""

    @abstractmethod
    def score(self, text1, text2) -> float:
        """Return a similarity score in [0.0, 1.0]."""


class LexicalMatcher(SimilarityMatcher):
    """Pure lexical matcher — no API calls, no external dependencies.

    Uses SequenceMatcher + token Jaccard (see ``text_similarity``).
    Fast and deterministic, but cannot handle synonyms or paraphrases.
    """

    def score(self, text1, text2) -> float:
        return text_similarity(text1, text2)


# Prompt template for LLM-based scoring.
# Uses {{ / }} to escape literal braces inside a Python format string.
_LLM_PROMPT = (
    "判断以下两个手机操作任务是否描述了相同的操作目标，"
    "返回一个 0 到 1 之间的相似度分数（JSON 格式）。\n"
    "1 表示目标完全相同，0 表示完全无关。\n\n"
    "任务A：{task1}\n"
    "任务B：{task2}\n\n"
    '请仅返回 JSON，例如：{{"score": 0.9}}'
)


def _parse_score_json(raw):
    """Extract {\"score\": float} from an LLM response string.

    Returns a float in [0.0, 1.0] on success, or None on parse failure.
    """
    for candidate in (raw, raw.strip().strip("```").removeprefix("json").strip()):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and "score" in obj:
                return max(0.0, min(1.0, float(obj["score"])))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    m = re.search(r'"score"\s*:\s*([0-9]*\.?[0-9]+)', raw)
    if m:
        return max(0.0, min(1.0, float(m.group(1))))
    return None


class LLMMatcher(SimilarityMatcher):
    """Judges task similarity by calling an OpenAI-compatible LLM.

    The LLM is asked to return a JSON ``{"score": <0-1>}`` expressing how
    similar two task descriptions are semantically.  This handles synonyms,
    paraphrases, and domain-specific vocabulary that pure token matching
    gets wrong.

    Parameters
    ----------
    client:
        OpenAI-compatible client (e.g. ``planner_client`` from mobiagent.py).
    model:
        Model name to call.
    timeout:
        API call timeout in seconds (default 15).
    pre_filter_threshold:
        Lexical score below which the LLM call is skipped entirely.
        Avoids wasting API calls on obviously unrelated tasks (default 0.3).
    """

    def __init__(self, client, model, timeout=15, pre_filter_threshold=0.3):
        self._client = client
        self._model = model
        self._timeout = timeout
        self._pre_filter = pre_filter_threshold
        self._lexical = LexicalMatcher()
        self._cache: dict = {}  # (text1, text2) → float; avoids duplicate calls

    def score(self, text1, text2) -> float:
        if not text1 or not text2:
            return 0.0
        if text1 == text2:
            return 1.0

        key = (text1, text2)
        if key in self._cache:
            return self._cache[key]

        # Fast pre-filter: skip LLM for clearly unrelated pairs
        lex = self._lexical.score(text1, text2)
        if lex < self._pre_filter:
            self._cache[key] = lex
            return lex

        result = self._call_llm(text1, text2, fallback=lex)
        self._cache[key] = result
        return result

    def _call_llm(self, text1, text2, fallback) -> float:
        prompt = _LLM_PROMPT.format(task1=text1, task2=text2)
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                timeout=self._timeout,
                max_tokens=32,
            )
            raw = (response.choices[0].message.content or "").strip()
            parsed = _parse_score_json(raw)
            if parsed is not None:
                logging.info(
                    f"[LLMMatcher] '{text1[:30]}' ↔ '{text2[:30]}'"
                    f" → {parsed:.3f}  (model={self._model})"
                )
                return parsed
            logging.warning(
                f"[LLMMatcher] Could not parse response {raw!r}, using lexical fallback"
            )
        except Exception as exc:
            logging.warning(f"[LLMMatcher] API call failed: {exc}, using lexical fallback")
        return fallback


class HybridMatcher(SimilarityMatcher):
    """Combines lexical speed with LLM semantic accuracy.

    Decision logic:

    - Lexical score >= ``lexical_shortcircuit`` → clear match; skip LLM.
    - Lexical score <  ``llm_candidate_floor``  → clear miss;  skip LLM.
    - Otherwise                                 → consult LLM for the ambiguous
                                                  middle range.

    This keeps LLM calls to a minimum while still catching semantic matches
    that lexical methods miss (e.g. "调高亮度" vs "把屏幕调亮").

    Parameters
    ----------
    llm_matcher:
        A configured LLMMatcher instance.
    lexical_shortcircuit:
        Lexical score above which the result is accepted without LLM (default 0.95).
    llm_candidate_floor:
        Lexical score below which the pair is rejected without LLM (default 0.35).
    """

    def __init__(self, llm_matcher, lexical_shortcircuit=0.95, llm_candidate_floor=0.35):
        self._llm = llm_matcher
        self._lexical = LexicalMatcher()
        self._shortcircuit = lexical_shortcircuit
        self._floor = llm_candidate_floor

    def score(self, text1, text2) -> float:
        lex = self._lexical.score(text1, text2)

        if lex >= self._shortcircuit:
            logging.debug(f"[HybridMatcher] Lexical shortcircuit score={lex:.3f}")
            return lex

        if lex < self._floor:
            logging.debug(f"[HybridMatcher] Below floor score={lex:.3f}, LLM skipped")
            return lex

        logging.debug(f"[HybridMatcher] Ambiguous score={lex:.3f}, consulting LLM")
        return self._llm.score(text1, text2)


# ---------------------------------------------------------------------------
# Cache store
# ---------------------------------------------------------------------------

class TrajectoryCache:
    """JSON-backed store of successful action trajectories for task replay.

    Parameters
    ----------
    cache_file:
        Path to the persistent JSON file.
    similarity_threshold:
        Minimum matcher score required for a cache hit (default 0.85).
    matcher:
        A SimilarityMatcher instance.  Defaults to LexicalMatcher().
    """

    def __init__(self, cache_file, similarity_threshold=0.85, matcher=None):
        self.cache_file = cache_file
        self.threshold = similarity_threshold
        self.matcher = matcher if matcher is not None else LexicalMatcher()
        self._data = self._load()

    # ------------------------------------------------------------------ I/O

    def _load(self):
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if data.get("version") == CACHE_VERSION:
                    logging.info(
                        f"[TrajectoryCache] Loaded {len(data.get('trajectories', []))}"
                        f" entries from {self.cache_file}"
                    )
                    return data
                logging.warning(
                    f"[TrajectoryCache] Version mismatch in {self.cache_file}, starting fresh"
                )
            except Exception as exc:
                logging.warning(f"[TrajectoryCache] Could not load cache: {exc}")
        return {"version": CACHE_VERSION, "trajectories": []}

    def _flush(self):
        parent = os.path.dirname(self.cache_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.cache_file, "w", encoding="utf-8") as fh:
            json.dump(self._data, fh, ensure_ascii=False, indent=2)

    # ---------------------------------------------------------- public API

    @staticmethod
    def is_successful(actions):
        """Return True when the trajectory ended with a successful done action."""
        return bool(
            actions
            and actions[-1].get("type") == "done"
            and (actions[-1].get("status") or "").lower()
               in ("success", "done", "completed")
        )

    def save_trajectory(self, task_description, app_package, app_name, actions,
                        device_type, screen_size=None):
        """Persist a trajectory.  Only successful ones are stored.

        Returns True when an entry was actually written.
        """
        if not self.is_successful(actions):
            logging.info("[TrajectoryCache] Skipping save — trajectory did not succeed")
            return False

        entry = {
            "id": str(uuid.uuid4()),
            "task_description": task_description,
            "app_package": app_package,
            "app_name": app_name,
            "device_type": device_type,
            "timestamp": datetime.utcnow().isoformat(),
            "screen_size": list(screen_size) if screen_size else None,
            "actions": actions,
        }
        self._data["trajectories"].append(entry)
        self._flush()
        logging.info(
            f"[TrajectoryCache] Saved id={entry['id']}"
            f"  steps={len(actions)}"
            f"  task='{task_description[:60]}'"
        )
        return True

    def find_best_match(self, task_description, app_package=None):
        """Return ``(trajectory, score)`` for the closest cached trajectory.

        Filters by *app_package* when provided.  Returns ``(None, 0.0)`` when
        no entry exceeds the similarity threshold.
        """
        best_traj, best_score = None, 0.0

        for traj in self._data["trajectories"]:
            if app_package and traj.get("app_package") != app_package:
                continue
            score = self.matcher.score(task_description, traj["task_description"])
            if score > best_score:
                best_score, best_traj = score, traj

        if best_traj and best_score >= self.threshold:
            logging.info(
                f"[TrajectoryCache] Hit  score={best_score:.3f}"
                f"  matcher={type(self.matcher).__name__}"
                f"  cached='{best_traj['task_description'][:60]}'"
            )
            return best_traj, best_score

        logging.info(
            f"[TrajectoryCache] Miss  best={best_score:.3f} < threshold={self.threshold}"
            f"  matcher={type(self.matcher).__name__}"
        )
        return None, best_score

    def __len__(self):
        return len(self._data["trajectories"])
