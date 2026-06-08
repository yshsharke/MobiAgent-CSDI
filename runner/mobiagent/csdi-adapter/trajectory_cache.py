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

import copy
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
# Trajectory reviewer (Option C — Hybrid parameter fix)
# ---------------------------------------------------------------------------

def _parse_json_response(raw):
    """Extract the first JSON object from an LLM response string.

    Returns the parsed dict on success, or None on parse failure.
    """
    for candidate in (raw, raw.strip().strip("```").removeprefix("json").strip()):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    m = re.search(r'\{[\s\S]*\}', raw)
    if m:
        try:
            obj = json.loads(m.group())
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return None


class ParameterSubstitutor:
    """Detects changed numeric values between two task descriptions and patches
    them in cached action text fields.

    Two escalation conditions trigger a ``confidence=0.0`` result (meaning: let
    the LLM reviewer decide):

    1. No numeric diffs detected but task descriptions are not near-identical
       (handles name / text substitutions like "写给张三" → "写给李四").
    2. Numeric diffs detected but the old value does not appear in any action
       ``text`` field (the value was selected from a UI list, not typed).
    """

    # \b fails between CJK and digits (both are \w in Unicode mode).
    # Use ASCII-aware lookbehind/lookahead instead.
    _VALUE_RE = re.compile(r'(?<![a-zA-Z_])\d+(?:\.\d+)?%?(?![a-zA-Z0-9_])')

    def try_substitute(self, cached_task, new_task, cached_actions):
        """Return ``(confidence, patched_actions)``.

        confidence 1.0 = substitution succeeded or tasks are near-identical.
        confidence 0.0 = case too complex; caller should escalate to LLM.
        """
        subs = self._diff_values(cached_task, new_task)

        if not subs:
            lex = text_similarity(cached_task, new_task)
            if lex >= 0.98:
                return 1.0, cached_actions
            logging.debug(
                f"[Substitutor] No numeric diffs, lex={lex:.3f} < 0.98, escalating"
            )
            return 0.0, cached_actions

        all_text = ' '.join(str(a.get('text', '')) for a in cached_actions)
        not_found = [old for old in subs if old not in all_text]
        if not_found:
            logging.debug(
                f"[Substitutor] Values {not_found} absent from action text fields, escalating"
            )
            return 0.0, cached_actions

        patched = copy.deepcopy(cached_actions)
        for action in patched:
            if 'text' in action and isinstance(action['text'], str):
                for old, new in subs.items():
                    action['text'] = action['text'].replace(old, new)

        logging.info(f"[Substitutor] Applied substitutions: {subs}")
        return 1.0, patched

    @classmethod
    def _diff_values(cls, cached_task, new_task):
        """Build {old_value: new_value} map from positionally-differing numeric tokens."""
        old_vals = cls._VALUE_RE.findall(cached_task)
        new_vals = cls._VALUE_RE.findall(new_task)

        if old_vals == new_vals:
            return {}

        if len(old_vals) != len(new_vals):
            return {}

        diffs = {}
        for old, new in zip(old_vals, new_vals):
            if old != new:
                if old in diffs and diffs[old] != new:
                    return {}  # Same old value maps to two different new values — ambiguous
                diffs[old] = new
        return diffs


_REVIEW_PROMPT = (
    "你是一个移动端操作轨迹验证助手。\n\n"
    "【已缓存任务】：{cached_task}\n"
    "【新任务】：{new_task}\n"
    "【缓存的动作序列】：\n{actions_json}\n\n"
    "请判断能否将上述动作序列用于完成新任务，仅返回以下三种 JSON 之一：\n"
    '1. 可直接复用：{{"decision": "ok"}}\n'
    '2. 需小幅修改（如替换输入文本或数值），返回修改后的完整序列：'
    '{{"decision": "patch", "actions": [...]}}\n'
    '3. 无法复用（操作流程根本不同）：{{"decision": "reject"}}\n\n'
    "仅返回 JSON，不要任何其他内容。"
)


class LLMTrajectoryReviewer:
    """Asks an LLM whether a cached trajectory can be reused for a new task.

    The LLM returns one of three decisions:

    - ``"ok"``     — trajectory is directly reusable.
    - ``"patch"``  — trajectory needs small changes; LLM provides the modified
                     action list.
    - ``"reject"`` — trajectory cannot be reused; caller should fall back to
                     normal execution.

    Parameters
    ----------
    client:
        OpenAI-compatible client.
    model:
        Model name.
    timeout:
        API call timeout in seconds (default 30).
    """

    def __init__(self, client, model, timeout=30):
        self._client = client
        self._model = model
        self._timeout = timeout

    def review(self, cached_trajectory, new_task_description):
        """Return ``(adapted_trajectory_or_None, decision)``."""
        cached_task = cached_trajectory["task_description"]
        cached_actions = cached_trajectory["actions"]

        prompt = _REVIEW_PROMPT.format(
            cached_task=cached_task,
            new_task=new_task_description,
            actions_json=json.dumps(
                self._compact(cached_actions), ensure_ascii=False, indent=2
            ),
        )

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                timeout=self._timeout,
                max_tokens=512,
            )
            raw = (response.choices[0].message.content or "").strip()
            logging.info(f"[LLMReviewer] raw response: {raw[:200]}")
            return self._parse(cached_trajectory, raw)
        except Exception as exc:
            logging.warning(f"[LLMReviewer] API error: {exc}, rejecting as safe fallback")
            return None, 'reject'

    @staticmethod
    def _compact(actions):
        """Strip coordinate/index fields to keep the prompt concise."""
        result = []
        for a in actions:
            item = {"type": a["type"]}
            for field in ("text", "direction", "status"):
                if field in a:
                    item[field] = a[field]
            result.append(item)
        return result

    @staticmethod
    def _parse(cached_trajectory, raw):
        parsed = _parse_json_response(raw)
        if not isinstance(parsed, dict):
            logging.warning("[LLMReviewer] Cannot parse response, rejecting")
            return None, 'reject'

        decision = str(parsed.get("decision", "reject")).lower()

        if decision == "ok":
            logging.info("[LLMReviewer] decision=ok")
            return cached_trajectory, 'ok'

        if decision == "patch":
            new_actions = parsed.get("actions")
            if isinstance(new_actions, list) and new_actions:
                adapted = {**cached_trajectory, "actions": new_actions}
                logging.info(f"[LLMReviewer] decision=patch ({len(new_actions)} actions)")
                return adapted, 'patch'
            logging.warning("[LLMReviewer] patch without valid actions, rejecting")

        logging.info("[LLMReviewer] decision=reject")
        return None, 'reject'


class TrajectoryReviewer:
    """Two-stage hybrid trajectory validator (Option C).

    Stage 1 — ParameterSubstitutor (no API call):
        Detects changed numeric values in the task description and patches
        ``text`` fields in the cached action sequence.  Returns in O(n) with
        no network round-trip when confidence is high.

    Stage 2 — LLMTrajectoryReviewer (one API call, only when needed):
        Triggered when Stage 1 confidence is below *substitution_confidence_threshold*
        — i.e. the change involves names, non-numeric text, or values that were
        selected from a UI element rather than typed.

    Parameters
    ----------
    llm_reviewer:
        A configured LLMTrajectoryReviewer.  Optional; if absent, low-confidence
        cases are conservatively rejected.
    substitution_confidence_threshold:
        Stage 1 confidence below which Stage 2 is triggered (default 0.8).
    """

    def __init__(self, llm_reviewer=None, substitution_confidence_threshold=0.8):
        self._subst = ParameterSubstitutor()
        self._llm = llm_reviewer
        self._threshold = substitution_confidence_threshold

    def review(self, cached_trajectory, new_task_description):
        """Return ``(adapted_trajectory_or_None, decision)``.

        decision is one of ``'ok'``, ``'patch'``, or ``'reject'``.
        """
        cached_task = cached_trajectory["task_description"]
        cached_actions = cached_trajectory["actions"]

        # Stage 1: fast parameter substitution
        confidence, patched_actions = self._subst.try_substitute(
            cached_task, new_task_description, cached_actions
        )

        if confidence >= self._threshold:
            changed = patched_actions is not cached_actions and patched_actions != cached_actions
            decision = 'patch' if changed else 'ok'
            adapted = {**cached_trajectory, "actions": patched_actions}
            logging.info(
                f"[Reviewer] Stage 1 OK  confidence={confidence:.2f}  decision={decision}"
            )
            return adapted, decision

        # Stage 2: LLM review
        if self._llm is not None:
            logging.info(
                f"[Reviewer] Stage 1 confidence={confidence:.2f} < {self._threshold}"
                f", escalating to LLM"
            )
            return self._llm.review(cached_trajectory, new_task_description)

        logging.info(
            f"[Reviewer] Stage 1 confidence={confidence:.2f}, no LLM reviewer, rejecting"
        )
        return None, 'reject'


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

    def __init__(self, cache_file, similarity_threshold=0.85, matcher=None, reviewer=None):
        self.cache_file = cache_file
        self.threshold = similarity_threshold
        self.matcher = matcher if matcher is not None else LexicalMatcher()
        self.reviewer = reviewer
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

    def find_and_prepare(self, task_description, app_package=None):
        """Find the best match and validate/adapt it for the new task.

        Returns ``(adapted_trajectory_or_None, score, decision)`` where
        decision is one of: ``'miss'``, ``'ok'``, ``'patch'``, ``'reject'``.

        When no reviewer is configured, every match is returned as ``'ok'``
        (original behaviour — replay as-is).
        """
        traj, score = self.find_best_match(task_description, app_package)

        if traj is None:
            return None, score, 'miss'

        if self.reviewer is None:
            return traj, score, 'ok'

        adapted, decision = self.reviewer.review(traj, task_description)
        logging.info(
            f"[TrajectoryCache] Reviewer  decision={decision}  score={score:.3f}"
        )
        return adapted, score, decision

    def __len__(self):
        return len(self._data["trajectories"])
