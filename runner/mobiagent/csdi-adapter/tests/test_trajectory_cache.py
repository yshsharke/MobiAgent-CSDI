"""
Unit tests for trajectory_cache — runnable without a connected device or LLM service.

Usage:
    python runner/mobiagent/csdi-adapter/tests/test_trajectory_cache.py
"""

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Load cache module dynamically (mirrors the loader in mobiagent.py)
# ---------------------------------------------------------------------------

def _load_module():
    path = Path(__file__).resolve().parent.parent / "trajectory_cache.py"
    spec = importlib.util.spec_from_file_location("csdi_trajectory_cache", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load trajectory_cache from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mod = _load_module()
TrajectoryCache        = _mod.TrajectoryCache
LexicalMatcher         = _mod.LexicalMatcher
LLMMatcher             = _mod.LLMMatcher
HybridMatcher          = _mod.HybridMatcher
TrajectoryReviewer     = _mod.TrajectoryReviewer
LLMTrajectoryReviewer  = _mod.LLMTrajectoryReviewer
ParameterSubstitutor   = _mod.ParameterSubstitutor
text_similarity        = _mod.text_similarity
_parse_score_json      = _mod._parse_score_json


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

SUCCESS_ACTIONS = [
    {"type": "click", "position_x": 540, "position_y": 400, "action_index": 1},
    {"type": "done", "status": "success", "action_index": 2},
]

FAILED_ACTIONS = [
    {"type": "click", "position_x": 540, "position_y": 400, "action_index": 1},
]


# ---------------------------------------------------------------------------
# Mock LLM client
# ---------------------------------------------------------------------------

class _MockMessage:
    def __init__(self, content):
        self.content = content

class _MockChoice:
    def __init__(self, content):
        self.message = _MockMessage(content)

class _MockResponse:
    def __init__(self, content):
        self.choices = [_MockChoice(content)]

class MockLLMClient:
    """Stub client that returns a fixed score JSON.  Tracks call count."""

    def __init__(self, score=0.9):
        self._score = score
        self.call_count = 0
        self.chat = self          # expose .chat.completions.create(...)
        self.completions = self

    def create(self, model, messages, **kwargs):
        self.call_count += 1
        return _MockResponse(json.dumps({"score": self._score}))

class ErrorLLMClient(MockLLMClient):
    """Always raises on .create() to test fallback behaviour."""
    def create(self, model, messages, **kwargs):
        raise RuntimeError("simulated API failure")

class GarbageLLMClient(MockLLMClient):
    """Returns unparseable text to test fallback behaviour."""
    def create(self, model, messages, **kwargs):
        self.call_count += 1
        return _MockResponse("this is not json at all")

class ReviewLLMClient(MockLLMClient):
    """Returns a fixed trajectory-review decision."""

    def __init__(self, decision, patch_actions=None):
        super().__init__(score=0.0)
        self._decision = decision
        self._patch = patch_actions

    def create(self, model, messages, **kwargs):
        self.call_count += 1
        if self._decision == "patch" and self._patch is not None:
            payload = {"decision": "patch", "actions": self._patch}
        else:
            payload = {"decision": self._decision}
        return _MockResponse(json.dumps(payload))


# ---------------------------------------------------------------------------
# text_similarity / LexicalMatcher
# ---------------------------------------------------------------------------

def test_lexical_identity():
    assert text_similarity("打开设置", "打开设置") == 1.0

def test_lexical_empty():
    assert text_similarity("", "abc") == 0.0
    assert text_similarity("abc", "") == 0.0

def test_lexical_similar_chinese():
    s = text_similarity("打开设置应用，将屏幕亮度调到最高", "打开设置，将屏幕亮度调整到最大")
    print(f"  similar_chinese: {s:.3f}")
    assert s > 0.5

def test_lexical_unrelated():
    s = text_similarity("打开相机拍一张照片", "在备忘录中创建新笔记")
    print(f"  unrelated: {s:.3f}")
    assert s < 0.5

def test_lexical_matcher_wraps():
    m = LexicalMatcher()
    assert m.score("打开设置", "打开设置") == 1.0
    assert m.score("", "x") == 0.0


# ---------------------------------------------------------------------------
# _parse_score_json
# ---------------------------------------------------------------------------

def test_parse_plain_json():
    assert _parse_score_json('{"score": 0.9}') == 0.9

def test_parse_fenced_json():
    assert _parse_score_json('```json\n{"score": 0.75}\n```') == 0.75

def test_parse_regex_fallback():
    assert _parse_score_json('the answer is "score": 0.6 here') == 0.6

def test_parse_clamp():
    assert _parse_score_json('{"score": 1.5}') == 1.0
    assert _parse_score_json('{"score": -0.3}') == 0.0

def test_parse_invalid():
    assert _parse_score_json("no score here") is None


# ---------------------------------------------------------------------------
# LLMMatcher
# ---------------------------------------------------------------------------

def test_llm_matcher_calls_api():
    client = MockLLMClient(score=0.88)
    m = LLMMatcher(client, "test-model", pre_filter_threshold=0.0)
    s = m.score("打开设置调高亮度", "进入设置调整亮度")
    print(f"  llm_matcher score: {s:.3f}")
    assert abs(s - 0.88) < 1e-6
    assert client.call_count == 1

def test_llm_matcher_pre_filter_skips_api():
    """Clearly unrelated tasks should not trigger an API call."""
    client = MockLLMClient(score=0.9)
    m = LLMMatcher(client, "test-model", pre_filter_threshold=0.3)
    s = m.score("打开相机拍照", "在备忘录创建笔记")
    assert client.call_count == 0, "API should not be called for clearly unrelated tasks"
    print(f"  pre_filter skip: {s:.3f}, calls={client.call_count}")

def test_llm_matcher_exact_no_api():
    client = MockLLMClient(score=0.5)
    m = LLMMatcher(client, "test-model")
    s = m.score("完全相同的任务", "完全相同的任务")
    assert s == 1.0
    assert client.call_count == 0

def test_llm_matcher_result_cached():
    """Second call for the same pair should not hit the API again."""
    client = MockLLMClient(score=0.8)
    m = LLMMatcher(client, "test-model", pre_filter_threshold=0.0)
    m.score("任务A", "任务B")
    m.score("任务A", "任务B")
    assert client.call_count == 1, "Cached result should not call API twice"

def test_llm_matcher_api_error_falls_back():
    client = ErrorLLMClient()
    m = LLMMatcher(client, "test-model", pre_filter_threshold=0.0)
    s = m.score("打开设置调高亮度", "进入设置调整亮度")
    # Should return lexical fallback, not raise
    assert 0.0 <= s <= 1.0

def test_llm_matcher_garbage_response_falls_back():
    client = GarbageLLMClient()
    m = LLMMatcher(client, "test-model", pre_filter_threshold=0.0)
    s = m.score("打开设置调高亮度", "进入设置调整亮度")
    assert 0.0 <= s <= 1.0


# ---------------------------------------------------------------------------
# HybridMatcher
# ---------------------------------------------------------------------------

def test_hybrid_shortcircuit_skips_llm():
    """Lexical score >= shortcircuit should never call LLM."""
    client = MockLLMClient(score=0.0)  # would give wrong answer if called
    llm = LLMMatcher(client, "test-model", pre_filter_threshold=0.0)
    m = HybridMatcher(llm, lexical_shortcircuit=0.9, llm_candidate_floor=0.3)
    s = m.score("打开设置应用", "打开设置应用")
    assert s == 1.0
    assert client.call_count == 0

def test_hybrid_floor_skips_llm():
    """Lexical score < floor should not call LLM."""
    client = MockLLMClient(score=0.95)
    llm = LLMMatcher(client, "test-model", pre_filter_threshold=0.0)
    m = HybridMatcher(llm, lexical_shortcircuit=0.95, llm_candidate_floor=0.35)
    s = m.score("打开相机拍照", "在备忘录创建笔记")
    assert client.call_count == 0
    print(f"  hybrid_floor skip: {s:.3f}")

def test_hybrid_middle_range_calls_llm():
    """Scores in the ambiguous middle range must call LLM."""
    client = MockLLMClient(score=0.92)
    llm = LLMMatcher(client, "test-model", pre_filter_threshold=0.0)
    m = HybridMatcher(llm, lexical_shortcircuit=0.95, llm_candidate_floor=0.35)
    # Construct a pair with moderate lexical score
    s = m.score("打开设置，将亮度调到最高", "打开设置，调整亮度到最大")
    lex = text_similarity("打开设置，将亮度调到最高", "打开设置，调整亮度到最大")
    print(f"  hybrid_middle lex={lex:.3f} final={s:.3f}")
    if 0.35 <= lex < 0.95:
        assert client.call_count == 1
        assert abs(s - 0.92) < 1e-6


# ---------------------------------------------------------------------------
# TrajectoryCache with different matchers
# ---------------------------------------------------------------------------

def test_cache_default_lexical_matcher():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        assert isinstance(c.matcher, LexicalMatcher)

def test_cache_custom_matcher_used():
    """Cache should use the injected matcher's score method."""
    class AlwaysOneMatcher(LexicalMatcher):
        def score(self, a, b):
            return 1.0

    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), matcher=AlwaysOneMatcher())
        c.save_trajectory("任务A", "com.ohos.settings", "设置",
                          SUCCESS_ACTIONS, "OpenHarmony")
        traj, score = c.find_best_match("完全不同的任务", "com.ohos.settings")
        assert traj is not None, "Custom matcher returning 1.0 should always hit"
        assert score == 1.0

def test_cache_llm_matcher_hit():
    client = MockLLMClient(score=0.95)
    llm = LLMMatcher(client, "test-model", pre_filter_threshold=0.0)
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"),
                            similarity_threshold=0.85, matcher=llm)
        c.save_trajectory("调高屏幕亮度", "com.ohos.settings", "设置",
                          SUCCESS_ACTIONS, "OpenHarmony")
        traj, score = c.find_best_match("把亮度调到最亮", "com.ohos.settings")
        print(f"  llm_matcher_hit score={score:.3f}")
        assert traj is not None

def test_cache_save_and_reload():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "c.json")
        c = TrajectoryCache(f)
        c.save_trajectory("打开设置", "com.ohos.settings", "设置",
                          SUCCESS_ACTIONS, "OpenHarmony", [1080, 2340])
        assert len(c) == 1
        c2 = TrajectoryCache(f)
        assert len(c2) == 1

def test_cache_failed_not_saved():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        assert not c.save_trajectory("t", "pkg", "app", FAILED_ACTIONS, "OpenHarmony")
        assert len(c) == 0

def test_cache_app_package_filter():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        c.save_trajectory("打开设置", "com.ohos.settings", "设置",
                          SUCCESS_ACTIONS, "OpenHarmony")
        traj, _ = c.find_best_match("打开设置", app_package="com.ohos.camera")
        assert traj is None, "Cross-app lookup should always miss"

def test_cache_status_variants():
    for status in ("success", "done", "completed", "SUCCESS"):
        actions = [{"type": "done", "status": status}]
        assert TrajectoryCache.is_successful(actions)
    for bad in ("failure", "error", "", None):
        actions = [{"type": "done", "status": bad}]
        assert not TrajectoryCache.is_successful(actions)
    assert not TrajectoryCache.is_successful([])


# ---------------------------------------------------------------------------
# ParameterSubstitutor
# ---------------------------------------------------------------------------

def test_substitutor_no_diff_identical():
    s = ParameterSubstitutor()
    conf, patched = s.try_substitute("写100字", "写100字",
                                     [{"type": "input", "text": "100"}])
    assert conf == 1.0
    assert patched[0]["text"] == "100"

def test_substitutor_numeric_diff_applied():
    s = ParameterSubstitutor()
    actions = [{"type": "input", "text": "100"}, {"type": "done", "status": "success"}]
    conf, patched = s.try_substitute("在备忘录写100", "在备忘录写200", actions)
    assert conf == 1.0
    assert patched[0]["text"] == "200"

def test_substitutor_value_absent_in_actions_escalates():
    """If the old value does not appear in action text, confidence must be 0."""
    s = ParameterSubstitutor()
    actions = [{"type": "click", "position_x": 100, "position_y": 200},
               {"type": "done", "status": "success"}]
    conf, patched = s.try_substitute("调亮度到100", "调亮度到80", actions)
    assert conf == 0.0

def test_substitutor_non_numeric_diff_low_lex_escalates():
    """Name change (no numeric tokens) with low lex similarity → escalate."""
    s = ParameterSubstitutor()
    actions = [{"type": "input", "text": "张三"}, {"type": "done", "status": "success"}]
    conf, _ = s.try_substitute("发邮件给张三", "发邮件给李四", actions)
    assert conf == 0.0

def test_substitutor_near_identical_no_diff():
    """Near-identical tasks with no numeric differences → confidence 1.0."""
    s = ParameterSubstitutor()
    actions = [{"type": "done", "status": "success"}]
    conf, _ = s.try_substitute("打开设置应用", "打开设置应用", actions)
    assert conf == 1.0

def test_substitutor_multiple_diffs():
    s = ParameterSubstitutor()
    actions = [{"type": "input", "text": "100"}, {"type": "input", "text": "200"},
               {"type": "done", "status": "success"}]
    conf, patched = s.try_substitute("写100和200", "写150和300", actions)
    assert conf == 1.0
    assert patched[0]["text"] == "150"
    assert patched[1]["text"] == "300"


# ---------------------------------------------------------------------------
# LLMTrajectoryReviewer
# ---------------------------------------------------------------------------

_SAMPLE_TRAJ = {
    "id": "test-id",
    "task_description": "在备忘录写100",
    "app_package": "com.ohos.notes",
    "app_name": "备忘录",
    "device_type": "OpenHarmony",
    "timestamp": "2026-01-01T00:00:00",
    "screen_size": [1080, 2340],
    "actions": [{"type": "input", "text": "100"}, {"type": "done", "status": "success"}],
}

def test_llm_reviewer_ok():
    client = ReviewLLMClient("ok")
    reviewer = LLMTrajectoryReviewer(client, "test-model")
    adapted, decision = reviewer.review(_SAMPLE_TRAJ, "在备忘录写100")
    assert decision == 'ok'
    assert adapted is _SAMPLE_TRAJ
    assert client.call_count == 1

def test_llm_reviewer_patch():
    patched_actions = [{"type": "input", "text": "200"}, {"type": "done", "status": "success"}]
    client = ReviewLLMClient("patch", patch_actions=patched_actions)
    reviewer = LLMTrajectoryReviewer(client, "test-model")
    adapted, decision = reviewer.review(_SAMPLE_TRAJ, "在备忘录写200")
    assert decision == 'patch'
    assert adapted["actions"][0]["text"] == "200"

def test_llm_reviewer_reject():
    client = ReviewLLMClient("reject")
    reviewer = LLMTrajectoryReviewer(client, "test-model")
    adapted, decision = reviewer.review(_SAMPLE_TRAJ, "打开相机拍照")
    assert decision == 'reject'
    assert adapted is None

def test_llm_reviewer_api_error_rejects():
    client = ErrorLLMClient()
    reviewer = LLMTrajectoryReviewer(client, "test-model")
    adapted, decision = reviewer.review(_SAMPLE_TRAJ, "任意任务")
    assert decision == 'reject'
    assert adapted is None


# ---------------------------------------------------------------------------
# TrajectoryReviewer (hybrid)
# ---------------------------------------------------------------------------

def test_hybrid_reviewer_stage1_numeric_patch():
    """Stage 1 substitutes numeric value — no LLM call needed."""
    client = ReviewLLMClient("reject")  # would give wrong answer if called
    llm_rev = LLMTrajectoryReviewer(client, "test-model")
    reviewer = TrajectoryReviewer(llm_reviewer=llm_rev)
    adapted, decision = reviewer.review(_SAMPLE_TRAJ, "在备忘录写200")
    assert decision == 'patch'
    assert adapted["actions"][0]["text"] == "200"
    assert client.call_count == 0

def test_hybrid_reviewer_stage1_identical_ok():
    """Identical task → ok without LLM."""
    client = ReviewLLMClient("reject")
    llm_rev = LLMTrajectoryReviewer(client, "test-model")
    reviewer = TrajectoryReviewer(llm_reviewer=llm_rev)
    adapted, decision = reviewer.review(_SAMPLE_TRAJ, "在备忘录写100")
    assert decision == 'ok'
    assert client.call_count == 0

def test_hybrid_reviewer_stage2_name_change():
    """Name change not detectable numerically → escalates to LLM."""
    traj = {**_SAMPLE_TRAJ, "task_description": "发邮件给张三",
            "actions": [{"type": "input", "text": "张三"}, {"type": "done", "status": "success"}]}
    client = ReviewLLMClient("reject")
    llm_rev = LLMTrajectoryReviewer(client, "test-model")
    reviewer = TrajectoryReviewer(llm_reviewer=llm_rev)
    _, decision = reviewer.review(traj, "发邮件给李四")
    assert client.call_count == 1  # LLM was called

def test_hybrid_reviewer_no_llm_rejects_ambiguous():
    """Low substitution confidence without LLM configured → reject."""
    traj = {**_SAMPLE_TRAJ, "task_description": "发邮件给张三",
            "actions": [{"type": "input", "text": "张三"}, {"type": "done", "status": "success"}]}
    reviewer = TrajectoryReviewer(llm_reviewer=None)
    adapted, decision = reviewer.review(traj, "发邮件给李四")
    assert decision == 'reject'
    assert adapted is None


# ---------------------------------------------------------------------------
# TrajectoryCache.find_and_prepare
# ---------------------------------------------------------------------------

def test_find_and_prepare_miss():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        traj, score, decision = c.find_and_prepare("打开相机")
        assert traj is None
        assert decision == 'miss'

def test_find_and_prepare_no_reviewer_returns_ok():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=None)
        c.save_trajectory("打开设置", "com.ohos.settings", "设置",
                          SUCCESS_ACTIONS, "OpenHarmony")
        traj, score, decision = c.find_and_prepare("打开设置", "com.ohos.settings")
        assert traj is not None
        assert decision == 'ok'

def test_find_and_prepare_reviewer_ok():
    client = ReviewLLMClient("ok")
    llm_rev = LLMTrajectoryReviewer(client, "test-model")
    reviewer = TrajectoryReviewer(llm_reviewer=llm_rev)
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
        c.save_trajectory("在备忘录写100", "com.ohos.notes", "备忘录",
                          SUCCESS_ACTIONS, "OpenHarmony")
        traj, score, decision = c.find_and_prepare("在备忘录写100", "com.ohos.notes")
        assert traj is not None
        # Identical task → Stage 1 resolves without LLM
        assert decision in ('ok', 'patch')
        assert client.call_count == 0

def test_find_and_prepare_reviewer_reject():
    client = ReviewLLMClient("reject")
    llm_rev = LLMTrajectoryReviewer(client, "test-model")
    # Force escalation to LLM by making substitution low-confidence
    reviewer = TrajectoryReviewer(llm_reviewer=llm_rev, substitution_confidence_threshold=2.0)
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
        c.save_trajectory("打开设置", "com.ohos.settings", "设置",
                          SUCCESS_ACTIONS, "OpenHarmony")
        traj, score, decision = c.find_and_prepare("打开设置", "com.ohos.settings")
        assert traj is None
        assert decision == 'reject'


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

ALL_TESTS = [
    test_lexical_identity,
    test_lexical_empty,
    test_lexical_similar_chinese,
    test_lexical_unrelated,
    test_lexical_matcher_wraps,
    test_parse_plain_json,
    test_parse_fenced_json,
    test_parse_regex_fallback,
    test_parse_clamp,
    test_parse_invalid,
    test_llm_matcher_calls_api,
    test_llm_matcher_pre_filter_skips_api,
    test_llm_matcher_exact_no_api,
    test_llm_matcher_result_cached,
    test_llm_matcher_api_error_falls_back,
    test_llm_matcher_garbage_response_falls_back,
    test_hybrid_shortcircuit_skips_llm,
    test_hybrid_floor_skips_llm,
    test_hybrid_middle_range_calls_llm,
    test_cache_default_lexical_matcher,
    test_cache_custom_matcher_used,
    test_cache_llm_matcher_hit,
    test_cache_save_and_reload,
    test_cache_failed_not_saved,
    test_cache_app_package_filter,
    test_cache_status_variants,
    # ParameterSubstitutor
    test_substitutor_no_diff_identical,
    test_substitutor_numeric_diff_applied,
    test_substitutor_value_absent_in_actions_escalates,
    test_substitutor_non_numeric_diff_low_lex_escalates,
    test_substitutor_near_identical_no_diff,
    test_substitutor_multiple_diffs,
    # LLMTrajectoryReviewer
    test_llm_reviewer_ok,
    test_llm_reviewer_patch,
    test_llm_reviewer_reject,
    test_llm_reviewer_api_error_rejects,
    # TrajectoryReviewer (hybrid)
    test_hybrid_reviewer_stage1_numeric_patch,
    test_hybrid_reviewer_stage1_identical_ok,
    test_hybrid_reviewer_stage2_name_change,
    test_hybrid_reviewer_no_llm_rejects_ambiguous,
    # TrajectoryCache.find_and_prepare
    test_find_and_prepare_miss,
    test_find_and_prepare_no_reviewer_returns_ok,
    test_find_and_prepare_reviewer_ok,
    test_find_and_prepare_reviewer_reject,
]


def main():
    passed = failed = 0
    for test in ALL_TESTS:
        try:
            test()
            print(f"PASS  {test.__name__}")
            passed += 1
        except Exception as exc:
            print(f"FAIL  {test.__name__}: {exc}", file=sys.stderr)
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
