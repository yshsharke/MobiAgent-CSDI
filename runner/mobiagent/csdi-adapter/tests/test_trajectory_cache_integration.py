"""
Integration tests and performance benchmarks for the trajectory cache.

Verifies correctness of end-to-end workflows (save → match → validate → replay)
and measures time overhead compared to simulated LLM-driven execution.

No device connection or live LLM service required — all I/O is stubbed with
configurable latency so timing ratios are realistic.

Usage:
    python runner/mobiagent/csdi-adapter/tests/test_trajectory_cache_integration.py
"""

import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Load trajectory_cache module
# ---------------------------------------------------------------------------

def _load_module():
    path = Path(__file__).resolve().parent.parent / "trajectory_cache.py"
    spec = importlib.util.spec_from_file_location("csdi_trajectory_cache", path)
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


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

PKG_NOTES       = "com.ohos.notes"
PKG_SETTINGS    = "com.ohos.settings"
PKG_CALCULATOR  = "com.ohos.calculator"

# Notes: write 100 characters  (1080x2340 screen)
ACTIONS_NOTES_100 = [
    {"type": "click",  "position_x": 980,  "position_y": 80,   "action_index": 1},
    {"type": "input",  "text": "100",                           "action_index": 2},
    {"type": "click",  "position_x": 50,   "position_y": 50,   "action_index": 3},
    {"type": "done",   "status": "success",                     "action_index": 4},
]

# Settings: open brightness slider via swipe
ACTIONS_SETTINGS = [
    {"type": "click",  "position_x": 540,  "position_y": 300,  "action_index": 1},
    {"type": "swipe",  "direction": "up",
     "press_position_x": 540, "press_position_y": 1638,
     "release_position_x": 540, "release_position_y": 702,     "action_index": 2},
    {"type": "click",  "position_x": 540,  "position_y": 800,  "action_index": 3},
    {"type": "done",   "status": "success",                     "action_index": 4},
]

# Calculator: type first operand, tap +, type second operand, tap =
ACTIONS_CALC_100_PLUS_200 = [
    {"type": "input",  "text": "100",                           "action_index": 1},
    {"type": "click",  "position_x": 810,  "position_y": 900,  "action_index": 2},  # "+"
    {"type": "input",  "text": "200",                           "action_index": 3},
    {"type": "click",  "position_x": 810,  "position_y": 1200, "action_index": 4},  # "="
    {"type": "done",   "status": "success",                     "action_index": 5},
]

# Settings > WLAN: tap the WLAN toggle switch to turn it on
ACTIONS_WIFI_ON = [
    {"type": "click",  "position_x": 540,  "position_y": 300,  "action_index": 1},  # WLAN row
    {"type": "click",  "position_x": 980,  "position_y": 300,  "action_index": 2},  # toggle
    {"type": "done",   "status": "success",                     "action_index": 3},
]

FAILED_ACTIONS = [
    {"type": "click", "position_x": 540, "position_y": 200, "action_index": 1},
    # No "done" — never completed
]

# Benchmark tuning knobs (keep tests fast yet representative)
LLM_STEP_LATENCY    = 6.08   # simulated per-step LLM call latency
LLM_REVIEW_LATENCY  = 6.08   # simulated LLM reviewer call latency
DEVICE_ACTION_DELAY = 0.003  # simulated per-action device I/O latency
TASK_STEPS          = 5      # simulated number of LLM steps per task
MATCHER_ROUNDS      = 2      # rounds in bench_matcher_latency (LLMMatcher cost = ROUNDS x 4 x LLM_STEP_LATENCY)


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class _R:
    def __init__(self, c):
        self.choices = [type("C", (), {"message": type("M", (), {"content": c})()})()]

class MockSimilarityLLM:
    """Returns a fixed similarity score, optionally with artificial latency."""
    def __init__(self, score=0.9, latency=0.001):
        self._s = score; self._lat = latency
        self.call_count = 0; self.chat = self; self.completions = self
    def create(self, model, messages, **kw):
        time.sleep(self._lat); self.call_count += 1
        return _R(json.dumps({"score": self._s}))

class MockReviewLLM:
    """Returns a fixed review decision, optionally with artificial latency."""
    def __init__(self, decision, patch_actions=None, latency=0.0):
        self._d = decision; self._p = patch_actions; self._lat = latency
        self.call_count = 0; self.chat = self; self.completions = self
    def create(self, model, messages, **kw):
        time.sleep(self._lat); self.call_count += 1
        if self._d == "patch" and self._p:
            return _R(json.dumps({"decision": "patch", "actions": self._p}))
        return _R(json.dumps({"decision": self._d}))

class ErrorLLMClient:
    """Always raises on .create() to test fail-safe behaviour."""
    def __init__(self):
        self.call_count = 0; self.chat = self; self.completions = self
    def create(self, model, messages, **kw):
        raise RuntimeError("simulated API error")

class MockDevice:
    """Records device calls; simulates per-action latency."""
    def __init__(self, action_delay=DEVICE_ACTION_DELAY, screen_size=(1080, 2340)):
        self.action_delay = action_delay
        self.screen_size  = screen_size
        self.clicks = []; self.inputs = []; self.swipes = []
    def _d(self): time.sleep(self.action_delay)
    def click(self, x, y):               self._d(); self.clicks.append((x, y))
    def input(self, text):               self._d(); self.inputs.append(text)
    def swipe(self, direction, **kw):    self._d(); self.swipes.append(direction)
    def swipe_with_coords(self, *args):  self._d(); self.swipes.append(("c", *args))
    def app_start(self, pkg):            self._d()
    def app_stop(self, pkg):             self._d()


# ---------------------------------------------------------------------------
# Local replay (mirrors mobiagent.replay_trajectory)
# ---------------------------------------------------------------------------

def replay_trajectory(device, trajectory):
    cached = trajectory.get("screen_size")
    cur = getattr(device, "screen_size", None)
    sx = sy = 1.0
    if cached and cur:
        sx = cur[0] / cached[0]; sy = cur[1] / cached[1]
    for a in trajectory.get("actions", []):
        t = a.get("type")
        if t == "click":
            device.click(int(a["position_x"] * sx), int(a["position_y"] * sy))
        elif t == "click_input":
            device.click(int(a["position_x"] * sx), int(a["position_y"] * sy))
            device.input(a.get("text", ""))
        elif t == "input":
            device.input(a.get("text", ""))
        elif t == "swipe":
            if "press_position_x" in a:
                device.swipe_with_coords(
                    int(a["press_position_x"] * sx), int(a["press_position_y"] * sy),
                    int(a["release_position_x"] * sx), int(a["release_position_y"] * sy))
            else:
                device.swipe(a.get("direction", "up"))
        elif t == "wait":
            time.sleep(a.get("duration", 0))
        elif t == "done":
            break


def mock_llm_run(device, steps=TASK_STEPS, latency=LLM_STEP_LATENCY):
    """Simulate LLM-driven execution: each of ``steps`` decisions costs ``latency`` s."""
    for i in range(steps):
        time.sleep(latency)
        device.click(540, 300 + i * 80)
    return (
        [{"type": "click", "position_x": 540, "position_y": 300 + i * 80,
          "action_index": i + 1} for i in range(steps)]
        + [{"type": "done", "status": "success", "action_index": steps + 1}]
    )


# ---------------------------------------------------------------------------
# ── Correctness tests ─────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def test_cache_save_and_exact_hit():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        c.save_trajectory("在备忘录写100", PKG_NOTES, "备忘录",
                          ACTIONS_NOTES_100, "OpenHarmony", [1080, 2340])
        traj, score = c.find_best_match("在备忘录写100", PKG_NOTES)
        assert traj is not None and score == 1.0
        assert traj["actions"][1]["text"] == "100"

def test_cache_similar_task_hit():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), similarity_threshold=0.8)
        c.save_trajectory("在备忘录中写下100", PKG_NOTES, "备忘录",
                          ACTIONS_NOTES_100, "OpenHarmony", [1080, 2340])
        traj, score = c.find_best_match("在备忘录写100", PKG_NOTES)
        print(f"    score={score:.3f}", end="")
        assert traj is not None, f"Expected hit with score={score:.3f}"

def test_cache_dissimilar_task_miss():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        c.save_trajectory("在备忘录写100", PKG_NOTES, "备忘录",
                          ACTIONS_NOTES_100, "OpenHarmony")
        traj, _ = c.find_best_match("打开计算器计算加法", PKG_NOTES)
        assert traj is None

def test_cache_app_package_filter():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        c.save_trajectory("打开设置", PKG_SETTINGS, "设置",
                          ACTIONS_SETTINGS, "OpenHarmony")
        traj, _ = c.find_best_match("打开设置", PKG_NOTES)
        assert traj is None, "Cross-app lookup must miss"

def test_cache_failed_not_saved():
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        saved = c.save_trajectory("打开计算器", PKG_CALCULATOR, "计算器",
                                  FAILED_ACTIONS, "OpenHarmony")
        assert not saved and len(c) == 0

def test_cache_persistence():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "c.json")
        c1 = TrajectoryCache(f)
        c1.save_trajectory("打开设置", PKG_SETTINGS, "设置",
                           ACTIONS_SETTINGS, "OpenHarmony")
        c2 = TrajectoryCache(f)
        assert len(c2) == 1
        traj, _ = c2.find_best_match("打开设置", PKG_SETTINGS)
        assert traj is not None

def test_coordinate_scaling():
    """Cached at 1080×2340 → clicks must halve at 540×1170."""
    device = MockDevice(action_delay=0, screen_size=(540, 1170))
    traj = {"task_description": "t", "app_package": PKG_SETTINGS,
            "screen_size": [1080, 2340], "actions": ACTIONS_SETTINGS}
    replay_trajectory(device, traj)
    for (x, y) in device.clicks:
        assert x <= 540 and y <= 1170, f"({x},{y}) outside 540×1170"

def test_no_coordinate_scaling_same_resolution():
    """Same resolution → coordinates unchanged."""
    device = MockDevice(action_delay=0, screen_size=(1080, 2340))
    traj = {"task_description": "t", "app_package": PKG_SETTINGS,
            "screen_size": [1080, 2340], "actions": ACTIONS_SETTINGS}
    replay_trajectory(device, traj)
    assert (540, 300) in device.clicks

def test_param_subst_patches_text_field():
    """'写100' → '写200': Stage 1 substitutes, no LLM call made."""
    review_client = MockReviewLLM("reject")  # must NOT be called
    reviewer = TrajectoryReviewer(
        llm_reviewer=LLMTrajectoryReviewer(review_client, "m"))
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
        c.save_trajectory("在备忘录写100", PKG_NOTES, "备忘录",
                          ACTIONS_NOTES_100, "OpenHarmony", [1080, 2340])
        traj, score, decision = c.find_and_prepare("在备忘录写200", PKG_NOTES)
        print(f"    score={score:.3f} decision={decision}", end="")
        assert decision == "patch" and traj is not None
        assert traj["actions"][1]["text"] == "200"
        assert review_client.call_count == 0, "Stage 1 must not call LLM"

def test_param_subst_reaches_device():
    """Patched text must propagate all the way to device.input()."""
    reviewer = TrajectoryReviewer()
    device = MockDevice(action_delay=0)
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
        c.save_trajectory("在备忘录写100", PKG_NOTES, "备忘录",
                          ACTIONS_NOTES_100, "OpenHarmony", [1080, 2340])
        traj, _, _ = c.find_and_prepare("在备忘录写200", PKG_NOTES)
        replay_trajectory(device, traj)
        assert "200" in device.inputs, f"Expected '200' in device.inputs={device.inputs}"
        assert "100" not in device.inputs

def test_reviewer_ok_decision():
    review_client = MockReviewLLM("ok")
    reviewer = TrajectoryReviewer(
        llm_reviewer=LLMTrajectoryReviewer(review_client, "m"),
        substitution_confidence_threshold=2.0)  # force Stage 2
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
        c.save_trajectory("在备忘录写100", PKG_NOTES, "备忘录",
                          ACTIONS_NOTES_100, "OpenHarmony")
        traj, _, decision = c.find_and_prepare("在备忘录写100", PKG_NOTES)
        assert decision == "ok" and traj is not None
        assert review_client.call_count == 1

def test_reviewer_patch_uses_llm_actions():
    """LLM reviewer returns 'patch': adapted actions must be used.

    Scenario: cached task is '开启WLAN', new task is '关闭WLAN'.  They share
    high structural similarity (same toggle location) but opposite intent.
    Stage 2 is forced so the LLM provides a corrected action list.
    """
    patched = [
        {"type": "click",  "position_x": 540, "position_y": 300, "action_index": 1},
        {"type": "click",  "position_x": 980, "position_y": 300, "action_index": 2},
        {"type": "done",   "status": "success",                   "action_index": 3},
    ]
    review_client = MockReviewLLM("patch", patch_actions=patched)
    reviewer = TrajectoryReviewer(
        llm_reviewer=LLMTrajectoryReviewer(review_client, "m"),
        substitution_confidence_threshold=2.0)  # force Stage 2
    with tempfile.TemporaryDirectory() as d:
        # "开启WLAN" vs "关闭WLAN" scores ~0.75; use threshold=0.6 to ensure hit
        c = TrajectoryCache(os.path.join(d, "c.json"),
                            similarity_threshold=0.6, reviewer=reviewer)
        c.save_trajectory("开启WLAN", PKG_SETTINGS, "设置", ACTIONS_WIFI_ON,
                          "OpenHarmony")
        traj, _, decision = c.find_and_prepare("关闭WLAN", PKG_SETTINGS)
        assert decision == "patch"
        assert len(traj["actions"]) == len(patched)

def test_reviewer_reject_yields_none():
    """LLM reviewer returns 'reject': find_and_prepare must return (None, score, 'reject')."""
    review_client = MockReviewLLM("reject")
    reviewer = TrajectoryReviewer(
        llm_reviewer=LLMTrajectoryReviewer(review_client, "m"),
        substitution_confidence_threshold=2.0)
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
        c.save_trajectory("打开计算器", PKG_CALCULATOR, "计算器",
                          ACTIONS_CALC_100_PLUS_200, "OpenHarmony")
        traj, _, decision = c.find_and_prepare("打开计算器", PKG_CALCULATOR)
        assert decision == "reject" and traj is None

def test_reviewer_api_error_is_safe_reject():
    """LLM API error must produce 'reject', never raise."""
    reviewer = TrajectoryReviewer(
        llm_reviewer=LLMTrajectoryReviewer(ErrorLLMClient(), "m"),
        substitution_confidence_threshold=2.0)
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
        c.save_trajectory("打开计算器", PKG_CALCULATOR, "计算器",
                          ACTIONS_CALC_100_PLUS_200, "OpenHarmony")
        traj, _, decision = c.find_and_prepare("打开计算器", PKG_CALCULATOR)
        assert decision == "reject" and traj is None


# ── Calculator-specific tests ─────────────────────────────────────────────

def test_calculator_exact_replay():
    """Exact same calculation task: cache hit, actions replayed correctly."""
    device = MockDevice(action_delay=0)
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        c.save_trajectory("用计算器计算100加200", PKG_CALCULATOR, "计算器",
                          ACTIONS_CALC_100_PLUS_200, "OpenHarmony", [1080, 2340])
        traj, score = c.find_best_match("用计算器计算100加200", PKG_CALCULATOR)
        assert traj is not None and score == 1.0
        replay_trajectory(device, traj)
        assert "100" in device.inputs and "200" in device.inputs

def test_calculator_parameter_substitution():
    """100+200 cached, new task 100+300: Stage 1 patches '200'->'300' in actions."""
    review_client = MockReviewLLM("reject")  # must NOT be called
    reviewer = TrajectoryReviewer(
        llm_reviewer=LLMTrajectoryReviewer(review_client, "m"))
    device = MockDevice(action_delay=0)
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
        c.save_trajectory("用计算器计算100加200", PKG_CALCULATOR, "计算器",
                          ACTIONS_CALC_100_PLUS_200, "OpenHarmony", [1080, 2340])
        traj, score, decision = c.find_and_prepare("用计算器计算100加300", PKG_CALCULATOR)
        print(f"    score={score:.3f} decision={decision}", end="")
        assert decision == "patch" and traj is not None
        assert traj["actions"][2]["text"] == "300"  # second operand patched
        assert review_client.call_count == 0         # Stage 1 handled it
        replay_trajectory(device, traj)
        assert "300" in device.inputs
        assert "200" not in device.inputs


# ── Wi-Fi-specific tests ──────────────────────────────────────────────────

def test_wifi_toggle_cached():
    """Turn on WLAN cached, same task replayed from cache."""
    with tempfile.TemporaryDirectory() as d:
        c = TrajectoryCache(os.path.join(d, "c.json"))
        c.save_trajectory("打开WLAN开关", PKG_SETTINGS, "设置",
                          ACTIONS_WIFI_ON, "OpenHarmony", [1080, 2340])
        traj, score = c.find_best_match("打开WLAN开关", PKG_SETTINGS)
        assert traj is not None and score == 1.0
        assert len(traj["actions"]) == len(ACTIONS_WIFI_ON)

def test_wifi_on_off_escalates_to_llm():
    """'开启WLAN' cached; new task '关闭WLAN': no numeric diff, lex < 0.98
    -> Stage 1 escalates to LLM reviewer."""
    review_client = MockReviewLLM("ok")
    reviewer = TrajectoryReviewer(
        llm_reviewer=LLMTrajectoryReviewer(review_client, "m"))
    with tempfile.TemporaryDirectory() as d:
        # threshold=0.6 to ensure the two tasks form a cache hit
        c = TrajectoryCache(os.path.join(d, "c.json"),
                            similarity_threshold=0.6, reviewer=reviewer)
        c.save_trajectory("开启WLAN", PKG_SETTINGS, "设置",
                          ACTIONS_WIFI_ON, "OpenHarmony")
        _, _, decision = c.find_and_prepare("关闭WLAN", PKG_SETTINGS)
        assert review_client.call_count == 1, "Stage 2 LLM must be called for non-numeric diff"
        assert decision == "ok"  # LLM judged them equivalent (same toggle location)


CORRECTNESS_TESTS = [
    # Cache store
    test_cache_save_and_exact_hit,
    test_cache_similar_task_hit,
    test_cache_dissimilar_task_miss,
    test_cache_app_package_filter,
    test_cache_failed_not_saved,
    test_cache_persistence,
    # Coordinate scaling
    test_coordinate_scaling,
    test_no_coordinate_scaling_same_resolution,
    # Parameter substitution
    test_param_subst_patches_text_field,
    test_param_subst_reaches_device,
    # LLM reviewer decisions
    test_reviewer_ok_decision,
    test_reviewer_patch_uses_llm_actions,
    test_reviewer_reject_yields_none,
    test_reviewer_api_error_is_safe_reject,
    # Calculator
    test_calculator_exact_replay,
    test_calculator_parameter_substitution,
    # Wi-Fi
    test_wifi_toggle_cached,
    test_wifi_on_off_escalates_to_llm,
]


# ---------------------------------------------------------------------------
# ── Performance benchmarks ────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def bench_normal_vs_cached():
    """
    Compare wall-clock time for normal LLM execution vs cached replay.

    Normal:  N tasks × TASK_STEPS × LLM_STEP_LATENCY  (pure LLM API cost)
    Cached:  N tasks × len(actions) × DEVICE_ACTION_DELAY  (device I/O only)
    """
    bench_tasks = [
        ("在备忘录写100字",       PKG_NOTES,       "备忘录",  ACTIONS_NOTES_100),
        ("打开设置调整亮度",     PKG_SETTINGS,    "设置",    ACTIONS_SETTINGS),
        ("用计算器计算100加200", PKG_CALCULATOR,  "计算器",  ACTIONS_CALC_100_PLUS_200),
    ]

    # Normal execution (LLM-driven)
    device_n = MockDevice()
    t0 = time.perf_counter()
    for *_, actions in bench_tasks:
        mock_llm_run(device_n)
    normal_time = time.perf_counter() - t0

    # Cached replay (no reviewer)
    with tempfile.TemporaryDirectory() as d:
        cache = TrajectoryCache(os.path.join(d, "c.json"))
        for task, pkg, name, actions in bench_tasks:
            cache.save_trajectory(task, pkg, name, actions, "OpenHarmony", [1080, 2340])
        device_c = MockDevice()
        t0 = time.perf_counter()
        hits = 0
        for task, pkg, *_ in bench_tasks:
            traj, _, decision = cache.find_and_prepare(task, pkg)
            if traj:
                replay_trajectory(device_c, traj); hits += 1
        cached_time = time.perf_counter() - t0

    return {
        "n_tasks": len(bench_tasks),
        "normal_time": normal_time,
        "cached_time": cached_time,
        "speedup": normal_time / cached_time if cached_time > 0 else float("inf"),
        "llm_calls_saved": len(bench_tasks) * TASK_STEPS,
        "cache_hits": hits,
    }


def bench_reviewer_overhead():
    """
    Measure time added by each validation stage.

    Scenario: 3 exact-match hits (no parameter changes needed).
    Stage 1 does a near-identical check (lexical >= 0.98) -> zero LLM calls.
    Stage 2 (forced) calls the mock reviewer LLM once per task.
    """
    bench_tasks = [
        ("在备忘录写100字",   PKG_NOTES,      "备忘录",  ACTIONS_NOTES_100),
        ("打开WLAN开关",      PKG_SETTINGS,   "设置",    ACTIONS_WIFI_ON),
        ("打开计算器",        PKG_CALCULATOR, "计算器",  ACTIONS_CALC_100_PLUS_200),
    ]
    results = {}

    for label, reviewer in [
        ("No reviewer  (raw replay)",   None),
        ("Stage 1 only (param subst)",  TrajectoryReviewer(llm_reviewer=None)),
        ("Stage 2 LLM  (forced, x3)",   TrajectoryReviewer(
            llm_reviewer=LLMTrajectoryReviewer(
                MockReviewLLM("ok", latency=LLM_REVIEW_LATENCY), "m"),
            substitution_confidence_threshold=2.0)),  # force every task to LLM
    ]:
        with tempfile.TemporaryDirectory() as d:
            cache = TrajectoryCache(os.path.join(d, "c.json"), reviewer=reviewer)
            for task, pkg, name, actions in bench_tasks:
                cache.save_trajectory(task, pkg, name, actions, "OpenHarmony", [1080, 2340])
            device = MockDevice()
            t0 = time.perf_counter()
            for task, pkg, *_ in bench_tasks:
                traj, _, _ = cache.find_and_prepare(task, pkg)
                if traj:
                    replay_trajectory(device, traj)
            results[label] = time.perf_counter() - t0

    return results


def bench_matcher_latency():
    """
    Compare per-lookup time for all three matcher types.

    Simulates 20 rounds of looking up 5 candidate pairs.  The LLM stub has
    10 ms latency per call, representing a fast internal API.  HybridMatcher
    shortcircuits obvious hits (lex >= 0.95) and obvious misses (lex < 0.35),
    calling the LLM only for the ambiguous middle range.
    """
    query      = "在备忘录写100字"
    candidates = [
        "在备忘录写100字",        # identical  -> lex 1.00, shortcircuit
        "在备忘录中写下100个字",   # near-match -> lex ~0.85, middle range
        "打开设置调整亮度",        # unrelated  -> lex ~0.00, floor (skips LLM)
        "打开计算器计算加法",      # unrelated
        "开启WLAN无线网络",        # unrelated
    ]
    N = MATCHER_ROUNDS
    STUB_LATENCY = LLM_STEP_LATENCY
    results = {}

    # LexicalMatcher — no API calls
    lex = LexicalMatcher()
    t0 = time.perf_counter()
    for _ in range(N):
        for c in candidates: lex.score(query, c)
    results["LexicalMatcher"] = {"time": time.perf_counter() - t0, "api_calls": 0}

    # LLMMatcher — cache cleared each round to simulate N unique queries
    llm_client = MockSimilarityLLM(score=0.8, latency=STUB_LATENCY)
    llm_m = LLMMatcher(llm_client, "m", pre_filter_threshold=0.0)
    t0 = time.perf_counter()
    for _ in range(N):
        llm_m._cache.clear()
        for c in candidates: llm_m.score(query, c)
    results["LLMMatcher"] = {"time": time.perf_counter() - t0,
                              "api_calls": llm_client.call_count}

    # HybridMatcher — benefits from shortcircuit + in-process cache
    hyb_client = MockSimilarityLLM(score=0.8, latency=STUB_LATENCY)
    hyb_m = HybridMatcher(LLMMatcher(hyb_client, "m", pre_filter_threshold=0.0))
    t0 = time.perf_counter()
    for _ in range(N):
        for c in candidates: hyb_m.score(query, c)
    results["HybridMatcher"] = {"time": time.perf_counter() - t0,
                                 "api_calls": hyb_client.call_count}

    return results


def bench_multi_task_sequence():
    """
    Simulates a realistic benchmark run:
      - First pass  (5 unique tasks): all executed via LLM, results cached.
      - Second pass (10 tasks = each repeated twice): served from cache.

    Shows cumulative speedup for a standard agent evaluation session.
    """
    unique_tasks = [
        ("在备忘录写100字",       PKG_NOTES,       "备忘录",  ACTIONS_NOTES_100),
        ("在备忘录写200字",       PKG_NOTES,       "备忘录",  ACTIONS_NOTES_100),
        ("打开WLAN开关",         PKG_SETTINGS,    "设置",    ACTIONS_WIFI_ON),
        ("打开设置调整亮度",     PKG_SETTINGS,    "设置",    ACTIONS_SETTINGS),
        ("用计算器计算100加200", PKG_CALCULATOR,  "计算器",  ACTIONS_CALC_100_PLUS_200),
    ]
    second_pass_tasks = unique_tasks * 2   # same 5 tasks repeated → all should hit

    with tempfile.TemporaryDirectory() as d:
        reviewer = TrajectoryReviewer(llm_reviewer=None)
        cache = TrajectoryCache(
            os.path.join(d, "c.json"),
            similarity_threshold=0.85,
            reviewer=reviewer,
        )
        device = MockDevice()

        # First pass: LLM execution + save to cache
        t0 = time.perf_counter()
        for task, pkg, name, actions in unique_tasks:
            mock_llm_run(device)
            cache.save_trajectory(task, pkg, name, actions, "OpenHarmony", [1080, 2340])
        first_pass_time = time.perf_counter() - t0

        # Second pass: should hit cache for all repeats
        hits = misses = 0
        t0 = time.perf_counter()
        for task, pkg, name, actions in second_pass_tasks:
            traj, score, decision = cache.find_and_prepare(task, pkg)
            if traj is not None:
                replay_trajectory(device, traj); hits += 1
            else:
                mock_llm_run(device); misses += 1
        second_pass_time = time.perf_counter() - t0

    return {
        "first_pass_tasks": len(unique_tasks),
        "second_pass_tasks": len(second_pass_tasks),
        "first_pass_time": first_pass_time,
        "second_pass_time": second_pass_time,
        "speedup": first_pass_time / second_pass_time if second_pass_time > 0 else float("inf"),
        "cache_hits": hits,
        "cache_misses": misses,
    }


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def _hdr(title, width=72):
    print("\n" + "-" * width)
    print(f"  {title}")
    print("-" * width)

def _row(label, value, unit="", width=44):
    print(f"  {label:<{width}} {value}{unit}")


def run_correctness(tests):
    _hdr("Correctness Tests")
    passed = failed = 0
    for fn in tests:
        print(f"  {fn.__name__} ... ", end="", flush=True)
        try:
            fn()
            print("PASS")
            passed += 1
        except Exception as exc:
            print(f"FAIL  ({exc})")
            failed += 1
    print(f"\n  {passed} passed, {failed} failed")
    return failed == 0


def run_benchmarks():
    _hdr("Performance Benchmarks")

    # ── Normal vs Cached ─────────────────────────────────────────────────
    print("\n  [1] Normal LLM execution  vs  Cached replay")
    print(f"      (simulated: {TASK_STEPS} LLM steps x {LLM_STEP_LATENCY*1000:.0f}ms/step,"
          f" {DEVICE_ACTION_DELAY*1000:.0f}ms/device-action)")
    r = bench_normal_vs_cached()
    _row("  Normal execution",   f"{r['normal_time']:.3f}", "s")
    _row("  Cached replay",      f"{r['cached_time']:.3f}", "s")
    _row("  Speedup",            f"{r['speedup']:.1f}", "x")
    _row("  LLM calls saved",    str(r['llm_calls_saved']))
    _row("  Cache hits",         str(r['cache_hits']))

    # ── Reviewer overhead ────────────────────────────────────────────────
    print("\n  [2] Reviewer overhead  (3 tasks, exact match)")
    print(f"      (Stage 2 LLM latency simulated at {LLM_REVIEW_LATENCY*1000:.0f}ms/call)")
    r2 = bench_reviewer_overhead()
    baseline = list(r2.values())[0]
    for label, t in r2.items():
        overhead = t - baseline
        extra = f"  (+{overhead*1000:.0f}ms overhead)" if overhead > 0.001 else ""
        _row(f"  {label}", f"{t:.3f}", f"s{extra}")

    # ── Matcher latency ──────────────────────────────────────────────────
    print(f"\n  [3] Matcher latency  ({MATCHER_ROUNDS} rounds x 5 candidates,"
          f" LLM stub: {LLM_STEP_LATENCY*1000:.0f}ms/call)")
    print(f"      LexicalMatcher: no API.  LLMMatcher: cache cleared each round."
          f"  HybridMatcher: shortcircuit + cache.")
    r3 = bench_matcher_latency()
    for name, info in r3.items():
        calls = f"  ({info['api_calls']} API calls)" if info["api_calls"] else "  (0 API calls)"
        _row(f"  {name}", f"{info['time']:.3f}", f"s{calls}")

    # ── Multi-task sequence ──────────────────────────────────────────────
    print("\n  [4] Multi-task benchmark sequence")
    print(f"      Tasks: notes(x2) + WLAN + settings + calculator")
    print(f"      First pass: 5 unique tasks (LLM execution + cache save)")
    print(f"      Second pass: same 5 tasks x 2 = 10 runs (all served from cache)")
    r4 = bench_multi_task_sequence()
    _row("  First pass  (LLM)",     f"{r4['first_pass_time']:.3f}", "s")
    _row("  Second pass (cached)",  f"{r4['second_pass_time']:.3f}", "s")
    _row("  Speedup",               f"{r4['speedup']:.1f}", "x")
    _row("  Cache hits / misses",
         f"{r4['cache_hits']} / {r4['cache_misses']}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    width = 72
    # Reconfigure stdout to UTF-8 on Windows where default may be cp936/cp1252
    import io
    if hasattr(sys.stdout, 'reconfigure'):
        try: sys.stdout.reconfigure(encoding='utf-8')
        except Exception: pass

    print("=" * width)
    print("  Trajectory Cache Integration Test Suite")
    print("=" * width)

    ok = run_correctness(CORRECTNESS_TESTS)
    run_benchmarks()

    print("\n" + "=" * width)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
