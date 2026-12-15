# Guance Upgrade Prompt — Phase 0.5b Calibrated Opening Doubling (`R6`)

Copy and paste the prompt below directly to the Guance repository (`D:\project\guance`) agent.

---

## Task: Upgrade Track-A Opening Doubling Policy to Calibrated Phase 0.5b Rule (`R6`)

### 1. Background & Artifact-Backed Calibration Evidence (DanKS v4 Phase 0.5b)
All metrics below are persisted verbatim in `d:\project\DanKS\versions\v4\artifacts\phase05_doubling_calibration.json` (with frozen 1,750-game simulation cache in `d:\project\DanKS\versions\v4\artifacts\phase05_sim_rows_1750.json`):

- **Empirical dataset**: 1,652 real Tencent seat-hands across 413 verified 4-seat games, 5-fold game-grouped CV under conservative marginal `WIN*0.93 / LOSS*1.00` bankruptcy haircut (plus `WIN*0.90/0.95/1.00` sensitivity and 4k fixed-rake invariance verification: `max |ΔEV| = 0.0`).
- **Independent stratified simulation**: 1,750 targeted games (`250 deals/bin × 7 bins`, `u000050 + NewRet-v3` vs `3× FableDan`, exact `1:2:4` Tencent GM), analyzed with exact **Horvitz-Thompson population weights** (`w_b = P_b / n_b` from 50,000 scanned deals) and **outcome-conditional empirical opponent doubling** (`d_opp_win[b] < d_opp_loss[b]` in 8/8 real bins, correcting `Cov(d_opp, gm | b) < 0` bias) with joint empirical-cluster + stratified-sim bootstrap.
- **Control-card lift inside `[6.0, 7.3)` confirmed in BOTH datasets (strictly TWO-SIDED tests)**:
  - Real Tencent seats (`n=296`): `n_bombs >= 1 & n_wild + n_joker >= 2` (`n=191`) achieves **`68.06% WR, +1.3453 marg EV [+0.8787, +1.7857]`** vs complement (`n=105`) **`44.76% WR, -0.3738 marg EV [-1.0423, +0.2777]`** (with empirical `[6.0, 6.8) & ctrl <= 1` trap at `n=73, 38.36% WR, -0.9781 marg EV`).
  - Independent `u000050` simulation (`n=681`, Horvitz-Thompson population-reweighted, zero data leakage):
    - `n_bombs >= 1 & ctrl >= 2` (`n=418`): HT **`79.84% WR, +1.591 cap93 E[gm] [+1.353, +1.818]`** vs complement (`n=263`) HT **`72.04% WR, +1.147 [+0.834, +1.453]`**.
    - HT lift = **`+7.80pp WR`** (two-sided `z = +2.214, p = 0.0268`; stratified within-bin perm two-sided `p = 0.0264`) and **`+0.444 cap93 E[gm] [+0.069, +0.838]`** (stratified within-bin perm **two-sided `p = 0.0224`**).
    - Driving wild-card component `n_wild >= 1` (`n=411`) vs `n_wild == 0` (`n=270`): HT **`+11.26pp WR`** (`81.48%` vs `70.22%`, two-sided `z p = 0.0013`) and **`+0.684 cap93 E[gm] [+0.316, +1.057]`** (stratified within-bin perm **two-sided `p = 0.0014`**).
- **Winning rule `R6` vs current `R0 (score >= 7.30)`**:
  - **Rule**: `score >= 7.00 OR (score >= 6.00 AND n_bombs >= 1 AND (n_wild + n_joker) >= 2)`
  - Real 1,652-seat CV (`WIN*0.93`): Dbl `12.5% -> 25.3%`, EV/dbl `+1.296 -> +1.304` (cluster 95% CI `[+1.022, +1.588]`), **`+64,976 -> +132,024 Beans/100g @ 4k` (+103%)**, `5/5` folds positive (worst fold `+102,789`, `2.44×` vs `R0`), `4k-only +161,348`.
  - Independent 1,750-game sim (HT + covariance-adjusted `d_opp`, joint 95% CI): Dbl `11.1% -> 23.1%`, cap93 E[gm]/dbl `+1.475 -> +1.530 [+1.380, +1.675]`, **`+75,032 -> +163,138 [+143,411, +182,648] Beans/100g @ 4k` (+117%)**.
  - 320 strong-model game backtest (4k norm, total-2x cap `0.93` -> effective `0.86` marginal cap): EV/g `+1,639 [-385, +3,635] -> +2,455 [+252, +4,608]`, Sharpe `+0.0915 -> +0.1236` (`+35%`), MaxDD `-200,720 -> -191,600`, worst single game unchanged (`-48,000`), stays net-positive even at `2,000` beans/game table rake (`+455/g` vs `R0`'s `-361/g`).
  - 89 afternoon 4k games (solvency-conserving counterfactual, zero phantom beans from bankrupt opponents): `R0 = -90,615 (+0 vs Actual)` -> **`R6 = -50,535 (+40,080 vs Actual)`**.

### 2. Exact File Touchpoints & Required Code Changes
Reference implementation: `d:\project\DanKS\versions\v4\DanKS_v4\doubling\policy.py`.

1. **`D:\project\guance\src\guance\domain\opening_strength.py`**:
   - Keep `extract_opening_hand_features` Formula-A scoring **100% unchanged** (including red-wild check `card_parts(code)[:2] == (2, level)` so both `copy=0` and `copy=1` heart level cards are counted identically; NEVER `code == ((2 << 4) | level)`).
   - Add read-only `@property` helpers on `OpeningHandFeatures` (zero constructor/field breaking changes):
     - `n_bombs -> int`: `self.nat_4 + self.nat_5 + self.nat_6p + self.has_nat_sf + self.four_kings`
     - `n_joker -> int`: `4 if self.four_kings else (self.eff_rj + self.eff_bj)`
     - `n_control -> int`: `self.n_wild + self.n_joker`
   - Update constants and `__all__`:
     - `POLICY_VERSION: str = "phase05b_r6"`
     - `DEFAULT_DOUBLE_THRESHOLD: float = 7.00` (was `7.30`)
     - `DOUBLE_2X_THRESHOLD: float = DEFAULT_DOUBLE_THRESHOLD`
     - `CONTROL_GUARD_SCORE_THRESHOLD: float = 6.00`
     - `CONTROL_GUARD_MIN_BOMBS: int = 1`
     - `CONTROL_GUARD_MIN_CONTROL: int = 2`
   - Update `evaluate_opening_double(...)` (backward-compatible signature + return type `OpeningDoubleDecision`):
     - Add optional keyword arguments:
       - `use_control_guard: bool = True`
       - `control_guard_threshold: float = CONTROL_GUARD_SCORE_THRESHOLD`
       - `control_guard_min_bombs: int = CONTROL_GUARD_MIN_BOMBS`
       - `control_guard_min_control: int = CONTROL_GUARD_MIN_CONTROL`
     - **NEW fail-closed validation guards to add** (not previously present in `opening_strength.py`):
       1. Handle `resolved_mode == "manual"` and `"always_no_double"` **BEFORE** rejecting malformed thresholds so `"manual"` always returns `action="none", decision="manual"` regardless of threshold values.
       2. In selective modes (`selective_2x` / `selective_2x_dry_run`), add strict finite-float parsing (`math.isfinite`, rejecting `bool` / `NaN` / `Inf` / non-numeric) for `threshold` and (when `use_control_guard` is active) `control_guard_threshold`, and strict non-negative `int` parsing (`type(x) is int and x >= 0`, rejecting `bool`, `None`, `float`, negatives) for `control_guard_min_bombs` and `control_guard_min_control` — failing closed to `decision="fallback_no_double", reason="invalid_threshold"` without raising `TypeError`.
       3. Add explicit `if any(type(c) is not int for c in hand):` check **BEFORE** `len(set(hand)) != 27` (so `bool` elements like `True` fail closed as `reason="invalid_hand_card"` instead of colliding with `1` inside `set(hand)`).
     - Keep all existing fail-closed gates (`exchange_status != "none"` -> `exchange_active`, invalid `level` -> `level_unconfirmed`, `hand is None` / `len != 27` / duplicate wire codes -> `hand_incomplete`, malformed card -> `invalid_hand_card`).
     - Calibrated `R6` branch logic:
       - Primary: `feats.score >= cutoff` -> `reason = f"score>={cutoff:.2f}"`
       - Control-guarded: `elif guard_enabled and feats.score >= guard_cutoff and feats.n_bombs >= guard_min_bombs and feats.n_control >= guard_min_control` -> `reason = f"score>={guard_cutoff:.2f}&b>={guard_min_bombs}&ctrl>={guard_min_control}"`
       - Else: `action="no_double", decision="no_double", reason="below_threshold", would_double=False`.
     - Zero heavy imports (pure stdlib + `guance.domain.cards.card_parts`), `< 0.1 ms/hand`.
   - **4x Super-Double Explicitly Remains GATED / Disabled**:
     - Do **NOT** enable `4x` super-double clicking in Guance yet.
     - 4x remains gated pending: (a) paid super-double card bean cost confirmation against calibrated break-even (`str >= 9.0` empirical `+14,221 [+7,577, +20,526]` / HT+Cov-adj sim `+14,098 [+10,421, +17,672]` @ 4k under conservative total-4x cap `0.85` / effective `0.77` marginal cap; `+17,368` emp / `+17,088` sim under `WIN*0.90` marginal cap), and (b) verified 4x button vision template & click-safety guards.
     - Keep `DoubleAction = Literal["none", "no_double", "double_2x"]`.

2. **`D:\project\guance\src\guance\bootstrap.py:300-327`** (`_build_strategy_metadata_provider`):
   - Now that `DOUBLE_2X_THRESHOLD`, `POLICY_VERSION`, and `CONTROL_GUARD_SCORE_THRESHOLD` are exported by `opening_strength.py`, update lines `322-326` to record:
     - `cached["double_threshold"] = float(DOUBLE_2X_THRESHOLD)` (`7.0`)
     - `cached["double_policy"] = POLICY_VERSION` (`"phase05b_r6"`)
     - `cached["control_guard_threshold"] = float(CONTROL_GUARD_SCORE_THRESHOLD)` (`6.0`)

3. **`D:\project\guance\src\guance\presentation\qml\AssistantPage.qml:338, 556`**:
   - Update both hardcoded `"强牌 2× 加倍（≥7.30）"` UI strings (tooltip at line `338` and `MenuItem` at line `556`) to reflect the calibrated Phase 0.5b rule (e.g., `"强牌 2× 加倍（≥7.00 / 控牌≥6.00）"`).

### 3. Exact Existing Tests to Update & New Tests to Add
1. **`D:\project\guance\tests\domain\test_opening_strength.py`**:
   - Update the **3 existing test assertions** that intentionally cross the new `R6` boundary:
     - **Lines `168–169`** (`g0009`, `score=7.00`): now returns `action="double_2x"`, `reason="score>=7.00"` (update assertion; verifies primary `7.00` cutoff).
     - **Lines `224–225`** (`sf_lvl_hand`, `score=7.20`): now returns `action="double_2x"`, `reason="score>=7.00"` (update assertion; keep exact `score == 7.20` non-double-count assertion!).
     - **Lines `378–380`** (`_borderline_hand_690`, `score=6.90`, `n_bombs=1, n_control=2`): now returns `action="double_2x"`, `reason="score>=6.00&b>=1&ctrl>=2"` (verify control-guard trigger!).
     - *(Note: lines `187–188` `lvl4_cards` and `202–203` `lvl5_cards` have `score=6.10, n_control=1 < 2`, so they remain `no_double`!)*
   - Add unit tests covering:
     - Low-control `[6.0, 7.0)` hand (`score=6.45, n_bombs=3, n_control=1`) -> `no_double` (`below_threshold`).
     - Bombless high-control `[6.0, 7.0)` hand (`score=6.35, n_bombs=0, n_control=5`) -> `no_double` (`n_bombs >= 1` guard enforced).
     - `use_control_guard=False` on `_borderline_hand_690` -> `no_double`.
     - Both `copy=0` and `copy=1` heart-level red-wild cards counted identically.
     - New fail-closed guards: `manual` mode with `threshold=float("nan")` still returns `action="none", decision="manual"`; selective mode with `threshold=True/NaN/Inf`, `control_guard_min_bombs=None/True/-1`, or `bool` card code fails closed without raising `TypeError`.
2. **`D:\project\guance\tests\vision\test_autoplay_engine.py:742, 762`**:
   - Line `742`: update `>= 7.30` check to `>= 7.00` (strong test hand is `7.45`, still satisfies both).
   - Line `762`: update `assert p2.double_reason == "score>=7.30"` -> `assert p2.double_reason == "score>=7.00"`.
3. Run pytest on `tests/domain/test_opening_strength.py`, `tests/vision/test_autoplay_engine.py`, `tests/integration/test_autoplay_bridge.py`, and any QML/UI tests referencing `autoplayDoubleSelectiveMenuItem`, and report exact pass counts.
