# Practice near the deaths: plan

**Spec:** docs/superpowers/specs/2026-12-20-practice-near-deaths-design.md

### Task 1 (T-775): trouble spots in `player/practice_env.py`
- `Attempt` gains `from_start: bool = True`.
- `PracticeEnv(..., spots: bool = True, rng)`: constants `SPOT_EVERY = 40`, `SPOT_KEEP = 3`,
  `SPOTS_MOST = 24`, `START_SHARE = 0.5`. Moments via `adapter.save_state()`, let go with
  `adapter.release_state()`. Only when the adapter has `Capability.SAVE_STATES` and the map a
  lives value.
- Tests (practice game / made-up game): a death makes a spot; spots capped at 24 and
  released; about half of resets start at a spot once there is one; a try from a spot is
  `from_start=False`; no spots without lives; no memory writes at any time.

### Task 2 (T-776): counted tries and the moving headline
- `CurvePoint.by_level: tuple[float, ...] = ()` (old lines load). Farm builds points from
  `from_start` attempts only.
- `learn_session` headline: first level with round(share * 10) < 10, "Clears level N in
  k of 10 tries"; past every level seen, the next level at 0 of 10; no level count: as now.
- Tests: headline for [0.9] → level 1, 9 of 10; [1.0, 0.6] → level 2, 6 of 10; [1.0] →
  level 2, 0 of 10; old point without by_level → as before; farm ignores spot tries.
