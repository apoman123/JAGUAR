"""LGD-2 corruption-generator tests (proposal §7.1, plan P6.5/P6.9).

Pure numpy — runs locally without torch (INTERFACES §0.3): the four
text-level corruptions (shuffle / merge / over_split / object_swap) are
tested on synthetic decompositions, plus the two JEPA-native latent
corruptions (latent_inconsistent via segmentation change-point statistics;
unreachable via an injected predictor-energy callback) and the pluggable
registry / injection machinery.
"""

from __future__ import annotations

import numpy as np
import pytest

from jaguar.training.stage_d_lgd import (
    CORRUPTIONS,
    CORRUPTION_NAMES,
    LATENT_CORRUPTIONS,
    TEXT_CORRUPTIONS,
    DecompositionSample,
    apply_corruption,
    build_corruptors,
    build_dpo_pairs,
    corrupt_latent_inconsistent,
    corrupt_merge,
    corrupt_object_swap,
    corrupt_over_split,
    corrupt_shuffle,
    corrupt_unreachable,
    render_decomposition,
)

T_FRAMES = 36
N_SEG = 3
SEG_LEN = 12


def _make_sample(steps=None, seed=0) -> DecompositionSample:
    """Synthetic sample: 3 regime-change latent segments, 3 sub-task steps.

    Args:
        steps: Optional explicit sub-task texts.
        seed: RNG seed for the latent stream.

    Returns:
        A :class:`DecompositionSample` with z_stream / boundaries / goals.
    """
    rng = np.random.default_rng(seed)
    P, d = 4, 8
    z = np.zeros((T_FRAMES, P, d))
    for i in range(N_SEG):
        regime = rng.normal(size=(P, d))
        z[i * SEG_LEN : (i + 1) * SEG_LEN] = regime + 0.01 * rng.normal(
            size=(SEG_LEN, P, d)
        )
    steps = steps or ["pick up the red cup", "wipe the wooden table", "place the cup on the blue plate"]
    goals = [rng.normal(size=(P, d)) for _ in range(len(steps))]
    return DecompositionSample(
        trajectory_id="traj_test",
        task_id="task_test",
        scene_id="scene_test",
        instruction="pick up the red cup, wipe the wooden table, and place the cup on the blue plate",
        steps=list(steps),
        boundaries=[SEG_LEN, 2 * SEG_LEN, T_FRAMES],
        z_stream=z,
        goals=goals,
    )


# -- registry / dispatch ------------------------------------------------------


def test_registry_has_six_corruptions():
    """The registry covers exactly the six §7.1 corruption names."""
    assert tuple(CORRUPTIONS) == CORRUPTION_NAMES
    assert len(CORRUPTION_NAMES) == 6
    assert set(TEXT_CORRUPTIONS).isdisjoint(set(LATENT_CORRUPTIONS))


def test_apply_corruption_dispatch_and_unknown():
    """apply_corruption dispatches by name; unknown names raise ValueError."""
    s = _make_sample()
    out = apply_corruption("shuffle", s, np.random.default_rng(0))
    assert isinstance(out, DecompositionSample)
    with pytest.raises(ValueError, match="unknown corruption"):
        apply_corruption("nope", s)


# -- corruption 1: shuffle (相邻互換) ------------------------------------------


def test_shuffle_is_adjacent_transposition():
    """shuffle swaps exactly one adjacent pair; the multiset is preserved."""
    s = _make_sample()
    out = corrupt_shuffle(s, np.random.default_rng(7))
    assert sorted(out.steps) == sorted(s.steps)
    diff = [i for i, (a, b) in enumerate(zip(s.steps, out.steps)) if a != b]
    assert len(diff) == 2 and diff[1] == diff[0] + 1
    assert out.steps[diff[0]] == s.steps[diff[1]]
    assert out.steps[diff[1]] == s.steps[diff[0]]


def test_shuffle_deterministic_given_seed():
    """Same seed → identical corruption."""
    s = _make_sample()
    a = corrupt_shuffle(s, np.random.default_rng(3)).steps
    b = corrupt_shuffle(s, np.random.default_rng(3)).steps
    assert a == b


def test_shuffle_single_step_unchanged():
    """Fewer than two steps → unchanged (degenerate pair is skipped later)."""
    s = _make_sample(steps=["only one step"])
    out = corrupt_shuffle(s, np.random.default_rng(0))
    assert out.steps == ["only one step"]


# -- corruption 2: merge (相併——过粗) ------------------------------------------


def test_merge_reduces_count_and_joins_texts():
    """merge yields N−1 steps whose joined text contains both originals."""
    s = _make_sample()
    out = corrupt_merge(s, np.random.default_rng(1))
    assert len(out.steps) == len(s.steps) - 1
    joined = " ".join(out.steps)
    assert " and " in joined
    for part in (s.steps[0], s.steps[1], s.steps[2]):
        assert part in joined


def test_merge_separator_differs_from_render_join():
    """The merge join must not collide with the '; ' rendering separator."""
    s = _make_sample()
    out = corrupt_merge(s, np.random.default_rng(1))
    assert render_decomposition(out.steps) != render_decomposition(s.steps)


# -- corruption 3: over_split (模板拆碎——过细) ----------------------------------


def test_over_split_increases_count_and_preserves_words():
    """over_split yields N+1 steps; the word multiset is preserved."""
    s = _make_sample()
    out = corrupt_over_split(s, np.random.default_rng(5))
    assert len(out.steps) == len(s.steps) + 1
    # compare raw step words (not the "; "-joined render, whose separator
    # glues onto neighbouring tokens)
    words_in = " ".join(s.steps).split()
    words_out = " ".join(out.steps).split()
    assert sorted(words_in) == sorted(words_out)


def test_over_split_template_injection():
    """A custom template callable replaces the raw word split (模板拆碎 hook)."""
    s = _make_sample(steps=["lift the box"])
    out = corrupt_over_split(
        s, np.random.default_rng(0),
        template=lambda text: ["reach the box", "grasp the box", "move the box"],
    )
    assert out.steps == ["reach the box", "grasp the box", "move the box"]


# -- corruption 4: object_swap (場景物件替換) -----------------------------------


def test_object_swap_replaces_a_scene_noun():
    """object_swap changes exactly one content noun to another scene noun."""
    s = _make_sample()
    out = corrupt_object_swap(s, np.random.default_rng(11))
    assert out.steps != s.steps
    changed = [i for i, (a, b) in enumerate(zip(s.steps, out.steps)) if a != b]
    assert len(changed) == 1
    a_words = s.steps[changed[0]].split()
    b_words = out.steps[changed[0]].split()
    assert len(a_words) == len(b_words)
    moved = [i for i, (x, y) in enumerate(zip(a_words, b_words)) if x != y]
    assert len(moved) == 1
    # the replacement noun must come from the scene's own noun vocabulary
    scene_nouns = {w for step in s.steps for w in step.split() if len(w) >= 3}
    assert b_words[moved[0]] in scene_nouns


def test_object_swap_pool_fallback():
    """With a single distinct scene noun, the injected pool supplies the swap."""
    s = _make_sample(steps=["pick up the cup", "place the cup down"])
    out = corrupt_object_swap(
        s, np.random.default_rng(2), object_pool=["cup", "bottle", "plate"]
    )
    assert out.steps != s.steps
    assert any("bottle" in w or "plate" in w for step in out.steps for w in step.split())


def test_object_swap_no_candidate_unchanged():
    """No swappable noun and no pool → unchanged (pair skipped as degenerate)."""
    s = _make_sample(steps=["go", "now"])
    out = corrupt_object_swap(s, np.random.default_rng(0))
    assert out.steps == s.steps


# -- corruption 5: latent_inconsistent (JEPA-native 低變點切分) ------------------


def test_latent_inconsistent_moves_boundary_to_low_change():
    """The moved boundary lands on a low-change (low frame-distance) frame."""
    from jaguar.data.segmentation import frame_distances

    s = _make_sample()
    out = corrupt_latent_inconsistent(s, np.random.default_rng(4), quantile=0.25)
    assert out.boundaries != s.boundaries
    assert len(out.boundaries) == len(s.boundaries)
    dists = frame_distances(s.z_stream)
    thr = float(np.quantile(dists, 0.25))
    moved = [
        (old, new)
        for old, new in zip(s.boundaries, out.boundaries)
        if old != new
    ]
    assert len(moved) == 1
    _old, new = moved[0]
    assert dists[new - 1] <= thr  # cut where the latent barely changes (§7.1 neg 5)
    # ordering stays valid (boundaries strictly increasing, last == T)
    assert all(a < b for a, b in zip(out.boundaries, out.boundaries[1:]))
    assert out.boundaries[-1] == T_FRAMES


def test_latent_inconsistent_preserves_total_words():
    """Word redistribution between the two affected steps conserves words."""
    s = _make_sample()
    out = corrupt_latent_inconsistent(s, np.random.default_rng(4))
    assert len(out.steps) == len(s.steps)
    n_in = len(render_decomposition(s.steps).split())
    n_out = len(render_decomposition(out.steps).split())
    assert n_in == n_out


def test_latent_inconsistent_requires_latents():
    """Missing z_stream/boundaries → clear ValueError (§7.1 neg 5 needs latents)."""
    s = _make_sample()
    s.z_stream = None
    with pytest.raises(ValueError, match="z_stream"):
        corrupt_latent_inconsistent(s, np.random.default_rng(0))


# -- corruption 6: unreachable (JEPA-native 高能量目標) --------------------------


def test_unreachable_picks_argmax_energy_goal():
    """The injected energy callback selects the most unreachable candidate."""
    s = _make_sample()
    # energy = distance from the sample's first goal; make candidate 2 far away
    ctx = np.asarray(s.goals[0])
    far = ctx + 50.0
    pool = [("near_obj", ctx + 0.1), ("far_obj", far)]
    out = corrupt_unreachable(
        s, np.random.default_rng(6),
        energy_fn=lambda g, c: float(np.mean(np.abs(g - c))),
        candidate_goals=pool,
    )
    # the target step's goal is replaced by the argmax-energy candidate
    energies = [float(np.mean(np.abs(g - ctx))) for g in out.goals]
    assert out.goals is not None
    assert any(np.allclose(g, far) for g in out.goals)
    assert max(energies) == pytest.approx(float(np.mean(np.abs(far - ctx))))
    # text was updated to reference the unreachable object name
    assert any("far_obj" in step for step in out.steps)


def test_unreachable_default_pool_from_own_goals():
    """Without an injected pool, candidates default to the sample's own goals."""
    s = _make_sample()
    out = corrupt_unreachable(s, np.random.default_rng(8))
    assert out.steps != s.steps  # text always updated (noun swap or append)


def test_unreachable_without_any_goals_raises():
    """No goals and no pool → clear ValueError (no energy signal)."""
    s = _make_sample()
    s.goals = None
    with pytest.raises(ValueError, match="candidate_goals"):
        corrupt_unreachable(s, np.random.default_rng(0))


# -- pluggable injection machinery ----------------------------------------------


def test_build_corruptors_callable_override():
    """A callable injection fully replaces the default generator."""
    def my_shuffle(sample, rng):
        return sample.with_steps(list(reversed(sample.steps)))

    corruptors = build_corruptors(["shuffle"], injections={"shuffle": my_shuffle})
    s = _make_sample()
    out = corruptors["shuffle"](s, np.random.default_rng(0))
    assert out.steps == list(reversed(s.steps))


def test_build_corruptors_dict_kwargs_binding():
    """A dict injection binds kwargs onto the default generator."""
    corruptors = build_corruptors(
        ["object_swap"],
        injections={"object_swap": {"object_pool": ["cup", "bottle"]}},
    )
    s = _make_sample(steps=["pick up the cup", "put the cup down"])
    out = corruptors["object_swap"](s, np.random.default_rng(2))
    assert out.steps != s.steps


def test_build_corruptors_unknown_name():
    """Unknown injection name → ValueError."""
    with pytest.raises(ValueError, match="unknown corruption"):
        build_corruptors(["bogus"])


# -- pair building ---------------------------------------------------------------


def test_build_dpo_pairs_all_six_non_degenerate():
    """Every corruption produces at least one non-degenerate pair on the fixture."""
    s = _make_sample()
    corruptors = build_corruptors()
    pairs, stats = build_dpo_pairs([s], corruptors, rng=np.random.default_rng(0))
    assert set(stats) == set(CORRUPTION_NAMES)
    covered = {p.corruption for p in pairs}
    assert covered == set(CORRUPTION_NAMES), f"missing: {set(CORRUPTION_NAMES) - covered}"
    for p in pairs:
        assert p.rejected_text != p.chosen_text
        assert p.prompt_text.startswith("decompose task:")


def test_build_dpo_pairs_kwargs_filtering():
    """Global kwargs reach only the generators whose signature accepts them."""
    s = _make_sample()
    corruptors = build_corruptors()
    # candidate_goals is only accepted by corrupt_unreachable — forwarding it
    # globally must not break the other generators
    pairs, _stats = build_dpo_pairs(
        [s], corruptors, rng=np.random.default_rng(0),
        candidate_goals=[("far_obj", np.asarray(s.goals[0]) + 99.0)],
    )
    assert {p.corruption for p in pairs} == set(CORRUPTION_NAMES)