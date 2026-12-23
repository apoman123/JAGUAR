"""LatentDiscriminator tests (proposal §7.2 RAG-5; INTERFACES §4.5, §6).

W4 refactor (P10.3): config-based construction via
:class:`~jaguar.modeling.configuration_jaguar.JaguarDiscriminatorConfig`
(the old ``lgf_hidden`` kwarg is now a config field), plus save/load
round-trip coverage. Every pre-refactor case is kept (rank_auc known
answers, forward shape, hinge formula exactness, gradients, context-matched
pairs, missing/mismatch cond keys, capacity guard, separable-D AUC,
untrained-AUC range).

Torch-gated: every test skips cleanly where torch (or transformers) is
absent (local box); the tests run on the training server. All data here is
synthetic — MOCK — pipeline check only, not research results.
"""

from __future__ import annotations

import warnings

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from jaguar.modeling.configuration_jaguar import (  # noqa: E402
    JaguarDiscriminatorConfig,
)
from jaguar.modeling.modeling_discriminator import (  # noqa: E402
    LatentDiscriminator,
    rank_auc,
)


def _make_cond(b: int = 2, p: int = 9, d: int = 16) -> dict:
    """Synthetic cond dict with canonical summary widths (§2)."""
    return {
        "z_t": torch.randn(b, p, d),
        "subtask_emb": torch.randn(b, 256),
        "env": torch.randn(b, 64),
    }


def _tiny_config(**kw) -> JaguarDiscriminatorConfig:
    """Tiny discriminator config (hidden < lgf_hidden → guard 不觸發)."""
    defaults = dict(patch_dim=16, hidden=64, spectral_norm=False)
    defaults.update(kw)
    return JaguarDiscriminatorConfig(**defaults)


def test_rank_auc_known_answers():
    """rank_auc follows the canonical §2 convention (#{pos>neg}+0.5·ties)/(n·m)."""
    pos = torch.tensor([2.0, 3.0])
    neg = torch.tensor([1.0, 4.0])
    assert rank_auc(pos, neg) == pytest.approx(0.5)  # 2 wins, 0 ties / 4 pairs
    assert rank_auc(torch.tensor([1.0]), torch.tensor([1.0])) == pytest.approx(0.5)
    assert rank_auc(torch.tensor([3.0]), torch.tensor([1.0])) == pytest.approx(1.0)
    assert rank_auc(torch.tensor([1.0]), torch.tensor([3.0])) == pytest.approx(0.0)


def test_forward_shape_and_finite():
    """forward maps (B, P, d) + cond → (B,) finite realness scores."""
    torch.manual_seed(0)
    D = LatentDiscriminator(_tiny_config())
    g = torch.randn(5, 9, 16)
    scores = D(g, _make_cond(b=5))
    assert scores.shape == (5,)
    assert torch.isfinite(scores).all()


def test_d_loss_g_loss_hinge_formula():
    """d_loss/g_loss match the hinge formulas of §4.5 exactly."""
    torch.manual_seed(1)
    D = LatentDiscriminator(_tiny_config())
    cond = _make_cond(b=4)
    real = torch.randn(4, 9, 16)
    fake = torch.randn(4, 9, 16)
    d_real = D(real, cond)
    d_fake = D(fake, cond)
    expected_d = torch.relu(1.0 - d_real).mean() + torch.relu(1.0 + d_fake).mean()
    expected_g = torch.relu(1.0 - d_fake).mean()
    assert torch.allclose(D.d_loss(real, fake, cond), expected_d)
    assert torch.allclose(D.g_loss(fake, cond), expected_g)
    # scalar + finite
    for loss in (D.d_loss(real, fake, cond), D.g_loss(fake, cond)):
        assert loss.dim() == 0
        assert torch.isfinite(loss)


def test_hinge_gradients_flow():
    """Both hinge losses produce gradients (GAN training loop, §7.2)."""
    torch.manual_seed(2)
    D = LatentDiscriminator(_tiny_config())
    cond = _make_cond(b=4)
    real = torch.randn(4, 9, 16)
    fake = torch.randn(4, 9, 16) + 3.0
    loss = D.d_loss(real, fake, cond)
    loss.backward()
    grads = [p.grad for p in D.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


def test_context_matched_pairs_required():
    """d_loss/auc reject mismatched real/fake batches (context pairing)."""
    torch.manual_seed(3)
    D = LatentDiscriminator(_tiny_config())
    cond = _make_cond(b=4)
    real = torch.randn(4, 9, 16)
    fake = torch.randn(3, 9, 16)
    with pytest.raises(ValueError, match="context-matched"):
        D.d_loss(real, fake, cond)
    with pytest.raises(ValueError, match="context-matched"):
        D.auc(real, fake, cond)


def test_missing_cond_key_raises():
    """A missing cond key is a caller error (§2/§4.5)."""
    D = LatentDiscriminator(_tiny_config())
    cond = _make_cond(b=2)
    del cond["env"]
    with pytest.raises(ValueError, match="missing required key"):
        D(torch.randn(2, 9, 16), cond)


def test_cond_dim_mismatch_raises():
    """An explicit cond_dim that disagrees with the cond dict raises."""
    D = LatentDiscriminator(_tiny_config(cond_dim=999))
    with pytest.raises(ValueError, match="cond_dim"):
        D(torch.randn(2, 9, 16), _make_cond(b=2))


def test_capacity_guard():
    """D must stay below the LGF head unless spectrally normalized (§7.2).

    The guard reference width is now the ``lgf_hidden`` config field (old
    constructor kwarg); ``hidden >= lgf_hidden`` without spectral_norm is a
    hard error, with spectral_norm a warning.
    """
    # hidden >= lgf_hidden without spectral norm → hard error.
    with pytest.raises(ValueError, match="capacity guard"):
        LatentDiscriminator(_tiny_config(hidden=512, spectral_norm=False))
    # same width WITH spectral norm → allowed but warned.
    with pytest.warns(UserWarning, match="spectral_norm"):
        LatentDiscriminator(_tiny_config(hidden=512, spectral_norm=True))
    # lgf_hidden config field drives the guard (old kwarg → config).
    with pytest.raises(ValueError, match="capacity guard"):
        LatentDiscriminator(_tiny_config(hidden=100, lgf_hidden=64,
                                         spectral_norm=False))
    # default hidden (256) < LGF head (512) → clean construction.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        LatentDiscriminator(JaguarDiscriminatorConfig(patch_dim=16,
                                                      spectral_norm=False))


def test_hinge_sanity_separable_data_auc_near_one():
    """Trained on well-separated synthetic real/fake → D-AUC ≈ 1.0 (§7.2).

    Context-matched pairs: the same cond for real and fake, so D cannot use
    task-level shortcuts (§7.2 RAG-5). MOCK — pipeline check only, not
    research results. Runtime target < 60 s.
    """
    torch.manual_seed(0)
    D = LatentDiscriminator(_tiny_config())
    b, p = 32, 9
    cond = _make_cond(b=b, p=p, d=16)
    real = torch.randn(b, p, 16)  # MOCK: real ≈ N(0, 1)
    fake = torch.randn(b, p, 16) + 4.0  # MOCK: fake well separated
    opt = torch.optim.Adam(D.parameters(), lr=1e-2)
    losses = []
    for _ in range(600):
        loss = D.d_loss(real, fake, cond)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(l == l for l in losses)  # no NaN
    first = sum(losses[:30]) / 30
    last = sum(losses[-30:]) / 30
    assert last < first, f"hinge loss did not decrease: {first:.4f} -> {last:.4f}"
    auc = D.auc(real, fake, cond)
    assert isinstance(auc, float)
    assert auc >= 0.95, f"expected D-AUC ≈ 1.0 on separable data, got {auc:.3f}"


def test_auc_range_random_scores():
    """auc() returns a float in [0, 1] on untrained scores."""
    torch.manual_seed(4)
    D = LatentDiscriminator(_tiny_config())
    cond = _make_cond(b=8)
    real = torch.randn(8, 9, 16)
    fake = torch.randn(8, 9, 16)
    auc = D.auc(real, fake, cond)
    assert 0.0 <= auc <= 1.0


def test_config_round_trip(tmp_path):
    """save_pretrained / from_pretrained preserves config + weights (§6.3).

    Runs with the config default ``spectral_norm=True`` so the SN
    parametrization entries (weight/u/v) are covered by the round-trip.
    """
    torch.manual_seed(5)
    D = LatentDiscriminator(JaguarDiscriminatorConfig(patch_dim=16))
    D.save_pretrained(tmp_path)
    loaded = LatentDiscriminator.from_pretrained(tmp_path)
    assert isinstance(loaded.config, JaguarDiscriminatorConfig)
    for field in ("patch_dim", "cond_dim", "hidden", "spectral_norm",
                  "lgf_hidden"):
        assert getattr(loaded.config, field) == getattr(D.config, field), field
    sd_model, sd_loaded = D.state_dict(), loaded.state_dict()
    assert set(sd_model) == set(sd_loaded)
    for k in sd_model:
        assert torch.equal(sd_model[k], sd_loaded[k]), f"weight mismatch: {k}"
    # Loaded model scores identically. NOTE: ``from_pretrained`` returns the
    # model in **eval** mode (transformers convention), and torch's SN power
    # method mutates ``_u``/``_v`` in-place only in training mode — so the
    # comparison runs both models in eval mode for bit-exact determinism.
    D.eval()
    torch.manual_seed(6)
    g = torch.randn(3, 9, 16)
    cond = _make_cond(b=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        s_orig = D(g, cond)
        s_loaded = loaded(g, cond)
    assert torch.equal(s_orig, s_loaded)
    assert torch.isfinite(s_loaded).all()