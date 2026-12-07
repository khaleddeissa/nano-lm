import torch

from nano_lm.config import PRESETS, get_config
from nano_lm.model import KVCache, NanoLM, load_model, save_weights


def tiny():
    torch.manual_seed(0)
    return NanoLM(get_config("nano-tiny", vocab_size=300)).eval()


def test_param_count_matches_formula():
    for name in ("nano-tiny", "nano-100m"):
        cfg = get_config(name)
        assert NanoLM(cfg).num_parameters() == cfg.num_params()


def test_preset_sizes_are_in_expected_range():
    sizes = {n: c.num_params() / 1e6 for n, c in PRESETS.items()}
    assert 60 < sizes["nano-100m"] < 140
    assert 0.9e3 < sizes["nano-1b"] < 1.2e3
    assert 1.8e3 < sizes["nano-2b"] < 2.2e3


def test_loss_and_ignore_index():
    m = tiny()
    x = torch.randint(0, 300, (2, 16))
    _, loss = m(x, labels=x)
    assert loss.item() > 0
    labels = torch.full_like(x, -100)
    labels[:, 5:8] = x[:, 5:8]
    _, loss2 = m(x, labels=labels)
    assert torch.isfinite(loss2)


def test_kv_cache_matches_full_forward():
    m = tiny()
    x = torch.randint(0, 300, (1, 40))
    with torch.no_grad():
        full, _ = m(x)
        cache = KVCache(m.cfg)
        m(x[:, :25], kv_cache=cache)            # prefill
        outs = []
        for i in range(25, 40):                 # decode one by one
            lg, _ = m(x[:, i:i + 1], kv_cache=cache)
            outs.append(lg)
        inc = torch.cat(outs, dim=1)
    assert torch.allclose(full[:, 25:], inc, atol=1e-4)


def test_prefill_after_cached_prefix_uses_shifted_mask():
    m = tiny()
    x = torch.randint(0, 300, (1, 30))
    with torch.no_grad():
        full, _ = m(x)
        cache = KVCache(m.cfg)
        m(x[:, :10], kv_cache=cache)
        lg, _ = m(x[:, 10:], kv_cache=cache)    # T=20, S=30 -> masked path
    assert torch.allclose(full[:, 10:], lg, atol=1e-4)


def test_cache_snapshot_restore():
    m = tiny()
    x = torch.randint(0, 300, (1, 20))
    with torch.no_grad():
        c1 = KVCache(m.cfg)
        m(x[:, :12], kv_cache=c1)
        k, v = c1.snapshot()
        c2 = KVCache(m.cfg)
        c2.restore(k, v, 12)
        a, _ = m(x[:, 12:], kv_cache=c2)
        full, _ = m(x)
    assert torch.allclose(full[:, 12:], a, atol=1e-4)


def test_save_and_load_roundtrip(tmp_path):
    m = tiny()
    p = save_weights(m, tmp_path / "w.safetensors", {"step": 3})
    m2 = load_model(p)
    x = torch.randint(0, 300, (1, 8))
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m2(x)[0], atol=1e-6)
    assert m2.lm_head.weight.data_ptr() == m2.tok_emb.weight.data_ptr()  # still tied


def test_gradient_checkpointing_same_grads():
    m = tiny().train()
    x = torch.randint(0, 300, (2, 16))
    _, l1 = m(x, labels=x); l1.backward()
    g1 = m.layers[0].mlp.w_up.weight.grad.clone(); m.zero_grad()
    m.gradient_checkpointing = True
    _, l2 = m(x, labels=x); l2.backward()
    assert torch.allclose(g1, m.layers[0].mlp.w_up.weight.grad, atol=1e-5)
