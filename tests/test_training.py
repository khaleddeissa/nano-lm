import numpy as np
import pytest
import torch

from nano_lm.config import get_config
from nano_lm.data import PretrainBatcher, SFTBatcher, SFTDataset, SFTWriter, TokenBinWriter
from nano_lm.model import NanoLM
from nano_lm.training import TrainConfig, Trainer, init_distributed, lr_at
from nano_lm.training.checkpoint import checkpoint_step


def make_bins(tmp_path, n_tokens=40_000, vocab=300):
    rng = np.random.default_rng(0)
    w = TokenBinWriter(tmp_path / "train.bin"); w.write(rng.integers(0, vocab, n_tokens).tolist()); w.close()
    w = TokenBinWriter(tmp_path / "val.bin"); w.write(rng.integers(0, vocab, 4_000).tolist()); w.close()


def make_trainer(tmp_path, total_steps, out="run"):
    torch.manual_seed(0)
    model = NanoLM(get_config("nano-tiny", vocab_size=300, max_seq_len=64))
    batcher = PretrainBatcher(tmp_path / "train.bin", tmp_path / "val.bin", 64, micro_batch=2,
                              world_size=1, grad_accum=2, seed=5)
    cfg = TrainConfig(stage="pretrain", output_dir=str(tmp_path / out), total_steps=total_steps, warmup_steps=2,
                      lr=1e-3, micro_batch=2, grad_accum=2, seq_len=64, log_every=1, eval_every=0,
                      save_every=0, tokenizer_fingerprint="abc", data_fingerprint="xyz")
    return Trainer(model, batcher, cfg, init_distributed()), model


def test_lr_schedule_shape():
    lrs = [lr_at(s, 10, 100, 1.0, 0.1) for s in range(100)]
    assert lrs[0] < lrs[9] <= 1.0 and abs(lrs[10] - 1.0) < 1e-6
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:])) and abs(lrs[-1] - 0.1) < 0.01


def test_loss_decreases_when_overfitting_one_batch(tmp_path):
    make_bins(tmp_path, n_tokens=64 * 8)
    tr, model = make_trainer(tmp_path, total_steps=1)
    x, y = tr.batcher.get_train(0, 0, 0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        _, loss = model(x, labels=y); loss.backward(); opt.step(); opt.zero_grad()
        first = first if first is not None else loss.item()
    assert loss.item() < first * 0.6


def test_resume_is_bit_exact(tmp_path):
    make_bins(tmp_path)
    full, m_full = make_trainer(tmp_path, 6, "full")
    full.fit()

    part, _ = make_trainer(tmp_path, 6, "part")
    part.cfg.max_session_steps = 3                       # "Kaggle session ended" after 3 steps
    s = part.fit()
    assert not s["completed"] and s["step"] == 3
    ckpt = tmp_path / "part" / "latest.safetensors"
    assert checkpoint_step(ckpt) == 3

    resumed, m_res = make_trainer(tmp_path, 6, "part2")
    resumed.fit(resume=str(ckpt))
    for (n, a), (_, b) in zip(m_full.state_dict().items(), m_res.state_dict().items()):
        assert torch.equal(a, b), n


def test_resume_refuses_changed_config(tmp_path):
    make_bins(tmp_path)
    t1, _ = make_trainer(tmp_path, 4, "a"); t1.cfg.max_session_steps = 2; t1.fit()
    t2, _ = make_trainer(tmp_path, 4, "b"); t2.cfg.lr = 5e-3
    with pytest.raises(RuntimeError, match="differs"):
        t2.fit(resume=str(tmp_path / "a" / "latest.safetensors"))


def test_pretrain_batches_are_disjoint_within_a_step_and_deterministic(tmp_path):
    make_bins(tmp_path)
    b = PretrainBatcher(tmp_path / "train.bin", None, 64, 2, world_size=2, grad_accum=2, seed=1)
    rows = [tuple(b.get_train(0, j, r)[0][i].tolist()) for j in range(2) for r in range(2) for i in range(2)]
    assert len(set(rows)) == 8                                        # 8 distinct sequences
    assert torch.equal(b.get_train(3, 1, 0)[0], b.get_train(3, 1, 0)[0])


def test_sft_batcher_masks_and_padding(tmp_path):
    w = SFTWriter(tmp_path / "sft")
    rng = np.random.default_rng(0)
    for n in rng.integers(5, 40, 64):
        ids = rng.integers(10, 300, n).tolist(); mask = [0] * (n // 2) + [1] * (n - n // 2)
        w.add(ids, mask)
    w.close()
    ds = SFTDataset(tmp_path / "sft")
    b = SFTBatcher(ds, ds, seq_len=64, micro_batch=4, world_size=1, grad_accum=2, pad_id=0)
    x, y = b.get_train(0, 0, 0)
    assert x.shape == y.shape and x.shape[1] % 8 == 0
    assert ((y == -100) | (y == x)).all()                              # labels are ids or ignored
    assert (y[x == 0] == -100).all()                                   # padding never trained
    assert (y != -100).any() and (y == -100).any()
    assert b.steps_per_epoch == 64 // 4 // 2


def test_eval_runs(tmp_path):
    make_bins(tmp_path)
    tr, _ = make_trainer(tmp_path, 2)
    assert 4 < tr.evaluate() < 8                                       # ~ln(300)=5.7 at init


def test_resuming_a_finished_run_reports_completed(tmp_path):
    make_bins(tmp_path)
    t1, _ = make_trainer(tmp_path, 2, "done"); t1.fit()
    t2, _ = make_trainer(tmp_path, 2, "again")
    assert t2.fit(resume=str(tmp_path / "done" / "latest.safetensors"))["completed"] is True
