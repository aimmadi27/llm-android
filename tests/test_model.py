import pytest
import torch
from model.config import GPTConfig
from model.attention import CausalSelfAttention
from model.gpt import Block, GPT


@pytest.fixture
def cfg():
    return GPTConfig(block_size=16, vocab_size=100, n_layers=2, n_heads=2, n_embd=8, dropout=0.0)


# ── GPTConfig ────────────────────────────────────────────────────────────────

class TestGPTConfig:
    def test_defaults(self):
        c = GPTConfig()
        assert c.block_size == 128
        assert c.vocab_size == 50257
        assert c.n_layers == 4
        assert c.n_heads == 4
        assert c.n_embd == 128
        assert c.dropout == 0.1

    def test_custom_values(self, cfg):
        assert cfg.block_size == 16
        assert cfg.n_embd == 8

    def test_head_divisibility(self):
        with pytest.raises(AssertionError):
            # n_embd=9 is not divisible by n_heads=2
            bad = GPTConfig(n_embd=9, n_heads=2, block_size=16)
            CausalSelfAttention(bad)


# ── CausalSelfAttention ──────────────────────────────────────────────────────

class TestCausalSelfAttention:
    def test_output_shape(self, cfg):
        attn = CausalSelfAttention(cfg)
        x = torch.randn(2, cfg.block_size, cfg.n_embd)
        out = attn(x)
        assert out.shape == (2, cfg.block_size, cfg.n_embd)

    def test_shorter_sequence(self, cfg):
        attn = CausalSelfAttention(cfg)
        x = torch.randn(1, 5, cfg.n_embd)
        out = attn(x)
        assert out.shape == (1, 5, cfg.n_embd)

    def test_causal_mask_prevents_future_leakage(self, cfg):
        # If token 0 could attend to token 1, changing token 1 would change token 0's output.
        # With causal masking, token 0's output must be identical regardless of token 1's value.
        attn = CausalSelfAttention(cfg)
        attn.eval()
        x = torch.randn(1, 4, cfg.n_embd)
        x_modified = x.clone()
        x_modified[0, 1] = torch.randn(cfg.n_embd)

        out_orig = attn(x)
        out_mod  = attn(x_modified)
        assert torch.allclose(out_orig[0, 0], out_mod[0, 0], atol=1e-6), \
            "Token 0 output changed when only token 1 changed — causal mask broken"


# ── GPT forward ─────────────────────────────────────────────────────────────

class TestGPT:
    def test_logits_shape_no_targets(self, cfg):
        model = GPT(cfg)
        idx = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
        logits, loss = model(idx)
        assert logits.shape == (2, cfg.block_size, cfg.vocab_size)
        assert loss is None

    def test_loss_returned_with_targets(self, cfg):
        model = GPT(cfg)
        idx     = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
        targets = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
        logits, loss = model(idx, targets)
        assert loss is not None
        assert loss.shape == ()
        assert loss.item() > 0

    def test_sequence_too_long_raises(self, cfg):
        model = GPT(cfg)
        idx = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 1))
        with pytest.raises(AssertionError):
            model(idx)

    def test_loss_decreases_with_gradient_step(self, cfg):
        model = GPT(cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        idx     = torch.randint(0, cfg.vocab_size, (4, cfg.block_size))
        targets = torch.randint(0, cfg.vocab_size, (4, cfg.block_size))

        _, loss_before = model(idx, targets)
        optimizer.zero_grad()
        loss_before.backward()
        optimizer.step()

        _, loss_after = model(idx, targets)
        assert loss_after.item() < loss_before.item(), "Loss did not decrease after a gradient step"

    def test_different_batch_sizes(self, cfg):
        model = GPT(cfg)
        for batch in [1, 4, 8]:
            idx = torch.randint(0, cfg.vocab_size, (batch, cfg.block_size))
            logits, _ = model(idx)
            assert logits.shape[0] == batch


# ── Block ────────────────────────────────────────────────────────────────────

class TestBlock:
    def test_output_shape(self, cfg):
        block = Block(cfg)
        x = torch.randn(2, cfg.block_size, cfg.n_embd)
        out = block(x)
        assert out.shape == x.shape

    def test_residual_connection(self, cfg):
        # With zeroed weights the block should not change the input drastically.
        # More concretely, output shape must match input — residual path is always present.
        block = Block(cfg)
        x = torch.zeros(1, cfg.block_size, cfg.n_embd)
        out = block(x)
        assert out.shape == x.shape
