# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

"""Unit and separate-process integration tests for GRPO finetuning utilities."""

import os
import unittest

import torch
import torch.nn as nn

from unitorch.models.peft.grpo import (
    SeparateProcessGRPOSampler,
    compute_grpo_loss,
    resolve_reward_fn,
)


class _DummySamplerModel(nn.Module):
    """Lightweight top-level picklable model for spawn-based sampler tests."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 8):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_bias = nn.Parameter(torch.zeros(vocab_size))
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def sample_for_grpo(
        self,
        input_ids: torch.Tensor,
        attention_mask=None,
        num_generations: int = 4,
        max_gen_seq_length: int = 6,
        fail_on_sample: bool = False,
        **kwargs,
    ):
        if fail_on_sample:
            raise ValueError("intentional sampler worker failure")
        batch_size = input_ids.size(0)
        # Pick token id driven by argmax(self.token_bias) so sync_weights observably changes output.
        base_tok = int(torch.argmax(self.token_bias).item())
        offsets = torch.arange(num_generations, device=input_ids.device).view(1, num_generations, 1)
        sampled_ids = (base_tok + offsets).expand(batch_size, num_generations, max_gen_seq_length) % self.vocab_size
        sampled_mask = torch.ones_like(sampled_ids, dtype=torch.long)
        old_logprobs = torch.full(
            (batch_size, num_generations, max_gen_seq_length),
            -0.5,
            dtype=torch.float32,
            device=input_ids.device,
        )
        return {
            "sampled_ids": sampled_ids,
            "sampled_attention_mask": sampled_mask,
            "old_logprobs": old_logprobs,
        }


def _build_dummy_sampler_model(vocab_size: int = 32, hidden_size: int = 8):
    return _DummySamplerModel(vocab_size=vocab_size, hidden_size=hidden_size)


def _custom_sum_reward(input_ids, sampled_ids, sampled_attention_mask, scale: float = 1.0, **kwargs):
    return sampled_ids.float().mean(dim=-1) * scale


class GRPOLossTest(unittest.TestCase):
    def test_advantage_normalization_and_offline_fallback(self):
        logprobs = torch.tensor(
            [[-1.0, -1.0], [-2.0, -2.0], [-0.5, -0.5], [-1.5, -1.5]],
            dtype=torch.float32,
            requires_grad=True,
        )
        ref_logprobs = torch.tensor(
            [[-1.2, -1.2], [-1.8, -1.8], [-0.6, -0.6], [-1.4, -1.4]],
            dtype=torch.float32,
        )
        rewards = torch.tensor([[1.0, 3.0], [2.0, 0.0]], dtype=torch.float32)
        mask = torch.ones_like(logprobs)

        loss = compute_grpo_loss(
            logprobs=logprobs,
            ref_logprobs=ref_logprobs,
            sampled_rewards=rewards,
            labels_mask=mask,
            old_logprobs=None,
            kl_coef=0.02,
        )
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logprobs.grad)
        self.assertTrue(torch.isfinite(logprobs.grad).all())

    def test_zero_std_rewards_and_empty_mask_no_nan(self):
        logprobs = torch.zeros((2, 4), dtype=torch.float32, requires_grad=True)
        ref_logprobs = torch.zeros((2, 4), dtype=torch.float32)
        rewards = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
        mask = torch.zeros((2, 4), dtype=torch.float32)

        loss = compute_grpo_loss(
            logprobs=logprobs,
            ref_logprobs=ref_logprobs,
            sampled_rewards=rewards,
            labels_mask=mask,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_ppo_clipping_with_old_logprobs(self):
        # Construct large positive log-ratio so clipping caps the surrogate gain
        logprobs = torch.tensor([[0.0, 0.0], [-2.0, -2.0]], dtype=torch.float32)
        old_logprobs = torch.tensor([[-5.0, -5.0], [-2.0, -2.0]], dtype=torch.float32)
        ref_logprobs = old_logprobs.clone()
        rewards = torch.tensor([[2.0, 0.0]], dtype=torch.float32)
        mask = torch.ones_like(logprobs)

        loss_tight = compute_grpo_loss(
            logprobs=logprobs,
            ref_logprobs=ref_logprobs,
            sampled_rewards=rewards,
            labels_mask=mask,
            old_logprobs=old_logprobs,
            kl_coef=0.0,
            clip_eps=0.1,
        )
        loss_wide = compute_grpo_loss(
            logprobs=logprobs,
            ref_logprobs=ref_logprobs,
            sampled_rewards=rewards,
            labels_mask=mask,
            old_logprobs=old_logprobs,
            kl_coef=0.0,
            clip_eps=1.0,
        )
        # Wider clip allows a larger surrogate objective -> lower (more negative) loss
        self.assertLess(loss_wide.item(), loss_tight.item())

    def test_kl_penalty_increases_loss_when_policy_diverges(self):
        old_logprobs = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]], dtype=torch.float32)
        ref_logprobs = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]], dtype=torch.float32)
        rewards = torch.tensor([[1.0, 1.0]], dtype=torch.float32)  # zero advantage
        mask = torch.ones_like(ref_logprobs)

        same_loss = compute_grpo_loss(
            logprobs=ref_logprobs.clone(),
            ref_logprobs=ref_logprobs,
            sampled_rewards=rewards,
            labels_mask=mask,
            old_logprobs=old_logprobs,
            kl_coef=0.1,
        )
        diverged_loss = compute_grpo_loss(
            logprobs=ref_logprobs - 1.0,
            ref_logprobs=ref_logprobs,
            sampled_rewards=rewards,
            labels_mask=mask,
            old_logprobs=old_logprobs,
            kl_coef=0.1,
        )
        self.assertAlmostEqual(same_loss.item(), 0.0, places=6)
        self.assertGreater(diverged_loss.item(), same_loss.item())


class ResolveRewardFnTest(unittest.TestCase):
    def test_builtins_callable_and_import_string(self):
        fn_default = resolve_reward_fn(None)
        fn_len = resolve_reward_fn("length")
        fn_exact = resolve_reward_fn("exact_match")
        fn_custom = resolve_reward_fn(_custom_sum_reward)
        fn_import = resolve_reward_fn(f"{__name__}:_custom_sum_reward")

        self.assertIs(fn_default, fn_len)
        self.assertIs(fn_custom, _custom_sum_reward)
        self.assertTrue(callable(fn_exact))
        self.assertTrue(callable(fn_import))

        input_ids = torch.tensor([[1, 2]])
        sampled_ids = torch.tensor([[[3, 4], [5, 6]]])
        mask = torch.tensor([[[1, 1], [1, 0]]])
        r_len = fn_len(input_ids=input_ids, sampled_ids=sampled_ids, sampled_attention_mask=mask)
        self.assertEqual(r_len.shape, (1, 2))
        self.assertAlmostEqual(r_len[0, 0].item(), 1.0)
        self.assertAlmostEqual(r_len[0, 1].item(), 0.5)

        r_exact = fn_exact(
            input_ids=input_ids,
            sampled_ids=sampled_ids,
            sampled_attention_mask=mask,
            reference_ids=torch.tensor([[3, 4]]),
        )
        self.assertEqual(r_exact.tolist(), [[1.0, 0.0]])

    def test_invalid_reward_specs_raise(self):
        with self.assertRaises(ValueError):
            resolve_reward_fn("nonexistent_builtin")
        with self.assertRaises(ValueError):
            resolve_reward_fn("no_attr:")
        with self.assertRaises(ValueError):
            resolve_reward_fn(12345)


class SeparateProcessGRPOSamplerTest(unittest.TestCase):
    def test_spawn_sample_sync_weights_error_and_close(self):
        sampler = SeparateProcessGRPOSampler(
            model_builder=_build_dummy_sampler_model,
            builder_kwargs={"vocab_size": 32, "hidden_size": 8},
            reward_fn=_custom_sum_reward,
            device="cpu",
            timeout=60.0,
        )
        try:
            sampler.start()
            self.assertTrue(sampler.is_alive())
            self.assertIsNotNone(sampler.pid)
            self.assertNotEqual(sampler.pid, os.getpid())

            input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)

            out1 = sampler.sample(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_generations=3,
                max_gen_seq_length=5,
                reward_kwargs={"scale": 2.0},
            )
            self.assertEqual(out1["sampled_ids"].shape, (2, 3, 5))
            self.assertEqual(out1["sampled_attention_mask"].shape, (2, 3, 5))
            self.assertEqual(out1["sampled_rewards"].shape, (2, 3))
            self.assertEqual(out1["old_logprobs"].shape, (2, 3, 5))
            # Initially token_bias is all zeros -> argmax is 0
            self.assertEqual(out1["sampled_ids"][0, 0, 0].item(), 0)

            # Sync updated weights so argmax(token_bias) becomes 7
            new_bias = torch.zeros(32)
            new_bias[7] = 10.0
            sampler.sync_weights({"token_bias": new_bias})

            out2 = sampler.sample(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_generations=3,
                max_gen_seq_length=5,
                reward_kwargs={"scale": 1.0},
            )
            self.assertEqual(out2["sampled_ids"][0, 0, 0].item(), 7)
            self.assertEqual(out2["sampled_ids"][0, 1, 0].item(), 8)
            self.assertFalse(torch.equal(out1["sampled_ids"], out2["sampled_ids"]))

            # Verify worker exceptions propagate cleanly as RuntimeError
            with self.assertRaises(RuntimeError) as ctx:
                sampler.sample(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    num_generations=2,
                    fail_on_sample=True,
                )
            self.assertIn("intentional sampler worker failure", str(ctx.exception))
        finally:
            sampler.close()

        self.assertFalse(sampler.is_alive())


if __name__ == "__main__":
    unittest.main()
