"""Exercise generation and scoring boundaries without importing CUDA packages."""
from contextlib import redirect_stderr
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from src import generation
from workers import transformers_generate, vllm_generate


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(model="policy", temperature=.7, top_p=.9, max_new_tokens=20,
                        prompts=["first", "second", "first"], n=8, seed=102)
        self.vllm = Mock(SamplingParams=SimpleNamespace)
        self.enterContext(patch.dict(sys.modules, {"vllm": self.vllm}))

    def test_vllm_child_seed_ranges_are_disjoint(self):
        # vLLM 0.26 adds each child's index to the request seed. XPO has
        # equal-width pools, DENPO has four pools of different widths.
        for counts in [(8, 8), (2, 2, 2, 4)]:
            seen = set()
            for iteration in (1, 2):
                for phase, n in enumerate(counts):
                    cfg = dict(self.cfg, n=n, seed=2 + 100 * iteration + phase)
                    params = vllm_generate.sampling_params(cfg)
                    self.assertEqual(params, vllm_generate.sampling_params(cfg))
                    self.assertEqual(len(params), len(cfg["prompts"]))
                    for sp in params:
                        self.assertEqual(sp.n, n)
                        seeds = set(range(sp.seed, sp.seed + n))
                        self.assertTrue(seen.isdisjoint(seeds))
                        seen.update(seeds)
        cfg = dict(self.cfg, seed=2**32 + 300)
        self.assertLess(vllm_generate.sampling_params(cfg)[-1].seed + cfg["n"], 2**63)
        with self.assertRaises(ValueError):
            vllm_generate.sampling_params(dict(cfg, seed=2**63))

    def test_templated_generation_and_incomplete_output(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            cfg, out = Path(tmp, "input.json"), Path(tmp, "output.json")
            cfg.write_text(json.dumps(self.cfg))
            generate = self.vllm.LLM.return_value.generate
            result = SimpleNamespace(outputs=[SimpleNamespace(text=str(i)) for i in range(8)])
            with patch.object(sys, "argv", ["worker", "--input", str(cfg), "--output", str(out)]):
                generate.return_value = [result]
                with self.assertRaisesRegex(RuntimeError, "every prompt"):
                    vllm_generate.main()
                self.assertFalse(out.exists())
                generate.return_value = [result] * 3
                vllm_generate.main()
            self.assertEqual(generate.call_args.kwargs["tokenization_kwargs"], {"add_special_tokens": False})
            self.assertEqual(json.loads(out.read_text()), [[str(i) for i in range(8)]] * 3)

    def test_transformers_backend_runs_in_training_environment(self):
        env = {"ENPO_BACKEND": "transformers", "CUDA_VISIBLE_DEVICES": ""}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, env, clear=True), \
                patch("src.generation.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                generation.run_vllm_generate("policy", ["a"], tmp, tp_size=1)
            os.environ["ACCELERATE_USE_CPU"] = "true"
            with self.assertRaisesRegex(ValueError, "tp_size 1"):
                generation.run_vllm_generate("policy", ["a"], tmp, tp_size=2)
            generation.run_vllm_generate("policy", ["a"], tmp, tp_size=1)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[0], generation.LLM_TRAIN_PYTHON)
            self.assertEqual(Path(cmd[1]).name, "transformers_generate.py")
            self.assertNotIn("--tensor_parallel_size", cmd)

    def test_transformers_samples_without_echoing_the_prompt(self):
        hf, torch = MagicMock(), MagicMock()
        tokenizer = hf.AutoTokenizer.from_pretrained.return_value
        ids = SimpleNamespace(shape=(1, 3))
        tokenizer.return_value.to.return_value = {"input_ids": ids}
        model = hf.AutoModelForCausalLM.from_pretrained.return_value.to.return_value.eval.return_value
        tokenizer.batch_decode.return_value = ["answer"] * self.cfg["n"]
        with patch.dict(sys.modules, {"torch": torch, "transformers": hf}), \
                patch.dict(os.environ, {"ACCELERATE_USE_CPU": "true"}):
            replies = transformers_generate.generate(self.cfg)
        self.assertEqual(replies, [["answer"] * 8] * 3)
        torch.manual_seed.assert_called_once_with(self.cfg["seed"])
        self.assertEqual(model.generate.call_count, 3)
        self.assertEqual(model.generate.call_args.kwargs["num_return_sequences"], 8)
        model.generate.return_value.__getitem__.assert_called_with((slice(None), slice(3, None)))
        self.assertFalse(tokenizer.call_args.kwargs["add_special_tokens"])


class DataFlowTests(unittest.TestCase):
    def setUp(self):
        deps = {k: MagicMock() for k in ("torch", "torch.nn", "torch.nn.functional",
                                         "accelerate", "accelerate.utils", "numpy",
                                         "datasets", "transformers")}
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.dict(sys.modules, deps))
        for name in ("precompute_logp", "score", "score_enpo", "score_xpo"):
            sys.modules.pop("workers." + name, None)
            setattr(self, name, importlib.import_module("workers." + name))

    def test_dataset_split_selection_and_prompt_formats(self):
        class Split(list):
            def select(self, indexes):
                return [self[i] for i in indexes]

        prompts = importlib.import_module("src.prompts")
        chat = [{"role": "system", "content": "Help"}, {"role": "user", "content": "A"}]
        reply = {"role": "assistant", "content": "Do not train on this"}
        data = {"train": Split([{"prompt": "B", "chosen": "answer"}, {"prompt": chat}]),
                "train_prefs": Split([{"chosen": chat + [reply], "prompt": "A"}])}
        tok = Mock()
        tok.apply_chat_template.side_effect = lambda history, **kw: history[-1]["content"]
        with patch.object(prompts, "load_dataset", return_value=data):
            self.assertEqual(prompts.load_prompts("data", 1, tok), (["A"], ["A"], [chat]))
            explicit = prompts.load_prompts("data", 2, tok, split="train")
            self.assertEqual(explicit, (["B", "A"], ["B", "A"], [[{"role": "user", "content": "B"}], chat]))
            del data["train_prefs"]
            self.assertEqual(prompts.load_prompts("data", 2, tok), explicit)
            with self.assertRaisesRegex(ValueError, "no train_prefs split"):
                prompts.load_prompts("data", 1, tok, split="train_prefs")
            for malformed in ({"prompt": "  "}, {"chosen": "answer"}, {"prompt": chat + [reply]}, {}):
                data["train"][1] = malformed
                with self.assertRaisesRegex(ValueError, r"Invalid prompt at train\[1\]"):
                    prompts.load_prompts("data", 1, tok, start_idx=1)

    def test_response_keeps_causal_context_and_respects_length(self):
        encode = self.precompute_logp.encode_pair
        tok = Mock(eos_token_id="!", side_effect=lambda text, **kw: {"input_ids": list(text)})
        for response, expected, mask in (("x", "cdx!", [0, 0, 1, 1]),
                                         ("xy!", "dxy!", [0, 1, 1, 1]),
                                         ("xyz0123", "dxyz", [0, 1, 1, 1])):
            self.assertEqual(encode(tok, "abcd", response, 4), (list(expected), [1]*4, mask))
        with self.assertRaises(ValueError):
            encode(tok, "abcd", "xyz", 1)
        batch = [dict(input_ids=[1] * size, attention_mask=[1] * size,
                      response_mask=[0] + [1] * (size - 1)) for size in (2, 3)]
        with self.assertRaisesRegex(ValueError, "pad or EOS"):
            self.precompute_logp.collate(batch, None, 4)

    def test_all_scoring_layouts_preserve_roles_across_batches(self):
        # The fake classifier returns each response as a number. A batch of
        # three crosses row and policy boundaries, and gather returns reversed rows.
        args = SimpleNamespace(judge_model="judge", judge_batch_size=3, judge_max_length=16)
        rank = SimpleNamespace(is_main_process=False, process_index=0, num_processes=1, device="cpu")
        tok = self.score.AutoTokenizer.from_pretrained.return_value
        tok.apply_chat_template.side_effect = lambda messages, tokenize: messages[-1]["content"]
        tok.side_effect = lambda texts, **kw: Mock(to=lambda device: {"values": list(map(float, texts))})
        model = self.score.AutoModelForSequenceClassification.from_pretrained.return_value.to.return_value

        def forward(values):
            result = MagicMock()
            result.logits.squeeze.return_value.float.return_value.cpu.return_value.tolist.return_value = values
            return result

        model.side_effect = forward
        self.score.gather_object.side_effect = lambda rows: rows[::-1]
        pools = [["1", "2"], ["3", "4", "5"]]
        rewards = self.score.score_with_reward_model([[], []], pools, args, rank)
        self.assertEqual(rewards, [[1, 2], [3, 4, 5]])
        self.assertEqual(tok.truncation_side, "left")
        self.assertFalse(tok.call_args.kwargs["add_special_tokens"])
        paired = self.score_xpo.score_all_completions(args, [[], []], pools, [["6", "7"], ["8"]], rank)
        self.assertEqual(paired, (rewards, [[6, 7], [8]]))
        triples = [dict(messages_json="[]", chosen=left, rejected=right, z=["7", "8"])
                   for left, right in [("1", "2"), ("3", "4")]]
        self.assertEqual(self.score_enpo.score_triples(args, triples, rank, 2),
                         ([1, 3], [2, 4], [[7, 8], [7, 8]]))
        with self.assertRaisesRegex(ValueError, "finite"):
            self.score.score_with_reward_model([[]], [["nan"]], args, rank)
        with self.assertRaisesRegex(ValueError, "tied"):
            self.score.build_dataset_from_scores(["p"], [["a", "b"]], [[1, 1]], .7)
