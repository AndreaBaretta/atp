from __future__ import annotations

import itertools
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from atp.core.interfaces import AdaptationSession, GenerationCandidate
from atp.core.loading import resolve_dataset_dir
from atp.core.specs import InferenceExperimentConfig
from atp.prove.dataset_env import LeanDojoProofEnv
from atp.prove.orchestrator import build_search, resolve_theorem_ids
from atp.storage import ensure_dir, write_json
from atp.train.toy import build_toy_model
from atp.trajectory.store import ParquetTrajectoryStore

try:
    from peft import LoraConfig, PeftModel, get_peft_model
except Exception:  # pragma: no cover
    LoraConfig = None
    PeftModel = None
    get_peft_model = None


class PolicyGradientLoRASession(AdaptationSession):
    def __init__(self, experiment: InferenceExperimentConfig) -> None:
        self.experiment = experiment
        self.config = experiment.adaptation
        self.runtime_config = experiment.runtime
        self._mock_cursor = itertools.count()
        self.update_count = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self._initial_trainable_state: dict[str, torch.Tensor] = {}
        if not self.runtime_config.allow_mock:
            self.model, self.tokenizer = self._load_model_and_tokenizer()
            self.optimizer = AdamW(
                (parameter for parameter in self.model.parameters() if parameter.requires_grad),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
            self._snapshot_trainable_parameters()

    def _load_model_and_tokenizer(self):
        spec = self.experiment.model
        if spec.family == "toy" or spec.name_or_path == "toy-gpt2":
            model, tokenizer = build_toy_model(max_length=spec.max_length)
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                spec.tokenizer_name_or_path or spec.name_or_path,
                local_files_only=spec.local_files_only,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                spec.name_or_path,
                local_files_only=spec.local_files_only,
            )
        adapter_path = self.runtime_config.adapter_path or spec.pretrained_adapter_path
        if adapter_path and PeftModel is not None:
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
        elif get_peft_model is not None and LoraConfig is not None:
            model = get_peft_model(
                model,
                LoraConfig(
                    r=self.config.lora_r,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=self.config.lora_dropout,
                    target_modules=self.config.target_modules,
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )
        model.to(self.device)
        model.train()
        return model, tokenizer

    def _snapshot_trainable_parameters(self) -> None:
        if self.model is None:
            return
        self._initial_trainable_state = {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }

    def generate(self, prompts: list[str], top_k: int = 1) -> list[list[GenerationCandidate]]:
        if self.runtime_config.allow_mock:
            mock = self.runtime_config.mock_responses or ["trivial"]
            return [
                [
                    GenerationCandidate(
                        text=mock[(next(self._mock_cursor) + offset) % len(mock)],
                        score=float(-offset),
                    )
                    for offset in range(top_k)
                ]
                for _ in prompts
            ]
        tokens = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        outputs = self.model.generate(
            **tokens,
            max_new_tokens=self.runtime_config.max_new_tokens,
            num_beams=max(top_k, 1),
            num_return_sequences=top_k,
        )
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        result: list[list[GenerationCandidate]] = []
        for index in range(0, len(decoded), top_k):
            prompt = prompts[index // top_k]
            result.append(
                [
                    GenerationCandidate(
                        text=decoded[index + offset][len(prompt) :].strip(),
                        score=float(-offset),
                    )
                    for offset in range(top_k)
                ]
            )
        return result

    def score(self, prompts: list[str], completions: list[str]) -> list[float]:
        if self.runtime_config.allow_mock:
            base = {
                text: -float(index)
                for index, text in enumerate(self.runtime_config.mock_responses or ["trivial"])
            }
            return [base.get(completion, -100.0) for completion in completions]
        values: list[float] = []
        for prompt, completion in zip(prompts, completions, strict=False):
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)
            input_ids = torch.tensor(
                [self.tokenizer.build_inputs_with_special_tokens(prompt_ids + completion_ids)],
                device=self.device,
            )
            with torch.no_grad():
                logits = self.model(input_ids=input_ids).logits[0]
            start = len(self.tokenizer.build_inputs_with_special_tokens(prompt_ids))
            total = 0.0
            for index in range(start, len(input_ids[0])):
                token_id = int(input_ids[0][index].item())
                total += float(torch.log_softmax(logits[index - 1], dim=-1)[token_id].item())
            values.append(total / max(len(completion_ids), 1))
        return values

    def apply_online_update(
        self,
        prompts: list[str],
        completions: list[str],
        rewards: list[float],
    ) -> dict[str, float]:
        self.update_count += 1
        avg_reward = float(sum(rewards) / max(len(rewards), 1))
        if self.runtime_config.allow_mock:
            return {
                "loss": 0.0,
                "avg_reward": avg_reward,
                "updates": float(self.update_count),
                "batch_size": float(len(prompts)),
            }
        assert self.optimizer is not None
        self.optimizer.zero_grad()
        total_loss = torch.tensor(0.0, device=self.device)
        for prompt, completion, reward in zip(prompts, completions, rewards, strict=False):
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)
            input_ids = self.tokenizer.build_inputs_with_special_tokens(prompt_ids + completion_ids)
            prompt_length = len(self.tokenizer.build_inputs_with_special_tokens(prompt_ids))
            labels = [-100] * prompt_length + input_ids[prompt_length:]
            batch = {
                "input_ids": torch.tensor([input_ids], device=self.device),
                "labels": torch.tensor([labels], device=self.device),
            }
            reinforce_loss = self.model(**batch).loss * (-float(reward))
            regularization = self.config.regularization_weight * sum(
                parameter.float().pow(2).mean()
                for parameter in self.model.parameters()
                if parameter.requires_grad
            )
            total_loss = total_loss + reinforce_loss + regularization
        total_loss.backward()
        self.optimizer.step()
        return {
            "loss": float(total_loss.item()),
            "avg_reward": avg_reward,
            "updates": float(self.update_count),
            "batch_size": float(len(prompts)),
        }

    def reset(self) -> None:
        self.update_count = 0
        self._mock_cursor = itertools.count()
        if self.model is None:
            return
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad and name in self._initial_trainable_state:
                parameter.data.copy_(self._initial_trainable_state[name].to(self.device))
        if self.optimizer is not None:
            self.optimizer.state.clear()


def _flush_update_batch(
    *,
    theorem_id: str,
    store: ParquetTrajectoryStore,
    session: PolicyGradientLoRASession,
    prompt_batch: list[str],
    action_batch: list[str],
    reward_batch: list[float],
    trigger: str,
) -> None:
    if not prompt_batch or session.update_count >= session.config.max_updates_per_theorem:
        return
    metrics = session.apply_online_update(prompt_batch[:], action_batch[:], reward_batch[:])
    store.log_update({"attempt_id": theorem_id, "trigger": trigger, **metrics})
    prompt_batch.clear()
    action_batch.clear()
    reward_batch.clear()


def run_online_rl(experiment: InferenceExperimentConfig) -> dict:
    if experiment.runtime.type != "transformers" or not experiment.model.mutable_adapters:
        raise RuntimeError("Online RL requires the mutable transformers runtime with mutable adapters enabled.")
    dataset_dir = resolve_dataset_dir(
        experiment.workspace_root,
        experiment.dataset_dir,
        experiment.dataset_build_id,
    )
    env = LeanDojoProofEnv(str(dataset_dir), experiment.proof_env)
    theorem_ids = resolve_theorem_ids(dataset_dir, experiment.split, experiment.theorem_limit)
    search = build_search(experiment)
    output_root = ensure_dir(Path(experiment.trajectory.output_root) / experiment.run_name)
    store = ParquetTrajectoryStore(output_root, save_jsonl_blobs=experiment.trajectory.save_jsonl_blobs)
    results: list[dict] = []
    for theorem_id in theorem_ids:
        session = PolicyGradientLoRASession(experiment)
        prompt_batch: list[str] = []
        action_batch: list[str] = []
        reward_batch: list[float] = []
        expansions_since_progress = 0
        completed_rollouts = 0
        start = time.perf_counter()

        def event_callback(event: dict) -> None:
            nonlocal expansions_since_progress, completed_rollouts
            store.log_event({"attempt_id": theorem_id, **event})
            prompt_batch.append(event["prompt"])
            action_batch.append(event["action"])
            reward_batch.append(float(event["reward"]))
            if float(event["reward"]) > 0:
                expansions_since_progress = 0
            else:
                expansions_since_progress += 1
            if event.get("done"):
                completed_rollouts += 1

            if (
                len(prompt_batch) >= experiment.adaptation.update_every_n_expansions
                and experiment.adaptation.update_every_n_expansions > 0
            ):
                _flush_update_batch(
                    theorem_id=theorem_id,
                    store=store,
                    session=session,
                    prompt_batch=prompt_batch,
                    action_batch=action_batch,
                    reward_batch=reward_batch,
                    trigger="expansion_interval",
                )
                expansions_since_progress = 0
                return

            if (
                experiment.adaptation.update_after_k_rollouts > 0
                and completed_rollouts >= experiment.adaptation.update_after_k_rollouts
            ):
                _flush_update_batch(
                    theorem_id=theorem_id,
                    store=store,
                    session=session,
                    prompt_batch=prompt_batch,
                    action_batch=action_batch,
                    reward_batch=reward_batch,
                    trigger="rollout_interval",
                )
                completed_rollouts = 0
                expansions_since_progress = 0
                return

            if (
                experiment.adaptation.plateau_patience > 0
                and expansions_since_progress >= experiment.adaptation.plateau_patience
            ):
                _flush_update_batch(
                    theorem_id=theorem_id,
                    store=store,
                    session=session,
                    prompt_batch=prompt_batch,
                    action_batch=action_batch,
                    reward_batch=reward_batch,
                    trigger="plateau",
                )
                expansions_since_progress = 0

        result = search.run(theorem_id, env, session, event_callback=event_callback)
        _flush_update_batch(
            theorem_id=theorem_id,
            store=store,
            session=session,
            prompt_batch=prompt_batch,
            action_batch=action_batch,
            reward_batch=reward_batch,
            trigger="final_flush",
        )
        elapsed = time.perf_counter() - start
        bundle = store.finalize(
            {
                "attempt_id": theorem_id,
                "theorem_id": theorem_id,
                "run_id": experiment.run_name,
                "runtime_backend": experiment.runtime.type,
                "search_algo": experiment.search.type,
                "adaptation_backend": "policy_gradient_lora",
                "solved": result.solved,
                "expansions": result.expansions,
                "unique_states": result.unique_states,
                "max_depth": result.max_depth,
                "wall_time_s": elapsed,
                "reward_total": result.reward_total,
                "online_update_count": session.update_count,
                "adapter_reset": True,
                "trajectory_ref": str(output_root / "trajectory_blobs" / "events.jsonl"),
            }
        )
        session.reset()
        results.append(result.model_dump(mode="json") | {"wall_time_s": elapsed, "trajectory_bundle": bundle.model_dump(mode="json")})
    summary = {
        "run_name": experiment.run_name,
        "runtime_backend": experiment.runtime.type,
        "search_algo": experiment.search.type,
        "adaptation_backend": "policy_gradient_lora",
        "split": experiment.split,
        "theorem_count": len(results),
        "solve_rate": sum(1 for result in results if result["solved"]) / max(len(results), 1),
        "avg_reward": sum(float(result["reward_total"]) for result in results) / max(len(results), 1),
        "results": results,
        "output_dir": str(output_root),
    }
    write_json(output_root / "summary.json", summary)
    return summary
