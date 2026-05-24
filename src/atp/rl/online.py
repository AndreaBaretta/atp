from __future__ import annotations

import itertools
import math
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from atp.core.interfaces import AdaptationSession, GenerationCandidate
from atp.core.loading import resolve_dataset_dir
from atp.core.specs import AdaptationConfig, InferenceExperimentConfig
from atp.prove.dataset_env import LeanDojoProofEnv
from atp.prove.orchestrator import build_search
from atp.search.archive import ArchiveEntry, TTTDiscoverArchive
from atp.search.beam import _build_search_prompt
from atp.search.ttt_discover import TTTDiscoverSearch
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
            values.append(self._completion_log_prob(prompt, completion))
        return values

    def _completion_log_prob(self, prompt: str, completion: str) -> float:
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
        return total / max(len(completion_ids), 1)

    def compute_entropic_update(self, rewards: list[float]) -> dict[str, object]:
        if not rewards:
            return {"beta": 0.0, "advantages": [], "weights": []}
        if len(rewards) == 1:
            centered = rewards[0]
            return {
                "beta": 0.0,
                "advantages": [1.0 if centered > 0 else -1.0 if centered < 0 else 0.0],
                "weights": [1.0],
            }
        beta = self._solve_beta(rewards)
        weights = self._softmax_weights(rewards, beta)
        advantages = self._leave_one_out_advantages(rewards, beta)
        return {"beta": beta, "advantages": advantages, "weights": weights}

    def _softmax_weights(self, rewards: list[float], beta: float) -> list[float]:
        shift = max(rewards)
        exponentials = [math.exp(beta * (reward - shift)) for reward in rewards]
        total = sum(exponentials)
        return [value / max(total, 1e-12) for value in exponentials]

    def _kl_to_uniform(self, rewards: list[float], beta: float) -> float:
        weights = self._softmax_weights(rewards, beta)
        uniform = 1.0 / len(weights)
        return sum(weight * math.log(max(weight, 1e-12) / uniform) for weight in weights)

    def _solve_beta(self, rewards: list[float]) -> float:
        target = self.config.entropic_kl_budget
        if target <= 0:
            return 0.0
        low = 0.0
        high = 1.0
        while self._kl_to_uniform(rewards, high) < target and high < 1024.0:
            high *= 2.0
        for _ in range(40):
            mid = 0.5 * (low + high)
            if self._kl_to_uniform(rewards, mid) < target:
                low = mid
            else:
                high = mid
        return high

    def _leave_one_out_advantages(self, rewards: list[float], beta: float) -> list[float]:
        r_max = max(rewards)
        exp_terms = [math.exp(beta * (reward - r_max)) for reward in rewards]
        advantages: list[float] = []
        for index, numerator in enumerate(exp_terms):
            others = [value for offset, value in enumerate(exp_terms) if offset != index]
            denominator = (sum(others) / max(len(others), 1)) + self.config.entropic_epsilon
            advantages.append((numerator / denominator) - 1.0)
        return advantages

    def apply_online_update(
        self,
        prompts: list[str],
        completions: list[str],
        rewards: list[float],
        *,
        advantages: list[float] | None = None,
        beta: float | None = None,
        selected_state_hash: str | None = None,
    ) -> dict[str, float]:
        self.update_count += 1
        avg_reward = float(sum(rewards) / max(len(rewards), 1))
        effective_advantages = advantages
        effective_beta = beta if beta is not None else 0.0
        if effective_advantages is None:
            mean_reward = avg_reward
            effective_advantages = [reward - mean_reward for reward in rewards]
        if self.runtime_config.allow_mock:
            return {
                "loss": 0.0,
                "avg_reward": avg_reward,
                "max_reward": float(max(rewards) if rewards else 0.0),
                "updates": float(self.update_count),
                "batch_size": float(len(prompts)),
                "beta": float(effective_beta),
                "avg_advantage": float(sum(effective_advantages) / max(len(effective_advantages), 1)),
            }
        assert self.optimizer is not None
        self.optimizer.zero_grad()
        total_loss = torch.tensor(0.0, device=self.device)
        for prompt, completion, advantage in zip(prompts, completions, effective_advantages, strict=False):
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)
            input_ids = self.tokenizer.build_inputs_with_special_tokens(prompt_ids + completion_ids)
            prompt_length = len(self.tokenizer.build_inputs_with_special_tokens(prompt_ids))
            labels = [-100] * prompt_length + input_ids[prompt_length:]
            batch = {
                "input_ids": torch.tensor([input_ids], device=self.device),
                "labels": torch.tensor([labels], device=self.device),
            }
            nll = self.model(**batch).loss
            regularization = self.config.regularization_weight * sum(
                parameter.float().pow(2).mean()
                for parameter in self.model.parameters()
                if parameter.requires_grad
            )
            total_loss = total_loss + (float(advantage) * nll) + regularization
        total_loss.backward()
        self.optimizer.step()
        return {
            "loss": float(total_loss.item()),
            "avg_reward": avg_reward,
            "max_reward": float(max(rewards) if rewards else 0.0),
            "updates": float(self.update_count),
            "batch_size": float(len(prompts)),
            "beta": float(effective_beta),
            "avg_advantage": float(sum(effective_advantages) / max(len(effective_advantages), 1)),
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


def _compute_update_payload(
    session: PolicyGradientLoRASession,
    experiment: InferenceExperimentConfig,
    prompts: list[str],
    actions: list[str],
    rewards: list[float],
    *,
    selected_state_hash: str | None = None,
) -> dict[str, float]:
    if experiment.adaptation.loss_type == "entropic":
        entropic_payload = session.compute_entropic_update(rewards)
        return session.apply_online_update(
            prompts,
            actions,
            rewards,
            advantages=list(entropic_payload["advantages"]),
            beta=float(entropic_payload["beta"]),
            selected_state_hash=selected_state_hash,
        )
    return session.apply_online_update(
        prompts,
        actions,
        rewards,
        selected_state_hash=selected_state_hash,
    )


def _run_search_driven_online_rl(experiment: InferenceExperimentConfig) -> dict:
    dataset_dir = resolve_dataset_dir(
        experiment.workspace_root,
        experiment.dataset_dir,
        experiment.dataset_build_id,
    )
    from atp.prove.orchestrator import resolve_theorem_ids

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
        start = time.perf_counter()

        def event_callback(event: dict) -> None:
            store.log_event({"attempt_id": theorem_id, **event})
            prompt_batch.append(event["prompt"])
            action_batch.append(event["action"])
            reward_batch.append(float(event["reward"]))
            if (
                len(prompt_batch) >= experiment.adaptation.update_every_n_expansions
                and session.update_count < experiment.adaptation.max_updates_per_theorem
            ):
                metrics = _compute_update_payload(
                    session,
                    experiment,
                    prompt_batch[:],
                    action_batch[:],
                    reward_batch[:],
                    selected_state_hash=event.get("state_hash"),
                )
                store.log_update(
                    {
                        "attempt_id": theorem_id,
                        "trigger": f"{experiment.search.type}_{experiment.adaptation.loss_type}_interval",
                        **metrics,
                    }
                )
                prompt_batch.clear()
                action_batch.clear()
                reward_batch.clear()

        result = search.run(theorem_id, env, session, event_callback=event_callback)
        if prompt_batch and session.update_count < experiment.adaptation.max_updates_per_theorem:
            metrics = _compute_update_payload(
                session,
                experiment,
                prompt_batch,
                action_batch,
                reward_batch,
            )
            store.log_update(
                {
                    "attempt_id": theorem_id,
                    "trigger": f"{experiment.search.type}_{experiment.adaptation.loss_type}_final_flush",
                    **metrics,
                }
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
        "loss_type": experiment.adaptation.loss_type,
        "split": experiment.split,
        "theorem_count": len(results),
        "solve_rate": sum(1 for result in results if result["solved"]) / max(len(results), 1),
        "avg_reward": sum(float(result["reward_total"]) for result in results) / max(len(results), 1),
        "results": results,
        "output_dir": str(output_root),
    }
    write_json(output_root / "summary.json", summary)
    return summary


def _run_ttt_discover_online_rl(experiment: InferenceExperimentConfig) -> dict:
    dataset_dir = resolve_dataset_dir(
        experiment.workspace_root,
        experiment.dataset_dir,
        experiment.dataset_build_id,
    )
    from atp.prove.orchestrator import resolve_theorem_ids

    env = LeanDojoProofEnv(str(dataset_dir), experiment.proof_env)
    theorem_ids = resolve_theorem_ids(dataset_dir, experiment.split, experiment.theorem_limit)
    output_root = ensure_dir(Path(experiment.trajectory.output_root) / experiment.run_name)
    store = ParquetTrajectoryStore(output_root, save_jsonl_blobs=experiment.trajectory.save_jsonl_blobs)
    results: list[dict] = []
    for theorem_id in theorem_ids:
        session = PolicyGradientLoRASession(experiment)
        root_session = env.load_theorem(theorem_id)
        root_hash = env.serialize_state(root_session)
        archive = TTTDiscoverArchive(experiment.adaptation)
        archive.seed(root_hash, root_session, reward=0.0)
        search = TTTDiscoverSearch(experiment.search, archive)
        best_reward = 0.0
        best_actions: list[str] = list(root_session.state.get("history", [])) if isinstance(root_session.state, dict) else []
        solved = False
        start = time.perf_counter()

        for step_index in range(experiment.adaptation.max_updates_per_theorem):
            parent = search.select_start_state()
            metadata = env.available_metadata(parent.session)
            prompt = _build_search_prompt(metadata)
            prompts = [prompt for _ in range(max(experiment.adaptation.rollouts_per_step, 1))]
            candidate_batches = session.generate(prompts, top_k=1)

            rollout_actions: list[str] = []
            rollout_rewards: list[float] = []
            children: list[ArchiveEntry] = []
            best_child_reward = float("-inf")

            for rollout_index, candidates in enumerate(candidate_batches):
                candidate = candidates[0]
                child_session, reward, done, child_metadata = env.apply_action(parent.session, candidate.text)
                child_hash = env.serialize_state(child_session)
                history = list(child_session.state.get("history", [])) if isinstance(child_session.state, dict) else []
                child_entry = ArchiveEntry(
                    state_hash=child_hash,
                    session=child_session,
                    reward=float(reward),
                    parent_hash=parent.state_hash,
                    depth=parent.depth + 1,
                )
                children.append(child_entry)
                rollout_actions.append(candidate.text)
                rollout_rewards.append(float(reward))
                best_child_reward = max(best_child_reward, float(reward))
                if float(reward) >= best_reward:
                    best_reward = float(reward)
                    best_actions = history
                    solved = done
                store.log_event(
                    {
                        "attempt_id": theorem_id,
                        "event_type": "ttt_discover_rollout",
                        "theorem_id": theorem_id,
                        "step_index": step_index,
                        "rollout_index": rollout_index,
                        "start_state_hash": parent.state_hash,
                        "start_state_reward": parent.reward,
                        "state_hash": child_hash,
                        "action": candidate.text,
                        "reward": float(reward),
                        "done": done,
                        "candidate_score": candidate.score,
                        "metadata": child_metadata,
                        "prompt": prompt,
                    }
                )

            search.observe_expansion(parent.state_hash, children)
            update_metrics = _compute_update_payload(
                session,
                experiment,
                prompts,
                rollout_actions,
                rollout_rewards,
                selected_state_hash=parent.state_hash,
            )
            store.log_update(
                {
                    "attempt_id": theorem_id,
                    "trigger": f"ttt_discover_{experiment.adaptation.loss_type}_step",
                    "step_index": step_index,
                    "selected_state_hash": parent.state_hash,
                    "selected_state_reward": parent.reward,
                    "selected_state_depth": parent.depth,
                    "best_child_reward": best_child_reward,
                    "archive_size": len(search.archive.entries),
                    **update_metrics,
                }
            )
            if solved:
                break

        elapsed = time.perf_counter() - start
        best_entry = archive.best_entry()
        result = {
            "theorem_id": theorem_id,
            "solved": solved,
            "best_actions": best_actions,
            "expansions": search.archive.total_expansions,
            "unique_states": len(search.archive.entries),
            "max_depth": best_entry.depth,
            "reward_total": best_reward,
            "metadata": {"best_state_hash": best_entry.state_hash},
        }
        bundle = store.finalize(
            {
                "attempt_id": theorem_id,
                "theorem_id": theorem_id,
                "run_id": experiment.run_name,
                "runtime_backend": experiment.runtime.type,
                "search_algo": "ttt_discover",
                "adaptation_backend": "policy_gradient_lora",
                "solved": solved,
                "expansions": search.archive.total_expansions,
                "unique_states": len(search.archive.entries),
                "max_depth": best_entry.depth,
                "wall_time_s": elapsed,
                "reward_total": best_reward,
                "online_update_count": session.update_count,
                "adapter_reset": True,
                "trajectory_ref": str(output_root / "trajectory_blobs" / "events.jsonl"),
            }
        )
        session.reset()
        results.append(result | {"wall_time_s": elapsed, "trajectory_bundle": bundle.model_dump(mode="json")})
    summary = {
        "run_name": experiment.run_name,
        "runtime_backend": experiment.runtime.type,
        "search_algo": "ttt_discover",
        "adaptation_backend": "policy_gradient_lora",
        "loss_type": experiment.adaptation.loss_type,
        "split": experiment.split,
        "theorem_count": len(results),
        "solve_rate": sum(1 for result in results if result["solved"]) / max(len(results), 1),
        "avg_reward": sum(float(result["reward_total"]) for result in results) / max(len(results), 1),
        "results": results,
        "output_dir": str(output_root),
    }
    write_json(output_root / "summary.json", summary)
    return summary


def run_online_rl(experiment: InferenceExperimentConfig) -> dict:
    if experiment.runtime.type != "transformers" or not experiment.model.mutable_adapters:
        raise RuntimeError("Online RL requires the mutable transformers runtime with mutable adapters enabled.")
    if experiment.search.type == "ttt_discover":
        return _run_ttt_discover_online_rl(experiment)
    if experiment.search.type in {"beam", "mcgs"}:
        return _run_search_driven_online_rl(experiment)
    return _run_ttt_discover_online_rl(experiment)
