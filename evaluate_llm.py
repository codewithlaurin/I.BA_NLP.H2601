"""Evaluate the prompted LLM on one ART split via the CSCS Inference API; saves every raw reply."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from tqdm.auto import tqdm
import wandb

from src.art_reasoning.data import load_art_dataset
from src.art_reasoning.llm_prompts import (
    ANSWER_PATTERN, PERSONAS, PROMPT_STYLES, QUESTION,
    THINKING_ANSWER_PATTERN, THINKING_END, THINKING_INSTRUCTIONS, THINKING_QUESTION,
    build_messages, choose_demonstrations, parse_answer, system_prompt,
)
from src.art_reasoning.tracking import TrackingConfig, run_details, start_run


API_URL = "https://api.inference.cscs.ch/v1"
DEFAULT_MODEL = "swiss-ai/Apertus-v1.5-70B"
# Rate limits, server errors, and timeouts are retried; other errors stop the evaluation.
RETRY_STATUS = {429, 500, 502, 503, 504}


def read_api_key(env_file: Path = Path(".env")) -> str:
    """CSCS_INFERENCE_API_KEY from the environment, else from a local .env file; never logged."""
    key = os.environ.get("CSCS_INFERENCE_API_KEY")
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "CSCS_INFERENCE_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("Set CSCS_INFERENCE_API_KEY in the environment or in a .env file")
    return key


def request_json(
    url: str, key: str, payload: dict | None = None, attempts: int = 5, timeout: float = 120,
) -> dict:
    """GET (no payload) or POST JSON, retrying transient failures with exponential backoff."""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    })
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUS or attempt == attempts - 1:
                body = error.read().decode(errors="replace")[:500]
                raise RuntimeError(f"API error {error.code} for {url}: {body}") from error
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def ask_model(base_url: str, key: str, settings: dict, messages: list[dict]) -> dict:
    """One chat completion; returns the raw reply and its metadata."""
    payload = {
        "model": settings["model"], "messages": messages,
        "temperature": settings["temperature"], "max_tokens": settings["max_tokens"],
    }
    if settings["answer_logprobs"]:
        payload.update(logprobs=True, top_logprobs=settings["answer_logprobs"])
    started = time.perf_counter()
    reply = request_json(f"{base_url}/chat/completions", key, payload,
                         timeout=settings["request_timeout_seconds"])
    choice = reply["choices"][0]
    return {
        "raw_response": choice["message"].get("content"),
        "finish_reason": choice.get("finish_reason"),
        "served_model": reply.get("model"),
        "usage": reply.get("usage"),
        "latency_seconds": time.perf_counter() - started,
        # Alternatives for the first generated token, the answer digit of a non-thinking reply.
        "first_token_logprobs": ((choice.get("logprobs") or {}).get("content") or [{}])[0]
                                .get("top_logprobs") if settings["answer_logprobs"] else None,
    }


def swap_hypotheses(example: dict) -> dict:
    """The same example with hypothesis 1 and 2 exchanged (position-bias analysis)."""
    return {**example, "hypothesis_1": example["hypothesis_2"],
            "hypothesis_2": example["hypothesis_1"]}


def answer_probabilities(first_token_logprobs: list[dict] | None, swapped: bool) -> list[float] | None:
    """P(hypothesis 1), P(hypothesis 2) in dataset order, normalized over the digits 1 and 2.

    None if neither digit is among the top alternatives. In this script the prediction is still
    the generated answer; combine_llm_orders.py averages these probabilities over both hypothesis
    orders and predicts from the average.
    """
    digits = {}
    for alternative in first_token_logprobs or []:
        token = alternative["token"].strip()
        if token in ("1", "2") and token not in digits:
            digits[token] = math.exp(alternative["logprob"])
    if not digits:
        return None
    total = sum(digits.values())
    by_position = [digits.get("1", 0.0) / total, digits.get("2", 0.0) / total]
    return by_position[::-1] if swapped else by_position


def count_replies(records: list[dict], thinking: bool) -> dict:
    """Accuracy, confusion matrix, and token counts over all replies of a run."""
    confusion = {label: Counter() for label in (1, 2)}
    tokens = Counter()
    for record in records:
        confusion[record["label"]][record["predicted_label"] or "invalid"] += 1
        tokens.update({name: value for name, value in (record["usage"] or {}).items()
                       if isinstance(value, int)})
    count = len(records)
    correct = sum(confusion[label][label] for label in (1, 2))
    invalid = sum(confusion[label]["invalid"] for label in (1, 2))
    return {
        "examples": count, "correct": correct, "invalid": invalid,
        "accuracy": correct / count, "invalid_rate": invalid / count,
        "accuracy_on_valid": correct / (count - invalid) if count > invalid else None,
        "confusion_matrix": [[confusion[label][column] for column in (1, 2, "invalid")]
                             for label in (1, 2)],
        "confusion_matrix_axes": "rows = true label 1, 2; columns = predicted 1, 2, invalid",
        "finish_reasons": dict(Counter(record["finish_reason"] for record in records)),
        "tokens": dict(tokens),
        "replies_with_reasoning": sum(THINKING_END in (record["raw_response"] or "")
                                      for record in records) if thinking else None,
        "served_models": sorted({str(record["served_model"]) for record in records}),
    }


def read_saved_replies(run_dir: Path, examples) -> list[dict]:
    """Replies of an interrupted run; they must be the first examples of the split, in order."""
    with (run_dir / "responses.jsonl").open() as stream:
        records = [json.loads(line) for line in stream]
    fields = ("observation_1", "observation_2", "hypothesis_1", "hypothesis_2", "label")
    for index, record in enumerate(records):
        if record["example_index"] != index or any(
                record[field] != examples[index][field] for field in fields):
            raise SystemExit(f"{run_dir}: saved reply {index} does not match the split")
    return records


def log_to_wandb(run: wandb.Run, metrics: dict, records: list[dict], split: str) -> None:
    """Log one evaluation: scalar metrics, confusion matrix, and every reply.

    Keys use the llm/ prefix, because start_run plots validation/* against epochs, which a
    prompted model does not have. Each run logs one point, which W&B can show as one bar per run.
    """
    examples = metrics["examples"]
    scalars = {
        "llm/accuracy": metrics["accuracy"], "llm/invalid_rate": metrics["invalid_rate"],
        "llm/accuracy_on_valid": metrics["accuracy_on_valid"],
        "llm/runtime_seconds": metrics["runtime_seconds"],
        "llm/prompt_tokens": metrics["tokens"].get("prompt_tokens"),
        "llm/completion_tokens": metrics["tokens"].get("completion_tokens"),
        "llm/completion_tokens_per_example": metrics["tokens"].get("completion_tokens", 0) / examples,
    }
    if metrics.get("replies_with_reasoning") is not None:
        scalars["llm/replies_with_reasoning"] = metrics["replies_with_reasoning"]
    replies = wandb.Table(columns=[
        "example_index", "observation_1", "hypothesis_1", "hypothesis_2", "observation_2",
        "label", "predicted", "correct", "raw_response", "completion_tokens",
    ])
    for record in records:
        replies.add_data(
            record["example_index"], record["observation_1"], record["hypothesis_1"],
            record["hypothesis_2"], record["observation_2"], record["label"],
            # W&B table columns need one type: "1", "2", or "invalid".
            str(record["predicted_label"] or "invalid"), record["correct"], record["raw_response"],
            (record["usage"] or {}).get("completion_tokens"),
        )
    run.log({
        **scalars,
        "llm/confusion_matrix": wandb.plot.confusion_matrix(
            y_true=[record["label"] - 1 for record in records],
            preds=[(record["predicted_label"] or 3) - 1 for record in records],
            class_names=["1", "2", "invalid"], title=f"Confusion matrix ({split})",
        ),
        "llm/replies": replies,
    })
    # One LLM run is a single evaluation, so nothing is selected inside it; the key only puts
    # LLM and Transformer runs into one column of the W&B runs table.
    accuracy_key = "best_validation_accuracy" if split == "validation" else f"{split}_accuracy"
    run.summary.update({
        accuracy_key: metrics["accuracy"], "invalid": metrics["invalid"],
        "correct": metrics["correct"], "runtime_seconds": metrics["runtime_seconds"],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation",
                        help="Use test only once, after the prompt is frozen on validation")
    parser.add_argument("--prompt", choices=PROMPT_STYLES, default="zero_shot")
    parser.add_argument("--shots", type=int, default=4, help="Training demonstrations for few_shot")
    parser.add_argument("--shot-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Only the first N examples (smoke checks)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--swap-hypotheses", action="store_true",
                        help="Present hypothesis 2 first (analysis of position bias)")
    parser.add_argument("--answer-logprobs", type=int, metavar="K",
                        help="Also request the top K alternatives of the answer token (confidence)")
    parser.add_argument("--persona", choices=sorted(PERSONAS),
                        help="Put this persona sentence before the system prompt (persona experiment)")
    parser.add_argument("--max-tokens", type=int,
                        help="Output token limit; default 16, or 8192 for a -thinking model")
    parser.add_argument("--workers", type=int, default=4, help="Parallel API requests")
    parser.add_argument("--base-url", default=API_URL)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR",
                        help="Continue an interrupted run: keep its saved replies, request the rest")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-project", default="nlp-transformers")
    parser.add_argument("--wandb-group", default="P2-LLM")
    args = parser.parse_args()
    thinking = args.model.endswith("-thinking")
    if args.max_tokens is None:
        # One of the first 10 validation replies used 4,030 tokens; cut-off replies are invalid.
        args.max_tokens = 8192 if thinking else 16
    if thinking and args.answer_logprobs:
        parser.error("--answer-logprobs needs a non-thinking model: its first token is the answer")
    if thinking and args.persona:
        parser.error("--persona needs a non-thinking model: the thinking model gets no system prompt")
    if thinking and args.prompt == "few_shot":
        parser.error("the thinking model is evaluated zero-shot (demonstrations contain no reasoning)")
    if args.prompt == "few_shot" and (args.shots < 2 or args.shots % 2):
        parser.error("few_shot needs a positive, even number of --shots")
    if min(args.workers, args.max_tokens, args.limit or 1) < 1 or args.temperature < 0:
        parser.error("workers, max tokens, and limit must be positive; temperature nonnegative")

    key = read_api_key()
    available = request_json(f"{args.base_url}/models", key)["data"]
    listing = next((model for model in available if model["id"] == args.model), None)
    if listing is None:
        parser.error(f"{args.model} is not served; available: {[m['id'] for m in available]}")

    data = load_art_dataset(include_test=args.split == "test")
    examples = data[args.split]
    if args.limit:
        examples = examples.select(range(min(args.limit, len(examples))))
    shots = args.shots if args.prompt == "few_shot" else 0
    demonstration_indices = (
        choose_demonstrations(data["train"], shots, args.shot_seed) if shots else []
    )
    demonstrations = [data["train"][i] for i in demonstration_indices]

    prompt_label = f"few-shot {shots}" if shots else "zero-shot"
    model_label = args.model.split("/")[-1]
    run_name = f"LLM | {model_label} | {prompt_label} | {args.split}"
    run_name += f" | persona {args.persona}" if args.persona else ""
    run_name += " | swapped order" if args.swap_hypotheses else ""
    run_name += " | answer probabilities" if args.answer_logprobs else ""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = args.resume or args.output_dir or (
        Path("outputs/project2/llm")
        / (f"{args.prompt}{shots or ''}{'_thinking' if thinking else ''}"
           f"{'_' + args.persona if args.persona else ''}"
           f"{'_swapped' if args.swap_hypotheses else ''}{'_logprobs' if args.answer_logprobs else ''}"
           f"_{args.split}_{timestamp}")
    )
    if not args.resume:
        output_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        "approach": "prompted LLM", "run_name": run_name,
        "model": args.model, "model_listing": listing, "base_url": args.base_url,
        "thinking": "enabled (-thinking model ID)" if thinking else "disabled (non-thinking model ID)",
        "precision": "not disclosed by the API", "revision": "not pinnable via the API",
        "split": args.split, "examples": len(examples), "limit": args.limit,
        "prompt_style": args.prompt, "shots": shots, "shot_seed": args.shot_seed if shots else None,
        "demonstration_indices": demonstration_indices,
        "system_prompt": None if thinking else system_prompt(args.persona),
        "instructions_in_user_message": THINKING_INSTRUCTIONS if thinking else None,
        "question": THINKING_QUESTION if thinking else QUESTION,
        "answer_pattern": (THINKING_ANSWER_PATTERN if thinking else ANSWER_PATTERN).pattern,
        "answer_extraction": (f"last non-empty line after the last {THINKING_END} (whole reply "
                              "if absent)") if thinking else "whole reply",
        # None for the standard runs, so runs from before these options can still be resumed.
        "hypothesis_order": "swapped" if args.swap_hypotheses else None,
        "answer_logprobs": args.answer_logprobs,
        "persona": args.persona,
        "temperature": args.temperature, "max_tokens": args.max_tokens, "workers": args.workers,
        # A thinking reply near max_tokens takes about 2 minutes (about 70 tokens/s, 2026-12-03),
        # and a retry at temperature 0 repeats the same generation, so 120 s would always fail.
        "request_timeout_seconds": 600 if thinking else 120,
        "dataset_fingerprint": examples._fingerprint,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    records, run_id = [], None
    if args.resume:
        saved = json.loads((output_dir / "config.json").read_text())
        # Everything that determines the replies must match; timeout and workers may change.
        may_differ = ("started_at", "request_timeout_seconds", "workers", "model_listing")
        changed = [name for name in settings
                   if name not in may_differ and saved.get(name) != settings[name]]
        if changed:
            parser.error(f"--resume settings differ from {output_dir}/config.json: {changed}")
        settings["started_at"] = saved["started_at"]
        settings["resumed_at"] = saved.get("resumed_at", []) + [datetime.now(timezone.utc).isoformat()]
        records = read_saved_replies(output_dir, examples)
        if args.wandb_mode != "disabled":
            run_id = json.loads((output_dir / "wandb.json").read_text())["wandb_run_id"]
    (output_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"{run_name}: {len(examples)} examples, {len(records)} already saved -> {output_dir}",
          flush=True)

    tracking_config = TrackingConfig(project=args.wandb_project, mode=args.wandb_mode, log_model=False)
    with start_run(settings, run_name, output_dir, tracking_config, args.wandb_group,
                   job_type="evaluate", run_id=run_id) as tracking:
        # Written first, so an interrupted run can be resumed into the same W&B run.
        (output_dir / "wandb.json").write_text(
            json.dumps(run_details(tracking, args.wandb_mode), indent=2) + "\n")
        pending = examples.select(range(len(records), len(examples)))
        started = time.perf_counter()
        with ThreadPoolExecutor(args.workers) as pool, \
                (output_dir / "responses.jsonl").open("a" if args.resume else "w") as responses:
            futures = [
                pool.submit(ask_model, args.base_url, key, settings,
                            build_messages(swap_hypotheses(example) if args.swap_hypotheses
                                           else example, demonstrations, thinking, args.persona))
                for example in pending
            ]
            try:
                for index, (example, future) in enumerate(
                    tqdm(zip(pending, futures, strict=True), total=len(pending), desc=args.split),
                    start=len(records),
                ):
                    reply = future.result()
                    position = parse_answer(reply["raw_response"], thinking)
                    # The answer names a position; with swapped order, position 1 is hypothesis 2.
                    predicted = 3 - position if args.swap_hypotheses and position else position
                    record = {
                        "example_index": index, **dict(example), "predicted_label": predicted,
                        "correct": predicted == example["label"], **reply,
                    }
                    if args.swap_hypotheses:
                        record["answered_position"] = position
                    if args.answer_logprobs:
                        record["probabilities"] = answer_probabilities(
                            reply["first_token_logprobs"], args.swap_hypotheses)
                    records.append(record)
                    responses.write(json.dumps(record) + "\n")
                    responses.flush()
            except BaseException:
                # Do not keep sending (and paying for) queued requests after a failure.
                pool.shutdown(cancel_futures=True)
                raise
        metrics = {
            "split": args.split, **count_replies(records, thinking),
            # Wall time of this session only; a resumed run reports when it resumed and from where.
            "runtime_seconds": time.perf_counter() - started,
            "resumed_after_examples": len(records) - len(pending) if args.resume else None,
            "peak_gpu_memory_gb": None,
            **run_details(tracking, args.wandb_mode),
        }
        log_to_wandb(tracking, metrics, records, args.split)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({name: metrics[name] for name in
                      ("accuracy", "invalid_rate", "accuracy_on_valid", "runtime_seconds")}), flush=True)


if __name__ == "__main__":
    main()
