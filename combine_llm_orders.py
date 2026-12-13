"""Combine an LLM run in dataset order with its swapped-order run by averaging answer probabilities.

Both runs come from evaluate_llm.py with --answer-logprobs, one of them with --swap-hypotheses.
Per example, P(hypothesis 1) and P(hypothesis 2) (already in dataset order) are averaged over the
two orders, and the hypothesis with the higher average is predicted. This makes the prediction
independent of the order in which the hypotheses are shown. No model requests are made.

Usage:
    uv run python combine_llm_orders.py <run in dataset order> <swapped-order run>
"""

import argparse
from datetime import datetime
import json
from pathlib import Path

from evaluate_llm import count_replies, log_to_wandb
from src.art_reasoning.tracking import TrackingConfig, run_details, start_run

# Settings that must be identical, so that the two runs differ only in the hypothesis order.
SHARED_SETTINGS = (
    "model", "split", "examples", "limit", "prompt_style", "shots", "shot_seed",
    "demonstration_indices", "system_prompt", "question", "answer_pattern", "temperature",
    "max_tokens", "answer_logprobs", "dataset_fingerprint",
)
EXAMPLE_FIELDS = ("observation_1", "observation_2", "hypothesis_1", "hypothesis_2", "label")


def read_run(run_dir: Path) -> tuple[dict, list[dict]]:
    config = json.loads((run_dir / "config.json").read_text())
    with (run_dir / "responses.jsonl").open() as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != config["examples"]:
        raise SystemExit(f"{run_dir}: {len(records)} replies for {config['examples']} examples")
    return config, records


def average_prediction(first: list[float] | None, second: list[float] | None) -> tuple[int | None, list[float] | None]:
    """Predicted hypothesis from the averaged probabilities; None if no order gives a digit or on a tie."""
    available = [probabilities for probabilities in (first, second) if probabilities]
    if not available:
        return None, None
    averaged = [sum(values) / len(available) for values in zip(*available)]
    if averaged[0] == averaged[1]:
        return None, averaged
    return (1 if averaged[0] > averaged[1] else 2), averaged


def combine(original: list[dict], swapped: list[dict]) -> list[dict]:
    combined = []
    for first, second in zip(original, swapped, strict=True):
        if first["example_index"] != second["example_index"] or any(
                first[field] != second[field] for field in EXAMPLE_FIELDS):
            raise SystemExit(f"Example {first['example_index']} differs between the two runs")
        predicted, averaged = average_prediction(first["probabilities"], second["probabilities"])
        usage = {name: (first["usage"] or {}).get(name, 0) + (second["usage"] or {}).get(name, 0)
                 for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
        combined.append({
            "example_index": first["example_index"],
            **{field: first[field] for field in EXAMPLE_FIELDS},
            "predicted_label": predicted, "correct": predicted == first["label"],
            "probabilities": averaged,
            "probabilities_dataset_order": first["probabilities"],
            "probabilities_swapped_order": second["probabilities"],
            "predicted_label_dataset_order": first["predicted_label"],
            "predicted_label_swapped_order": second["predicted_label"],
            "raw_response": f"dataset order: {first['raw_response']!r}; swapped order: {second['raw_response']!r}",
            "finish_reason": f"{first['finish_reason']}/{second['finish_reason']}",
            "served_model": first["served_model"], "usage": usage,
        })
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original", type=Path, help="Run in dataset order, with answer probabilities")
    parser.add_argument("swapped", type=Path, help="Run with --swap-hypotheses, with answer probabilities")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-project", default="nlp-transformers")
    parser.add_argument("--wandb-group", default="P2-LLM")
    args = parser.parse_args()

    original_config, original = read_run(args.original)
    swapped_config, swapped = read_run(args.swapped)
    if original_config.get("hypothesis_order") is not None or swapped_config.get("hypothesis_order") != "swapped":
        parser.error("the first run must use dataset order, the second --swap-hypotheses")
    if not original_config.get("answer_logprobs"):
        parser.error("both runs need --answer-logprobs")
    differing = [name for name in SHARED_SETTINGS if original_config.get(name) != swapped_config.get(name)]
    if differing:
        parser.error(f"the runs differ in {differing}")

    records = combine(original, swapped)
    split = original_config["split"]
    run_name = original_config["run_name"].replace(" | answer probabilities", "") + " | order-averaged"
    persona = original_config.get("persona")  # absent in runs from before --persona
    prompt = f"{original_config['prompt_style']}{original_config['shots'] or ''}"
    prompt += f"_{persona}" if persona else ""
    output_dir = Path("outputs/project2/llm") / (
        f"{prompt}_order_averaged_{split}_{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    output_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        **{name: original_config[name] for name in SHARED_SETTINGS},
        "persona": persona,
        "approach": "prompted LLM", "run_name": run_name,
        "method": ("average of P(hypothesis 1) and P(hypothesis 2) over dataset order and swapped "
                   "order; predicted: higher average; invalid if no order gives the digits 1/2, or on a tie"),
        "source_runs": {"dataset_order": str(args.original), "swapped_order": str(args.swapped)},
        "source_wandb_runs": {name: json.loads((run_dir / "wandb.json").read_text())["wandb_run_id"]
                              for name, run_dir in (("dataset_order", args.original),
                                                    ("swapped_order", args.swapped))},
    }
    (output_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    with (output_dir / "responses.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")

    tracking_config = TrackingConfig(project=args.wandb_project, mode=args.wandb_mode, log_model=False)
    with start_run(settings, run_name, output_dir, tracking_config, args.wandb_group,
                   job_type="evaluate") as tracking:
        metrics = {
            "split": split, **count_replies(records, thinking=False),
            "runtime_seconds": None,  # no requests; the source runs record their runtime
            "order_dependent_examples": sum(record["predicted_label_dataset_order"]
                                            != record["predicted_label_swapped_order"]
                                            for record in records),
            "text_invalid_replies": {
                "dataset_order": sum(record["predicted_label_dataset_order"] is None for record in records),
                "swapped_order": sum(record["predicted_label_swapped_order"] is None for record in records),
            },
            **run_details(tracking, args.wandb_mode),
        }
        log_to_wandb(tracking, metrics, records, split)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"{run_name} -> {output_dir}")
    print(json.dumps({name: metrics[name] for name in
                      ("accuracy", "invalid_rate", "order_dependent_examples", "text_invalid_replies")}))


if __name__ == "__main__":
    main()
