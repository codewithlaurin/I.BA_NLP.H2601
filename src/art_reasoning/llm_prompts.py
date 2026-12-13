"""Chat prompts and the fixed answer parser for the prompted-LLM approach on ART."""

from collections.abc import Mapping, Sequence
import random
import re


SYSTEM_PROMPT = (
    "You solve abductive commonsense reasoning tasks. Observation 1 is the beginning and "
    "Observation 2 is the end of a short story. Decide which hypothesis more plausibly "
    "explains what happened in between. Answer with only the number 1 or 2."
)
QUESTION = "Which hypothesis better explains Observation 2? Answer with only 1 or 2."
# Persona experiment (exploratory, after the test evaluation; 2026-12-13): one sentence placed
# before SYSTEM_PROMPT. The neutral sentences add no role and show how much any one-sentence
# change moves the answers; "child" checks whether the model reacts to a persona at all.
PERSONAS = {
    "neutral_task": "This is a text-based task.",
    "neutral_english": "The text below is in English.",
    "helpful_assistant": "You are a helpful assistant.",
    "logic_expert": "You are a logic expert.",
    "commonsense_expert": "You are an expert in commonsense reasoning.",
    "detective": "You are a detective who reconstructs what happened from clues.",
    "chef": "You are a chef.",
    "child": "You are a five-year-old child.",
}
# The thinking model skipped its reasoning with a system prompt or an "answer with only"
# rule (checked on training examples, 2026-11-28). It gets the task text in the user message
# and a fixed final answer line instead.
THINKING_INSTRUCTIONS = (
    "You solve abductive commonsense reasoning tasks. Observation 1 is the beginning and "
    "Observation 2 is the end of a short story. Decide which hypothesis more plausibly "
    "explains what happened in between."
)
THINKING_QUESTION = (
    'Which hypothesis better explains Observation 2? '
    'End with a final line of the form "Answer: 1" or "Answer: 2".'
)
# Apertus' thinking model returns <|inner_prefix|>reasoning<|inner_suffix|>final answer.
THINKING_END = "<|inner_suffix|>"
PROMPT_STYLES = ("zero_shot", "few_shot")
# Fixed before any evaluation: the whole reply must be 1 or 2, optionally with surrounding
# whitespace and one trailing period. Anything else counts as invalid (and as incorrect).
ANSWER_PATTERN = re.compile(r"\s*([12])\.?\s*")
# Thinking model: the last non-empty line after THINKING_END (or of the whole reply, if the
# model did not reason) must be "Answer: 1" or "Answer: 2", optionally with a trailing period.
THINKING_ANSWER_PATTERN = re.compile(r"Answer:\s*([12])\.?")


def format_example(example: Mapping, question: str = QUESTION) -> str:
    """Raw ART text, field order as in the dataset; no preprocessing."""
    return (
        f"Observation 1: {example['observation_1']}\n"
        f"Observation 2: {example['observation_2']}\n"
        f"Hypothesis 1: {example['hypothesis_1']}\n"
        f"Hypothesis 2: {example['hypothesis_2']}\n\n"
        f"{question}"
    )


def choose_demonstrations(train: Sequence[Mapping], shots: int, seed: int) -> list[int]:
    """Training indices for few-shot prompts, half with label 1 and half with label 2.

    The order is shuffled with the same seed, so the answer pattern is not 1, 1, 2, 2.
    """
    if shots % 2:
        raise ValueError("shots must be even, so both labels appear equally often")
    generator = random.Random(seed)
    by_label = {label: [i for i, example in enumerate(train) if example["label"] == label]
                for label in (1, 2)}
    chosen = [i for label in (1, 2) for i in generator.sample(by_label[label], shots // 2)]
    generator.shuffle(chosen)
    return chosen


def system_prompt(persona: str | None = None) -> str:
    """SYSTEM_PROMPT, preceded by the sentence of a persona from PERSONAS if one is given."""
    return f"{PERSONAS[persona]} {SYSTEM_PROMPT}" if persona else SYSTEM_PROMPT


def build_messages(
    example: Mapping, demonstrations: Sequence[Mapping] = (), thinking: bool = False,
    persona: str | None = None,
) -> list[dict]:
    """System prompt (with an optional persona), optional demonstration turns with their gold
    answers, then the example.

    The thinking model gets a single user message (instructions and example), no system prompt.
    """
    if thinking:
        if demonstrations:
            raise ValueError("demonstrations without reasoning would teach the thinking model to skip it")
        if persona:
            raise ValueError("the thinking model gets no system prompt, so there is no place for a persona")
        content = THINKING_INSTRUCTIONS + "\n\n" + format_example(example, THINKING_QUESTION)
        return [{"role": "user", "content": content}]
    messages = [{"role": "system", "content": system_prompt(persona)}]
    for demonstration in demonstrations:
        messages.append({"role": "user", "content": format_example(demonstration)})
        messages.append({"role": "assistant", "content": str(demonstration["label"])})
    messages.append({"role": "user", "content": format_example(example)})
    return messages


def parse_answer(response: str | None, thinking: bool = False) -> int | None:
    """Return label 1 or 2, or None for an invalid reply.

    A thinking reply cut off by the token limit has no answer line and is invalid.
    """
    if response is None:
        return None
    if thinking:
        lines = [line.strip() for line in response.rsplit(THINKING_END, 1)[-1].splitlines()]
        lines = [line for line in lines if line]
        match = THINKING_ANSWER_PATTERN.fullmatch(lines[-1]) if lines else None
    else:
        match = ANSWER_PATTERN.fullmatch(response)
    return int(match.group(1)) if match else None
