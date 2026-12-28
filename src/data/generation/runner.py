
from .config import (
    INTENTS,
    GENERATION_BATCH_SIZE,
    REQUIRE_HUMAN_REVIEW,
    GENERATION_DRAFTS_PATH,
)
from .manager import calculate_generation_plan
from .generator import (
    check_ollama_connection,
    generate_examples,
    save_drafts,
)


def run_generation(
    selected_intents: list[str] | None = None,
    selected_splits: list[str] | None = None,
) -> None:

    if REQUIRE_HUMAN_REVIEW is not True:
        raise RuntimeError(
            "Human review must remain enabled."
        )

    selected_intents = selected_intents or INTENTS
    selected_splits = selected_splits or ["train", "validation"]

    invalid_intents = set(selected_intents) - set(INTENTS)
    if invalid_intents:
        raise ValueError(f"Unsupported intents: {invalid_intents}")

    if "test" in selected_splits:
        raise ValueError("Test set generation is disabled.")

    if not set(selected_splits).issubset({"train", "validation"}):
        raise ValueError("Unsupported split selected.")

    plan = calculate_generation_plan()

    tasks = [
        task for task in plan
        if task["intent"] in selected_intents
        and task["split"] in selected_splits
    ]

    if not tasks:
        print("No missing records for selected tasks.")
        return

    if not check_ollama_connection():
        raise ConnectionError(
            "Ollama is unavailable or configured model is missing."
        )

    print(f"Generation tasks selected: {len(tasks)}")

    for task in tasks:
        intent = task["intent"]
        language = task["language"]
        split = task["split"]
        comparison_type = task.get("comparison_type")
        remaining = task["missing"]

        print(
            f"\nGenerating: {intent} | "
            f"{comparison_type or 'general'} | "
            f"{language} | {split}"
        )

        while remaining > 0:
            batch_count = min(
                GENERATION_BATCH_SIZE,
                remaining,
            )

            print(f"Requesting {batch_count} examples...")

            examples = generate_examples(
                intent=intent,
                language=language,
                count=batch_count,
                comparison_type=comparison_type,
            )

            drafts = [
    {
        **example,
        "split": split,
        **(
            {"comparison_type": comparison_type}
            if comparison_type is not None
            else {}
        ),
    }
    for example in examples
]

            save_drafts(drafts)

            remaining -= len(drafts)

            print(
                f"Saved {len(drafts)} drafts. "
                f"Remaining for this task: {remaining}"
            )

    print("\nGeneration run completed.")
    print(f"Draft file: {GENERATION_DRAFTS_PATH}")
    print("All generated records require human review.")


if __name__ == "__main__":
    run_generation(
        selected_intents=INTENTS,
        selected_splits=["train", "validation"],
    )