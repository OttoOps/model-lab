"""
Generate synthetic long-context tasks with verifiable answers.

Task types:
1. Needle-in-a-haystack (NIAH) - find a hidden value in noise
2. Aggregation - count/sum across the entire context
3. Multi-hop - answer requires connecting info from multiple locations
"""

import json
import random
import string
from pathlib import Path

TASKS_DIR = Path("tasks")


def random_words(n: int) -> str:
    words = []
    for _ in range(n):
        length = random.randint(3, 10)
        words.append("".join(random.choices(string.ascii_lowercase, k=length)))
    return " ".join(words)


def make_niah_tasks(count: int = 20, context_lines: int = 5000) -> list[dict[str, str]]:
    """Hide a specific value in a large body of random text."""
    tasks = []
    for i in range(count):
        magic_number = random.randint(100000, 999999)
        insert_line = random.randint(context_lines // 4, 3 * context_lines // 4)

        lines = []
        for line_num in range(context_lines):
            if line_num == insert_line:
                lines.append(f"The secret activation code is {magic_number}.")
            else:
                lines.append(random_words(random.randint(8, 20)))

        tasks.append(
            {
                "id": f"niah_{i:03d}",
                "type": "niah",
                "query": "What is the secret activation code hidden in the text?",
                "context": "\n".join(lines),
                "expected_answer": str(magic_number),
            }
        )
    return tasks


def make_aggregation_tasks(
    count: int = 20, num_entries: int = 200
) -> list[dict[str, str]]:
    """Count items matching a criterion across the entire context."""
    categories = ["electronics", "clothing", "food", "furniture", "books"]
    tasks = []

    for i in range(count):
        target_category = random.choice(categories)
        entries = []
        target_count = 0

        for j in range(num_entries):
            cat = random.choice(categories)
            price = round(random.uniform(5.0, 500.0), 2)
            name = f"Item-{j:04d}"
            entries.append(f"{name} | category: {cat} | price: ${price}")
            if cat == target_category:
                target_count += 1

        # Pad with noise lines between entries
        lines = []
        for entry in entries:
            lines.append(entry)
            noise_count = random.randint(2, 8)
            for _ in range(noise_count):
                lines.append(random_words(random.randint(5, 15)))

        tasks.append(
            {
                "id": f"agg_{i:03d}",
                "type": "aggregation",
                "query": f"How many items belong to the '{target_category}' "
                "category? Give the exact count.",
                "context": "\n".join(lines),
                "expected_answer": str(target_count),
            }
        )
    return tasks


def make_multihop_tasks(
    count: int = 10, context_lines: int = 3000
) -> list[dict[str, str]]:
    """Answer requires connecting two pieces of info from different locations."""
    tasks = []

    for i in range(count):
        person = random.choice(["Alice", "Bob", "Carol", "Dave", "Eve"])
        city = random.choice(["Denver", "Portland", "Austin", "Miami", "Chicago"])
        year = random.randint(1990, 2020)
        item = random.choice(
            ["a golden key", "a silver compass", "a jade ring", "a bronze medal"]
        )

        fact1_line = random.randint(context_lines // 5, 2 * context_lines // 5)
        fact2_line = random.randint(3 * context_lines // 5, 4 * context_lines // 5)

        lines = []
        for line_num in range(context_lines):
            if line_num == fact1_line:
                lines.append(f"{person} moved to {city} in the year {year}.")
            elif line_num == fact2_line:
                lines.append(f"The person who lives in {city} owns {item}.")
            else:
                lines.append(random_words(random.randint(8, 20)))

        tasks.append(
            {
                "id": f"multihop_{i:03d}",
                "type": "multihop",
                "query": f"What does {person} own?",
                "context": "\n".join(lines),
                "expected_answer": item,
            }
        )
    return tasks


def main() -> None:
    TASKS_DIR.mkdir(parents=True, exist_ok=True)

    niah = make_niah_tasks(count=20, context_lines=5000)
    agg = make_aggregation_tasks(count=20, num_entries=200)
    multihop = make_multihop_tasks(count=10, context_lines=3000)

    with open(TASKS_DIR / "niah.json", "w") as f:
        json.dump(niah, f, indent=2)
    print(f"Created {len(niah)} needle-in-a-haystack tasks")

    with open(TASKS_DIR / "aggregation.json", "w") as f:
        json.dump(agg, f, indent=2)
    print(f"Created {len(agg)} aggregation tasks")

    with open(TASKS_DIR / "multihop.json", "w") as f:
        json.dump(multihop, f, indent=2)
    print(f"Created {len(multihop)} multi-hop tasks")

    total = len(niah) + len(agg) + len(multihop)
    print(f"\nTotal: {total} tasks in {TASKS_DIR}/")


if __name__ == "__main__":
    main()
