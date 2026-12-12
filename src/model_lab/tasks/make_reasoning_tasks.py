"""
Generate tasks that REQUIRE llm_query() sub-calls to solve.

Unlike the synthetic pattern-matching tasks (regex-solvable), these tasks
need the model to read and understand text chunks - forcing genuine RLM
orchestration: chunk -> sub-call for reasoning -> aggregate.

Task types:
1. Sentiment aggregation - determine overall sentiment from many reviews
2. Contradiction detection - find conflicting statements across a document
3. Policy application - apply rules from one section to scenarios in another
4. Summary synthesis - combine summaries of chunks into a coherent whole
"""

import json
import random
from pathlib import Path
from typing import Any

TASKS_DIR = Path("tasks")

PRODUCTS = [
    "Widget Pro",
    "DataSync",
    "CloudVault",
    "NetGuard",
    "QuickBooks Alternative",
]
SENTIMENTS = ["positive", "negative", "neutral", "mixed"]

POSITIVE_TEMPLATES = [
    "I've been using {product} for {months} months and it's been excellent. {detail}",
    "{product} exceeded my expectations. {detail} Would definitely recommend.",
    "Great experience with {product}. {detail} Five stars from me.",
    "After switching to {product}, our team's productivity improved significantly. "
    "{detail}",
    "{product} is worth every penny. {detail} Can't imagine going back.",
]

NEGATIVE_TEMPLATES = [
    "{product} has been nothing but trouble. {detail} Very disappointed.",
    "I regret purchasing {product}. {detail} Looking for alternatives.",
    "Stay away from {product}. {detail} Waste of money.",
    "After {months} months with {product}, I'm switching. {detail} Not recommended.",
    "{product} customer support is terrible. {detail} They don't care about users.",
]

NEUTRAL_TEMPLATES = [
    "{product} is okay for basic use. {detail} Nothing special though.",
    "It does what it says. {detail} {product} is neither great nor terrible.",
    "{product} works fine for our needs. {detail} Average product overall.",
    "We use {product} but it's just adequate. {detail} There might be better options.",
]

POSITIVE_DETAILS = [
    "The interface is intuitive and well-designed.",
    "Setup took only 15 minutes and everything worked immediately.",
    "Their customer support team resolved my issue within an hour.",
    "The reporting features are comprehensive and easy to customize.",
    "Integration with our existing tools was seamless.",
    "Performance has been rock solid even under heavy load.",
    "The mobile app works just as well as the desktop version.",
    "Regular updates keep adding useful features without breaking anything.",
]

NEGATIVE_DETAILS = [
    "The interface is confusing and poorly organized.",
    "Setup took two weeks and required three support calls.",
    "Customer support takes days to respond and never resolves issues.",
    "Basic features are missing that competitors have had for years.",
    "It crashes at least once a week during critical operations.",
    "The pricing keeps increasing with no corresponding improvements.",
    "The mobile experience is terrible and basically unusable.",
    "Updates frequently break existing functionality.",
]

NEUTRAL_DETAILS = [
    "The interface is functional but not particularly elegant.",
    "Setup was straightforward but took longer than advertised.",
    "Support is responsive but solutions are often workarounds.",
    "It has the features we need but nothing beyond that.",
    "Performance is acceptable for our current scale.",
]


def make_review(product: str, sentiment: str) -> str:
    months = random.randint(1, 24)
    if sentiment == "positive":
        template = random.choice(POSITIVE_TEMPLATES)
        detail = random.choice(POSITIVE_DETAILS)
    elif sentiment == "negative":
        template = random.choice(NEGATIVE_TEMPLATES)
        detail = random.choice(NEGATIVE_DETAILS)
    else:
        template = random.choice(NEUTRAL_TEMPLATES)
        detail = random.choice(NEUTRAL_DETAILS)
    return template.format(product=product, months=months, detail=detail)


def pad_with_noise(text: str, noise_lines: int = 5) -> str:
    noise = []
    filler_topics = [
        "The quarterly report shows steady growth in the enterprise segment.",
        "Team meeting notes from last Thursday are now available on the wiki.",
        "Please review the updated compliance documentation before Friday.",
        "The new office parking policy takes effect next month.",
        "IT is performing server maintenance this weekend from 2am to 6am.",
        "Don't forget to submit your expense reports by end of month.",
        "The cafeteria menu has been updated with new healthy options.",
        "Building access cards will be replaced starting next quarter.",
        "The annual company retreat is scheduled for September.",
        "New recycling bins have been installed on every floor.",
    ]
    for _ in range(noise_lines):
        noise.append(random.choice(filler_topics))
    return text + "\n" + "\n".join(noise)


def make_sentiment_tasks(count: int = 15) -> list[dict[str, str]]:
    """
    Lots of reviews for a product, padded with noise. Model must read
    chunks via sub-calls to determine overall sentiment - can't regex this.
    """
    tasks = []
    for i in range(count):
        product = random.choice(PRODUCTS)

        # Set a clear majority sentiment
        majority = random.choice(["positive", "negative"])
        if majority == "positive":
            dist = {
                "positive": random.randint(60, 80),
                "negative": random.randint(5, 15),
                "neutral": random.randint(10, 20),
            }
        else:
            dist = {
                "positive": random.randint(5, 15),
                "negative": random.randint(60, 80),
                "neutral": random.randint(10, 20),
            }

        reviews = []
        for sentiment, n in dist.items():
            for _ in range(n):
                reviews.append(
                    pad_with_noise(
                        make_review(product, sentiment),
                        noise_lines=random.randint(10, 30),
                    )
                )

        random.shuffle(reviews)
        context = f"Product Review Collection for {product}\n{'=' * 50}\n\n"
        for j, review in enumerate(reviews):
            context += f"--- Review #{j + 1} ---\n{review}\n\n"

        tasks.append(
            {
                "id": f"sentiment_{i:03d}",
                "type": "sentiment",
                "query": (
                    f"What is the overall customer sentiment toward {product}? "
                    "Analyze all reviews and provide your assessment as one word: "
                    "positive, negative, or mixed."
                ),
                "context": context,
                "expected_answer": majority,
            }
        )
    return tasks


POLICY_RULES = [
    {
        "rule": (
            "Services billed with modifier 59 require documentation of a distinct "
            "procedural service that is separate from other services performed on the "
            "same day."
        ),
        "scenario": (
            "A provider bills two evaluation procedures on the same day with modifier "
            "59 but the notes only describe one continuous evaluation session."
        ),
        "compliant": False,
        "answer": "non-compliant",
    },
    {
        "rule": (
            "Telehealth services must include documentation of the patient's informed "
            "consent and the technology platform used."
        ),
        "scenario": (
            "A telehealth session note includes the treatment provided and patient "
            "response but does not mention how consent was obtained or which platform "
            "was used."
        ),
        "compliant": False,
        "answer": "non-compliant",
    },
    {
        "rule": (
            "Group therapy sessions must document the medical necessity for group "
            "format, identify all participants by initials, and describe each "
            "patient's participation."
        ),
        "scenario": (
            "A group therapy note lists 6 participants by initials, explains that "
            "group format supports peer learning for social skills, and includes a "
            "brief note on each patient's engagement level."
        ),
        "compliant": True,
        "answer": "compliant",
    },
    {
        "rule": (
            "Supervision documentation must identify the supervisor, supervisee, the "
            "client discussed, the supervision method (direct/indirect), and any "
            "clinical recommendations."
        ),
        "scenario": (
            "A supervision note names the supervisor and supervisee, states they "
            "discussed client J.M., and records recommendations for treatment plan "
            "modification. The supervision method is not specified."
        ),
        "compliant": False,
        "answer": "non-compliant",
    },
    {
        "rule": (
            "Crisis intervention services require documentation of the presenting "
            "crisis, risk assessment findings, interventions provided, and a safety "
            "plan."
        ),
        "scenario": (
            "The crisis note describes the patient's acute distress, documents a "
            "Columbia Suicide Severity Rating Scale score of 3, lists de-escalation "
            "techniques used, and includes a written safety plan with emergency "
            "contacts."
        ),
        "compliant": True,
        "answer": "compliant",
    },
]


def make_policy_tasks(count: int = 10) -> list[dict[str, Any]]:
    """
    Rules in one part of the document, scenarios in another, separated by noise.
    Model must read rules via sub-call, then read scenario via sub-call, then reason.
    """
    tasks = []
    for i in range(count):
        item = POLICY_RULES[i % len(POLICY_RULES)]

        # Build a long document with rules section, noise, then scenarios
        noise_block = "\n".join(
            [
                random.choice(
                    [
                        "This section intentionally left for future policy updates.",
                        "Refer to the current CPT codebook for complete code "
                        "descriptions.",
                        "All documentation must be completed within 24 hours of "
                        "service delivery.",
                        "Electronic signatures are acceptable per organizational "
                        "policy effective 2024.",
                        "Staff should review the compliance training module annually.",
                        "Audit results from Q3 showed a 94% compliance rate across "
                        "all service lines.",
                        "The billing department processes claims on a 48-hour cycle.",
                        "Payer-specific requirements may supersede general "
                        "documentation standards.",
                    ]
                )
                for _ in range(2000)
            ]
        )

        context = f"""DOCUMENTATION COMPLIANCE MANUAL
{"=" * 50}

SECTION 3.{i + 1}: DOCUMENTATION REQUIREMENTS

{item["rule"]}

Additional context: This requirement applies to all licensed practitioners within the organization.
Compliance is monitored through quarterly chart audits. Non-compliant documentation must be
corrected within 5 business days of notification.

{"~" * 50}
{noise_block}
{"~" * 50}

SECTION 7.{i + 1}: AUDIT CASE REVIEW

Case #{1000 + i}: {item["scenario"]}

The auditor must determine whether this case meets the documentation requirements specified
in Section 3.{i + 1} above.
"""  # noqa: E501

        tasks.append(
            {
                "id": f"policy_{i:03d}",
                "type": "policy",
                "query": (
                    f"Based on the documentation requirements in Section 3.{i + 1}, "
                    f"is Case #{1000 + i} in Section 7.{i + 1} compliant or "
                    "non-compliant? Answer with one word: compliant or non-compliant."
                ),
                "context": context,
                "expected_answer": item["answer"],
            }
        )
    return tasks


def make_contradiction_tasks(count: int = 10) -> list[dict[str, str]]:
    """
    Document with statements that contradict each other, separated by noise.
    Model must find and compare statements via sub-calls.
    """
    contradiction_pairs = [
        (
            "The project deadline is firmly set for March 15th with no extensions "
            "possible.",
            "The project timeline has been extended to April 30th to accommodate "
            "scope changes.",
        ),
        (
            "All employees must work on-site five days per week effective immediately.",
            "The hybrid work policy allows employees to work remotely up to three "
            "days per week.",
        ),
        (
            "The budget for Q4 marketing has been increased by 40% to $2.8 million.",
            "Due to cost-cutting measures, the Q4 marketing budget has been reduced "
            "to $1.2 million.",
        ),
        (
            "The new software system will be implemented company-wide by January.",
            "The software migration has been postponed indefinitely pending further "
            "evaluation.",
        ),
        (
            "Client satisfaction scores reached an all-time high of 94% this quarter.",
            "Customer complaints increased by 35% this quarter, indicating "
            "significant service issues.",
        ),
        (
            "The merger with Acme Corp was finalized last Tuesday.",
            "Negotiations with Acme Corp have been suspended due to regulatory "
            "concerns.",
        ),
        (
            "Our data center achieved 99.99% uptime this year.",
            "The three major outages this year resulted in cumulative downtime of 72 "
            "hours.",
        ),
        (
            "Employee retention improved to 95% this year.",
            "Staff turnover reached 28% this year, the highest in company history.",
        ),
        (
            "The new product launch exceeded sales targets by 200%.",
            "The product launch fell short of projections, achieving only 30% of "
            "target sales.",
        ),
        (
            "Revenue grew 45% year-over-year to $50 million.",
            "Annual revenue declined 12% to $31 million amid market headwinds.",
        ),
    ]

    tasks = []
    for i in range(count):
        pair = contradiction_pairs[i % len(contradiction_pairs)]
        noise = [
            random.choice(
                [
                    "The weekly standup meeting has been moved to Tuesdays at 10am.",
                    "Please ensure all travel requests are submitted two weeks in "
                    "advance.",
                    "The new ergonomic chairs will be distributed floor by floor "
                    "starting Monday.",
                    "Conference room B will be unavailable for the next two weeks due "
                    "to renovation.",
                    "The company picnic is scheduled for the first Saturday in August.",
                    "IT has updated the VPN client - please install version 4.2 by "
                    "Friday.",
                    "The employee handbook has been updated with the new PTO policy.",
                    "Parking lot resurfacing will take place over the holiday weekend.",
                ]
            )
            for _ in range(1500)
        ]

        lines = noise[:750] + [pair[0]] + noise[750:] + [pair[1]]
        context = "\n".join(lines)

        tasks.append(
            {
                "id": f"contradict_{i:03d}",
                "type": "contradiction",
                "query": (
                    "Find the two statements in this document that directly "
                    "contradict each other. State both statements and explain the "
                    "contradiction."
                ),
                "context": context,
                "expected_answer": pair[0][:40],  # partial match on first statement
            }
        )
    return tasks


def main() -> None:
    TASKS_DIR.mkdir(parents=True, exist_ok=True)

    sentiment = make_sentiment_tasks(count=15)
    policy = make_policy_tasks(count=10)
    contradiction = make_contradiction_tasks(count=10)

    with open(TASKS_DIR / "sentiment.json", "w") as f:
        json.dump(sentiment, f, indent=2)
    print(f"Created {len(sentiment)} sentiment analysis tasks")

    with open(TASKS_DIR / "policy.json", "w") as f:
        json.dump(policy, f, indent=2)
    print(f"Created {len(policy)} policy application tasks")

    with open(TASKS_DIR / "contradiction.json", "w") as f:
        json.dump(contradiction, f, indent=2)
    print(f"Created {len(contradiction)} contradiction detection tasks")

    total = len(sentiment) + len(policy) + len(contradiction)
    print(f"\nTotal: {total} reasoning tasks in {TASKS_DIR}/")
    print("\nThese tasks require llm_query() sub-calls to solve -")
    print("regex/pattern matching won't work.")


if __name__ == "__main__":
    main()
