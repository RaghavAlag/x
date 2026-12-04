# Program 04: Candidate Elimination Algorithm
"""Find specific and general hypothesis boundaries from labeled examples."""

from typing import Sequence


WILDCARD = "?"
BOTTOM = "<bottom>"
Hypothesis = tuple[str, ...]


def covers(hypothesis: Hypothesis, example: Sequence[str]) -> bool:
    """Return whether a hypothesis accepts an example."""
    return all(
        value == WILDCARD or (value != BOTTOM and value == example[index])
        for index, value in enumerate(hypothesis)
    )


def more_general_or_equal(general: Hypothesis, specific: Hypothesis) -> bool:
    """Return whether *general* is at least as general as *specific*."""
    return all(
        general_value == WILDCARD
        or specific_value == BOTTOM
        or general_value == specific_value
        for general_value, specific_value in zip(general, specific)
    )


def _most_specific(hypotheses: set[Hypothesis]) -> set[Hypothesis]:
    return {
        hypothesis
        for hypothesis in hypotheses
        if not any(
            hypothesis != other and more_general_or_equal(hypothesis, other)
            for other in hypotheses
        )
    }


def _most_general(hypotheses: set[Hypothesis]) -> set[Hypothesis]:
    return {
        hypothesis
        for hypothesis in hypotheses
        if not any(
            hypothesis != other and more_general_or_equal(other, hypothesis)
            for other in hypotheses
        )
    }


def candidate_elimination(
    examples: Sequence[Sequence[str]], labels: Sequence[bool]
) -> tuple[list[Hypothesis], list[Hypothesis]]:
    """Return the specific and general boundaries for boolean labeled examples.

    Each feature domain is inferred from all supplied examples. Labels must be
    ``True`` for positive examples and ``False`` for negative examples.
    """
    if not examples:
        raise ValueError("At least one training example is required.")
    if len(examples) != len(labels):
        raise ValueError("Each example must have exactly one label.")
    if any(not isinstance(label, bool) for label in labels):
        raise TypeError("Labels must be booleans.")

    feature_count = len(examples[0])
    if feature_count == 0 or any(len(example) != feature_count for example in examples):
        raise ValueError("Examples must have the same non-zero number of features.")

    domains = [
        {example[index] for example in examples}
        for index in range(feature_count)
    ]
    specific = {(BOTTOM,) * feature_count}
    general = {(WILDCARD,) * feature_count}

    for example_values, is_positive in zip(examples, labels):
        example = tuple(example_values)
        if is_positive:
            general = {hypothesis for hypothesis in general if covers(hypothesis, example)}
            updated_specific = set()
            for hypothesis in specific:
                if covers(hypothesis, example):
                    updated_specific.add(hypothesis)
                    continue
                generalized = tuple(
                    example[index]
                    if value == BOTTOM
                    else WILDCARD
                    if value != example[index]
                    else value
                    for index, value in enumerate(hypothesis)
                )
                if any(
                    more_general_or_equal(boundary, generalized)
                    for boundary in general
                ):
                    updated_specific.add(generalized)
            specific = _most_specific(updated_specific)
        else:
            specific = {
                hypothesis
                for hypothesis in specific
                if not covers(hypothesis, example)
            }
            updated_general = set()
            for hypothesis in general:
                if not covers(hypothesis, example):
                    updated_general.add(hypothesis)
                    continue
                for index, value in enumerate(hypothesis):
                    if value != WILDCARD:
                        continue
                    for domain_value in domains[index]:
                        if domain_value == example[index]:
                            continue
                        specialized = list(hypothesis)
                        specialized[index] = domain_value
                        candidate = tuple(specialized)
                        if any(
                            more_general_or_equal(candidate, boundary)
                            for boundary in specific
                        ):
                            updated_general.add(candidate)
            general = _most_general(updated_general)

        specific = {
            hypothesis
            for hypothesis in specific
            if any(
                more_general_or_equal(boundary, hypothesis)
                for boundary in general
            )
        }
        general = {
            hypothesis
            for hypothesis in general
            if any(
                more_general_or_equal(hypothesis, boundary)
                for boundary in specific
            )
        }

    return sorted(specific), sorted(general)


def main() -> None:
    examples = [
        ("Sunny", "Warm", "Normal", "Strong", "Warm", "Same"),
        ("Sunny", "Warm", "High", "Strong", "Warm", "Same"),
        ("Rainy", "Cold", "High", "Strong", "Warm", "Change"),
        ("Sunny", "Warm", "High", "Strong", "Cool", "Change"),
    ]
    labels = [True, True, False, True]
    specific, general = candidate_elimination(examples, labels)
    print("Specific boundary (S):", specific)
    print("General boundary (G):", general)


if __name__ == "__main__":
    main()
