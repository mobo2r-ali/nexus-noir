
import re
from typing import ClassVar


class LearningDetector:
    """Detect potentially learnable information in user messages."""

    PATTERNS: ClassVar[dict[str, list[str]]] = {
        "preference": [
            r"\bI prefer\b",
            r"\bI like\b",
            r"\bI don't like\b",
            r"\bI dislike\b",
            r"ترجیح می(?:‌)?دهم",
            r"دوست دارم",
            r"علاقه دارم",
            r"خوشم می(?:‌)?آید",
            r"خوشم نمی(?:‌)?آید",
        ],
        "personal_fact": [
            r"\bI am\b",
            r"\bI'm\b",
            r"\bI work as\b",
            r"\bI live in\b",
            r"من هستم",
            r"من .* هستم",
            r"شغلم",
            r"کار می(?:‌)?کنم",
            r"زندگی می(?:‌)?کنم",
        ],
        "instruction": [
            r"\bfrom now on\b",
            r"\bfrom now\b",
            r"\balways\b",
            r"\bnever\b",
            r"از این به بعد",
            r"همیشه",
            r"هیچ‌وقت",
            r"دیگه .* نکن",
        ],
        "goal": [
            r"\bmy goal is\b",
            r"\bI want to learn\b",
            r"\bI aim to\b",
            r"هدفم",
            r"می(?:‌)?خواهم یاد بگیرم",
            r"قصد دارم",
            r"می(?:‌)?خواهم به .* برسم",
        ],
        "correction": [
            r"\bI meant\b",
            r"\bthat's incorrect\b",
            r"\bnot .+, but\b",
            r"منظورم .* بود",
            r"اشتباه گفتم",
            r"درستش .* است",
            r"نه، .* بلکه",
        ],
    }

    def __init__(self):
        self._compiled_patterns = {
            category: [
                re.compile(pattern, re.IGNORECASE)
                for pattern in patterns
            ]
            for category, patterns in self.PATTERNS.items()
        }

    def detect(self, message: str) -> dict:
        """
        Detect potentially learnable information.

        Returns:
            {
                "should_learn": bool,
                "categories": list[str],
                "matched_patterns": list[str]
            }
        """

        if not isinstance(message, str):
            raise TypeError("message must be a string.")

        message = message.strip()

        if not message:
            return {
                "should_learn": False,
                "categories": [],
                "matched_patterns": [],
            }

        categories = []
        matched_patterns = []

        for category, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                match = pattern.search(message)

                if match:
                    categories.append(category)
                    matched_patterns.append(match.group())
                    break

        return {
            "should_learn": bool(categories),
            "categories": categories,
            "matched_patterns": matched_patterns,
        }
