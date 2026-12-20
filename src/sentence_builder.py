"""
Sentence construction, lightweight grammar formatting, and gesture history manager for SignBridge.

Manages:
  - Raw recognized gesture token buffer (`_words`)
  - Rule-based phrase/grammar conversion across Static and Dynamic ISL signs
    (e.g., ["Hi", "How", "You"] -> "Hi, how are you?",
           ["Hi", "What", "You", "Name"] -> "Hi, what is your name?")
  - Manual text edits from the GUI message box
  - Recent gesture recognition history
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class HistoryEntry:
    """Single accepted gesture event logged for display in recent history."""

    timestamp: str
    word: str
    confidence: float
    stability: float
    reliability: float


GREETINGS = {"hi", "hello"}

# Longest-match phrase rules mapping lowercase gesture sequences -> natural English clauses.
# Covers both static signs and dynamic ISL words within the supported vocabulary.
PHRASE_RULES: Dict[Tuple[str, ...], str] = {
    ("what", "you", "name"): "What is your name?",
    ("what", "name"): "What is your name?",
    ("you", "name"): "Your name",
    ("how", "you"): "How are you?",
    ("you", "ok"): "Are you okay?",
    ("what", "you", "eat"): "What do you want to eat?",
    ("what", "you", "drink"): "What do you want to drink?",
    ("you", "drink", "milk"): "Did you drink milk?",
    ("you", "eat"): "Did you eat?",
    ("you", "drink"): "Did you drink?",
    ("more", "milk"): "More milk, please.",
    ("drink", "milk"): "Drink milk.",
    ("eat", "more"): "Eat more.",
    ("more", "eat"): "I want to eat more.",
    ("drink", "more"): "Drink more.",
    ("you", "good job"): "You did a good job!",
    ("good job", "you"): "Good job to you!",
    ("you", "rock"): "You rock!",
    ("you", "luck"): "Good luck to you!",
    ("peace", "you"): "Peace to you!",
    ("you", "looser"): "You loser.",
    ("ok", "good job"): "Okay, good job!",
    ("ok",): "Okay.",
    ("luck",): "Good luck!",
    ("good job",): "Good job!",
    ("dislike",): "I dislike this.",
}


def _lowercase_clause_start(text: str) -> str:
    """Lowercase the first letter of a clause following a comma unless it is 'I'."""
    if not text:
        return text
    if text == "I" or text.startswith("I "):
        return text
    return text[0].lower() + text[1:]


class SentenceBuilder:
    """Maintains signed word tokens, optional natural sentence formatting, and history."""

    def __init__(self, max_history: int = 20, smart_grammar: bool = True) -> None:
        self._words: List[str] = []
        self._manual_text: Optional[str] = None
        self._history: Deque[HistoryEntry] = deque(maxlen=max_history)
        self.smart_grammar = smart_grammar

    @property
    def words(self) -> List[str]:
        return list(self._words)

    @staticmethod
    def format_words(words: List[str], smart_grammar: bool = True) -> str:
        """Convert a list of signed gesture tokens into a readable sentence."""
        if not words:
            return ""
        if not smart_grammar:
            return " ".join(words)

        lowered = [w.strip().lower() for w in words]
        clauses: List[Tuple[str, bool]] = []  # (text, is_greeting)
        max_len = max(len(k) for k in PHRASE_RULES)
        i = 0

        while i < len(lowered):
            # Handle leading greeting ("Hi" / "Hello") cleanly before subsequent clauses
            if lowered[i] in GREETINGS and i + 1 < len(lowered):
                greet = lowered[i].capitalize()
                clauses.append((greet, True))
                i += 1
                continue

            matched = False
            for span in range(min(max_len, len(lowered) - i), 0, -1):
                key = tuple(lowered[i : i + span])
                if key in PHRASE_RULES:
                    clauses.append((PHRASE_RULES[key], False))
                    i += span
                    matched = True
                    break

            if not matched:
                token = words[i].strip()
                if not clauses or clauses[-1][0].endswith(("?", "!", ".")):
                    token = token[0].upper() + token[1:] if len(token) > 1 else token.upper()
                else:
                    token = token.lower()
                clauses.append((token, False))
                i += 1

        # Assemble clauses with proper punctuation and capitalization
        result = ""
        for idx, (clause, is_greeting) in enumerate(clauses):
            if idx == 0:
                result = f"{clause}," if is_greeting else clause
                continue

            prev_text, prev_is_greeting = clauses[idx - 1]
            if prev_is_greeting:
                next_part = _lowercase_clause_start(clause)
                result += f" {next_part}" if not is_greeting else f" {clause},"
            elif prev_text.endswith(("?", "!", ".")):
                cap = clause[0].upper() + clause[1:] if len(clause) > 1 else clause.upper()
                result += f" {cap}," if is_greeting else f" {cap}"
            else:
                result += f" {_lowercase_clause_start(clause)}"

        return result

    def get_sentence(self) -> str:
        """Return the current formatted sentence (or manually edited text if modified)."""
        if self._manual_text is not None:
            return self._manual_text
        return self.format_words(self._words, smart_grammar=self.smart_grammar)

    def set_text(self, text: str) -> None:
        """Synchronize state when the user manually edits the message box."""
        cleaned = text.strip()
        self._manual_text = text.rstrip("\n") if cleaned else None
        if not cleaned:
            self._words = []

    def add_word(
        self,
        word: str,
        *,
        allow_consecutive_duplicate: bool = False,
        confidence: float = 1.0,
        stability: float = 1.0,
        reliability: float = 100.0,
    ) -> bool:
        """
        Append a recognized word to the sentence.
        Returns True if the word was added, False if ignored (empty or duplicate).
        """
        cleaned = word.strip()
        if not cleaned or cleaned.lower() in {"no hand", "unknown", "uncertain sign"} or "(low conf.)" in cleaned.lower():
            return False

        if not allow_consecutive_duplicate and self._words and self._words[-1].lower() == cleaned.lower():
            return False

        self._words.append(cleaned)
        if self._manual_text is not None:
            self._manual_text = f"{self._manual_text.rstrip()} {cleaned}".strip()

        self._history.appendleft(
            HistoryEntry(
                timestamp=datetime.now().strftime("%H:%M:%S"),
                word=cleaned,
                confidence=confidence,
                stability=stability,
                reliability=reliability,
            )
        )
        return True

    def remove_last_word(self) -> Optional[str]:
        """Remove and return the last word, or None if the sentence is empty."""
        if self._manual_text is not None:
            parts = self._manual_text.strip().split()
            if not parts:
                self._manual_text = None
                return None
            removed = parts.pop()
            self._manual_text = " ".join(parts) if parts else None
            if self._words:
                self._words.pop()
            return removed

        if not self._words:
            return None
        return self._words.pop()

    def clear(self) -> None:
        """Clear all words and manual text in the current sentence."""
        self._words.clear()
        self._manual_text = None

    def get_history(self) -> List[HistoryEntry]:
        """Return recent gesture history entries (newest first)."""
        return list(self._history)

    def clear_history(self) -> None:
        """Clear recorded gesture history."""
        self._history.clear()
