"""V42 public text entry. No reward or answer labels on the input."""
from dataclasses import dataclass
from .dialogue41 import Core41, Turn, chat41
from .sequence import SequenceField


@dataclass(frozen=True)
class Observation(Turn):
    surprise: float | None
    forecast: str
    source: str


class Core42(Core41):
    def hear(self, text, sid="A"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected a non-empty utterance")
        sequence = SequenceField(self, sid, text)
        turn = chat41(self, sid, text, sequence=sequence)
        return Observation(turn.text, turn.allowed, turn.activation, turn.weight, turn.delta,
                           sequence.surprise, sequence.forecast if turn.allowed else "",
                           sequence.sources.get(turn.text, "memory" if turn.text else ""))
