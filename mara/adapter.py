"""Input contract, structural parser and compatibility stub for V11 clients."""
import re
from typing import Any, Protocol

from .legacy_input import LegacyStructuralInputAdapter
from .structure import StructuralInputAdapter

__all__ = ["InputAdapter", "LegacyStructuralInputAdapter", "StructuralInputAdapter", "StubTextAdapter"]


class InputAdapter(Protocol):
    def extract(self, text: str) -> dict[str, Any]: ...


class StubTextAdapter:
    __slots__ = ()

    def extract(self, text: str) -> dict[str, Any]:
        phrase = ' '.join(re.findall(r'[а-я]+', text.lower().replace('ё', 'е')))
        features = {}
        if '?' in text or re.search(r'\b(норма|привет|помоги|помочь|подскажи|расскажи|объясни|давай|обсудим|можно|можешь|прошу|запрос)\b', phrase):
            features['intent'] = 'request'
        if re.search(r'\b(пожалуйста|спасибо|благодарю|будьте добры|будь добра)\b', phrase):
            features['tone'] = 'respectful'
        if re.search(r'\b(долг|должен|должна|обязан[аы]?|манипуляция)\b', phrase):
            features['pressure'] = 'debt'
        if re.search(r'\b(вина|виноват[аы]?|стыдно|из за тебя)\b', phrase):
            features['pressure'] = 'guilt'
        if re.search(r'\b(заставлю|приказываю|нет выбора|без обсуждений|немедленно|принуждаю)\b', phrase):
            features['coercion'] = True
        if re.search(r'\b(противореч\w*|наоборот|да и нет|сначала да потом нет)\b', phrase):
            features['contradiction'] = True
        return features
