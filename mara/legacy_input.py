"""Lexical input adapter for the V15 API only."""
import re
from .structure import ClauseParser

_TOPICS = {
    'anomalies': re.compile(r'\b(?:аномал|ошиб|сбо[йяеивю]|противореч|несоответств|нестыков|нарушени|расхожд|неполад|баг\b)'),
    'structure': re.compile(r'\b(?:структур|поряд[ок]|упорядоч|систематиз|организу|(?:от|рас)?сортир|разлож|стабилиз|схем|классифиц)'),
    'novelty': re.compile(r'\b(?:неизвестн|неизведан|незнаком|новиз|нов(?:ый|ая|ое|ые|ого|ую|ых|ым|ом)\b|исслед|развед|изуч|открыти|загадоч)'),
    'noise': re.compile(r'\b(?:болт[ао]|поболта|пустяк|сует|шум|флуд|треп|ни о чем\b|бла\b|ля ля\b)'),
}


def topic(text):
    return next((name for name, pattern in _TOPICS.items() if pattern.search(text)), 'general')


def parenthetical(text):
    # Compatibility approximation for an imperative with a detached modifier.
    return bool(re.fullmatch(r'\s*\w+,\s*\w+[.!?]*\s*', text))


class LegacyStructuralInputAdapter(ClauseParser):
    __slots__ = ()

    def extract(self, text):
        result = super().extract(text)
        if result:
            first = result['clauses'][0]
            if parenthetical(text) and first['speech_act'] == 'imperative':
                result['speech_act'] = 'imperative'
                result['tone'] = first['tone'] = 'respectful'
            result['domain'] = topic(' '.join(text.lower().replace('ё', 'е').split()))
        return result
