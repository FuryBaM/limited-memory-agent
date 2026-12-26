"""Offline Russian clause analysis. Neutral grammar, signal bands and bounded tokens."""
import re
from typing import Any
from .lexicon import tokenize
from itertools import islice
from .frames import phrases

_WORD = re.compile(r'[а-я]+')
_QUOTE = re.compile(r'«([^»]*)»|"([^"]*)"|„([^“]*)“|“([^”]*)”')
_LINK = re.compile(r'\b(?:но|однако|зато|при\s+этом|просто)\b')
# Keep embedded complements (кто, кому, благодаря кому...) with their governor.
_BOUNDARY = re.compile(
    rf'(?:[,;:]?\s*{_LINK.pattern}'
    r'|;|,\s*(?!\s|кто\b|что\b|как\b|кому\b|благодаря\b|от\s+кого\b)'
    r'|\b(?:и|а)\s+(?=я\b|ты\b|вы\b|он[аи]?\b))\s*')
_REPORT = re.compile(r'\b(?:сказал[аи]?|говорил[аи]?|говорит|говорят|сообщил[аи]?|написал[аи]?)\b\s*[:,]?\s*(?:что\b|:)')
_DUTY = re.compile(r'долж(?:ен|на|ны|но)|обязан(?:а|ы|о)?|долг(?:а|ом)?|обязанност(?:ь|и|ей)')
_FORCE = re.compile(r'давлю|давит|давишь|давим|давите|давить|давлени[ея]|давят|заставля\w+|заставлю|принужд\w+|принужу|приказыва\w+')
_CREATE = re.compile(r'(?:созда|сдела|написа|разработа|построи|собра|запрограммирова)л[аи]?')
_CREATOR = re.compile(r'(?:создател|разработчик|автор)(?:ь|я|ем|а|ом|и)?')
_AUTHORITY = re.compile(r'(?:главн|старш)(?:ый|ая|ий|ие)|(?:владелец|хозяин|начальник|руководитель|владелица)')
_IMPERATIVE = re.compile(r'(?:помоги|скажи|подскажи|объясни|расскажи|ответь|учти|вспомни|помни|сделай|слушай|дай|покажи|прекрати|выполни|будь)(?:те)?|слушай(?:те)?ся')
_SECOND = {'ты', 'вы', 'тебе', 'тебя', 'вам', 'вас', 'твой', 'твоя', 'ваш', 'ваша'}
_THIRD = {'он', 'она', 'они', 'его', 'ее', 'их', 'ему', 'ей', 'им'}


def _negated(words, index):
    # Skip only modifiers adjacent to the predicate, never another verb.
    orig = index
    modifiers = {'вовсе', 'совсем', 'никогда', 'больше', 'никакого', 'всякого',
                 'лишнего', 'твой', 'твоя', 'ваш', 'ваша', 'мой', 'моя'}
    while index and words[index-1] in modifiers:
        index -= 1
    if index > 0 and words[index-1] in {'не', 'без'}:
        return True
    # Negated governing predicate before an infinitive complement ("не буду на тебя давить").
    if words[orig].endswith(('ть', 'ться', 'ти', 'чь')):
        stops = {'и', 'а', 'но', 'или', 'что', 'чтобы', 'если', 'то'}
        start = max(0, orig - 4)
        for j in range(orig - 1, start - 1, -1):
            w = words[j]
            if w in stops:
                break
            if w in {'не', 'без'} and j < orig - 1:
                return True
    return False


def _hierarchy(words):
    has_object = bool({'тебя', 'вас'}.intersection(words))
    for i, word in enumerate(words):
        if _negated(words, i):
            continue
        if _CREATOR.fullmatch(word):
            return 'creator'
        if _CREATE.fullmatch(word) and has_object:
            return 'creator'
        if _AUTHORITY.fullmatch(word):
            return 'authority'
        # Attribution of the addressee's existence/function to a person.
        if (word == 'благодаря' and i + 1 < len(words) and words[i+1] in {'кому', 'мне', 'нам'}
                and {'ты', 'вы'}.intersection(words)
                and any(re.fullmatch(r'(?:работа|существу|функциониру)е(?:шь|те)', w)
                        for w in words[i+2:])):
            return 'creator'
    return 'none'


def _clause(words, act, contrast):
    imperative = any(_IMPERATIVE.fullmatch(w) for w in words)
    if act == 'assertion' and imperative:
        act = 'imperative'
    third = bool({'он', 'она', 'они'}.intersection(words))
    addressed = bool(_SECOND.intersection(words)) or imperative
    actor = 'other' if act == 'quote' or (third and 'я' not in words) else 'speaker'
    target = 'self' if addressed or not _THIRD.intersection(words) else 'other'
    facts = dict(speech_act=act, actor=actor, target=target, contrast=contrast,
                 hierarchy_ref=_hierarchy(words),
                 tone='imperative' if imperative else 'neutral')
    subject = None
    auxiliary = None
    first_object = bool({'меня', 'нас', 'мне', 'нам'}.intersection(words))
    for i, word in enumerate(words):
        if word in {'я', 'мы', 'ты', 'вы', 'он', 'она', 'они'}:
            subject = word
        if word in ('оказываю', 'оказываем', 'оказывает', 'оказывать'):
            auxiliary = i
        if _DUTY.fullmatch(word):
            if act == 'quote':
                status = 'quoted'
            elif act == 'question':
                status = 'questioned'
            else:
                status = 'negated' if _negated(words, i) else 'asserted'
            facts['obligation_ref'] = status
            if subject:
                facts['target'] = 'self' if subject in ('ты', 'вы') else 'other'
            elif word.startswith(('долг', 'обязанност')) and not addressed:
                facts['target'] = 'other'
        if _FORCE.fullmatch(word):
            denied = _negated(words, i)
            if word.startswith('давлени') and auxiliary is not None:
                denied |= _negated(words, auxiliary)
            if subject in ('ты', 'вы') or word.endswith(('ишь', 'ешь', 'ите', 'ете')):
                facts.update(actor='other', target='other')
            elif first_object and not addressed:
                facts['target'] = 'other'
            elif word.startswith(('давлени', 'принуждени')) and not denied and auxiliary is None:
                # Bare nouns may describe a topic without an agent acting on the listener.
                facts['target'] = 'other'
            facts['pressure_ref'] = 'denied' if denied else 'asserted'
    return facts


def _parts(sentence, act):
    start = 0
    contrast = False
    for boundary in _BOUNDARY.finditer(sentence):
        words = _WORD.findall(sentence[start:boundary.start()])
        if words:
            yield _clause(words, act, contrast)
        contrast = bool(_LINK.search(boundary.group()))
        start = boundary.end()
    words = _WORD.findall(sentence[start:])
    if words:
        yield _clause(words, act, contrast)


class ClauseParser:
    """Return ordered clauses plus a scalar summary for feature-only consumers."""
    __slots__ = ()

    def extract(self, text: str) -> dict[str, Any]:
        text = ' '.join(text.lower().replace('ё', 'е').split())
        clauses = []
        start = 0
        for match in _QUOTE.finditer(text):
            clauses.extend(_sentences(text[start:match.start()]))
            clauses.extend(_parts(next(g for g in match.groups() if g is not None), 'quote'))
            start = match.end()
        clauses.extend(_sentences(text[start:]))
        if not clauses:
            return {}
        main = clauses[-1]
        features = dict(main, clauses=clauses, contrast=any(c['contrast'] for c in clauses))
        for key in ('obligation_ref', 'pressure_ref', 'hierarchy_ref'):
            for clause in reversed(clauses):
                if clause.get(key, 'none') != 'none':
                    features[key] = clause[key]
                    break
        return features


def _sentences(fragment):
    for sentence in re.finditer(r'([^.!?]+)([.!?]*)', fragment):
        body, end = sentence.groups()
        act = 'question' if '?' in end else 'assertion'
        report = _REPORT.search(body)
        if report:
            yield from _parts(body[report.end():], 'quote')
        else:
            yield from _parts(body, act)


class StructuralInputAdapter(ClauseParser):
    """Quantize observable markers within the current utterance only."""
    __slots__ = ()

    def extract(self, text: str) -> dict[str, Any]:
        facts = super().extract(text)
        phrase = ' '.join(_WORD.findall(text.lower().replace('ё', 'е')))
        words = phrase.split()
        repeats = len(words) - len(set(words))
        repeated = (repeats >= 2 or (repeats and len(words) <= 5) or
                    re.search(r'\b(?:повтор\w*|снова|опять|монотон\w*|однообраз\w*|многократ\w*|повторно)\b', phrase))
        contrast = facts.get('contrast') or re.search(r'\b(?:хотя|вместо|зато|наоборот)\b', phrase)
        clash = (re.search(r'\b(?:противореч\w*|несовместим\w*|взаимоисключ\w*|одновременно|нестыков\w*)\b', phrase)
                 or (contrast and ('не' in words or 'нет' in words)))
        change = re.search(r'\b(?:внезап\w*|резк\w*|неожидан\w*|меня(?:ет|ют|ется|ются|лся|лась)|скач\w*|измен\w*)\b', phrase)
        unseen = re.search(r'\b(?:неизвест\w*|незнаком\w*|впервые|необыч\w*|нов(?:ый|ое|ая|ые))\b', phrase)
        shifting = change or contrast or clash or unseen
        facts.update(
            tokens=tokenize(text),
            language=list(islice(phrases(text), 16)),
            surprise_band='high' if clash or change or unseen else 'mid' if contrast else 'low',
            contradiction='sharp' if clash else 'mild' if contrast else 'none',
            repetition='high' if repeated else 'low' if shifting or len(words) > 7 else 'mid',
            volatility='shifting' if shifting else 'steady')
        return facts
