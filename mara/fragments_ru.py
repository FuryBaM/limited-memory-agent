"""A small grammar adapter. The memory layer resolves subjects and missing values."""
import re
from .meaning_ru import extract_meaning
from .semantic import Meaning
from .working import Fragment

WORD = r"[а-яё-]{1,30}"
VERB = r"[а-яё-]{1,22}(?:ет|ит|ёт)"
PRONOUNS = {"он", "она", "оно"}
STOP = {"да", "нет", "ладно", "хорошо", "спасибо", "привет", "потом", "понятно",
        "не", "пока", "завтра", "сегодня", "вчера", "стоп", "возможно", "дальше"}


def parse(text):
    raw = " ".join(text.split()).rstrip(".!")
    phrase = raw.casefold()
    q = phrase.rstrip("?")
    if m := re.fullmatch(rf"у меня есть ({WORD})", phrase):
        return Fragment(introduction=m[1])
    if m := re.fullmatch(rf"как зовут (?:мою|моего|моё|мое) ({WORD})", q):
        noun = re.sub("у$", "а", m[1])
        return Fragment(Meaning(cue=noun, roles=("name",)))
    if m := re.fullmatch(rf"что ({VERB}) (?:(мой|моя|моё|мое) )?({WORD})", q):
        path = ("name",) if m[2] else ()
        return Fragment(Meaning(cue=m[3] if path else m[3].capitalize(),
                                roles=path + ("verb:" + m[1],)))
    parsed = extract_meaning(text)
    if parsed.roles or parsed.observations:
        if len(parsed.observations) == 1:
            role, cue, value = parsed.observations[0]
            if cue.casefold() in PRONOUNS:
                return Fragment(Meaning(revision=parsed.revision), relative=(role, value))
        return Fragment(parsed)
    if "?" in text or STOP.intersection(phrase.split()):
        return Fragment(question="?" in text)
    if m := re.fullmatch(rf"(теперь )?({WORD}) ({VERB}) ({WORD})", phrase):
        subject, verb, value = m[2], m[3], m[4]
        if verb in {"живет", "живёт", "хранит", "держит"}:
            return Fragment()
        role = "verb:" + verb
        if subject in PRONOUNS:
            return Fragment(Meaning(revision=bool(m[1])), relative=(role, value))
        if raw.split()[int(bool(m[1]))].istitle():
            return Fragment(Meaning(((role, subject.capitalize(), value),), revision=bool(m[1])))
    if re.fullmatch(WORD, phrase) and phrase not in PRONOUNS:
        return Fragment(short=raw)
    return Fragment()
