"""Small Russian adapter for V35 experiments. Outputs roles, never rewards."""
import re
from .semantic import Meaning

WORD = r"[а-яё-]{1,32}"
OBJECT = rf"{WORD}(?: {WORD}){{0,2}}"


def object_key(phrase):
    words = phrase.split()
    if len(words) > 1:
        words[0] = re.sub(r"(ий|ый|ой|ого|его|ую|ая|ое)$", "", words[0])
    words[-1] = re.sub(r"(?<=[бвгджзклмнпрстфхцчшщ])[ау]$", "", words[-1])
    return " ".join(words)


def city_name(word):
    # Conservative morphology for the experiment. Unknown endings stay as heard.
    if word.endswith(("ске", "граде", "городе", "ове", "бурге")):
        word = word[:-1]
    elif word.endswith(("ле", "ве", "ге", "ре")):
        word = word[:-1] + "а"
    return word.capitalize()


def extract_meaning(text):
    original = " ".join(text.split())
    text = original.casefold().replace("ё", "е")
    if "?" in text or text.startswith(("кто ", "где ", "в каком городе ", "у кого ")):
        text = text.rstrip("?.!")
        prefix = r"(?:где|в каком городе) (?:живет|проживает)"
        for pattern, path in (
            (rf"{prefix} (?:хранитель|владелец) ({OBJECT})", ("holder", "city")),
            (rf"{prefix} ({WORD})", ("city",)),
            (rf"(?:кто (?:хранит|держит)|у кого(?: находится)?) ({OBJECT})", ("holder",)),
        ):
            match = re.fullmatch(pattern, text)
            if match:
                key = match[1].capitalize() if path[0] == "city" else object_key(match[1])
                return Meaning(cue=key, roles=path)
        return Meaning()
    revision = bool(re.search(r"\b(?:теперь|изменение|исправление|отныне)\b", text))
    facts = []
    for raw in re.split(r"[.!;]", original):
        phrase = raw.casefold().replace("ё", "е")
        phrase = re.sub(r"^(?:теперь|отныне|исправление|изменение)[:,]? ", "", phrase.strip())
        if set(phrase.split()) & {"не", "ли", "если", "возможно", "может", "наверное"}:
            continue
        match = re.fullmatch(rf"({WORD}) (?:живет|проживает) в ({WORD})", phrase)
        if match:
            facts.append(("city", match[1].capitalize(), city_name(match[2])))
            continue
        match = re.fullmatch(rf"({OBJECT}) (?:хранит|держит) ({OBJECT})", phrase)
        if match:
            obj, person = match.groups()
            # For two single nouns, use the spelling of the final proper name.
            if " " not in obj and (" " in person or raw.strip().split()[-1][0].islower()):
                obj, person = person, obj
            if " " not in person:
                facts.append(("holder", object_key(obj), person.capitalize()))
    return Meaning(tuple(facts), revision=revision)
