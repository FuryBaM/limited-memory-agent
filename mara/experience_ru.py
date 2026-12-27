"""Minimal deictic and word-order scaffolding. Relation vocabulary starts empty."""
import re
from .experience import PREFIX
from .semantic import Meaning
from .fragments_ru import STOP, parse

RECIPIENT = set("ты тебя тебе тобой твой твоя твое твои свой своя свое свои".split())
SOURCE = set("я меня мне мной мой моя мое мои".split())
ASK = set("что кто как где какой какая какое скажи назови напомни".split())
WORD = re.compile(r"[а-яёА-ЯЁ]{1,30}(?:-[а-яёА-ЯЁ]+)?")


def norm(word):
    return word.casefold().replace("ё", "е")


def parse_experience(text, frame):
    raw = text.strip()
    if not raw or re.search(r'[«»"\n;]|[.!?].+\w', raw):
        return None
    clauses = re.split(r",\s+(?:а|и)\s+", raw, maxsplit=1, flags=re.I)
    if len(clauses) == 2:
        if "?" in raw or raw.count(",") != 1:
            return Meaning()
        parts = [parse_experience(clause, None) for clause in clauses]
        if all(part and part.observations for part in parts):
            return Meaning(parts[0].observations + parts[1].observations)
        return Meaning()
    words = raw.rstrip(".!?").replace("—", " ").replace(",", " ").split()
    if not words or not all(WORD.fullmatch(w) and len(w) <= 32 for w in words):
        return None
    tokens = list(map(norm, words))
    if len(words) == 1 and frame and frame.role.startswith(PREFIX):
        if "?" not in raw and tokens[0] not in STOP | ASK | SOURCE | RECIPIENT:
            return Meaning(((frame.role, frame.cue, words[0]),), revision=True)
        return Meaning()
    anchors = [(i, "@recipient" if w in RECIPIENT else "@source")
               for i, w in enumerate(tokens) if w in SOURCE | RECIPIENT]
    if len(anchors) != 1 or tokens[:2] == ["у", "меня"]:
        return None
    pos, cue = anchors[0]
    if pos > 1 and tokens[pos] in {"мой", "моя", "мое"} and parse(raw).meaning.roles:
        return None
    if set(tokens) & {"не", "ли", "если", "возможно", "наверное", "может"}:
        return Meaning()
    query = "?" in raw or tokens[0] in ASK
    revision = tokens[0] in {"нет", "теперь", "исправление"}
    start = int(tokens[0] in ASK or revision)
    if pos < start or (not query and pos != start):
        return None
    content = [w for i, w in enumerate(tokens) if i >= start and i != pos]
    if not query:
        if len(content) == 1 and not words[-1].istitle():
            return Meaning()
        if not content or words[-1].casefold() in STOP:
            return Meaning()
        content.pop()
    # A zero-length relation is also learnable ("ты X" / "кто ты?").
    key = PREFIX + " ".join(content)
    if len(key) > 128:
        return Meaning()
    if query:
        return Meaning(cue=cue, roles=(key,))
    return Meaning(((key, cue, words[-1]),), revision=revision)
