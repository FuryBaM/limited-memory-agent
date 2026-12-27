"""Text is the only conversational input. Speech is downstream of attention."""
import re
from .dialogue35 import observe_text
from .dialogue38 import process_fragment
from .fragments_ru import parse, VERB, PRONOUNS
from .semantic import Meaning
from .working import Fragment
from .attention import implicit_subject


def chat39(core, bridge, adapter, sid, text, *, context=True):
    observation = observe_text(core, sid, text, bridge, structural_evidence=True)
    phrase = re.sub(r"^(?:а\s+ещ[её]|ещ[её]|также|и|а),?\s+", "", text.strip(), flags=re.I)
    fragment = parse(phrase)
    frame = core.memory.working.get(sid) if context else None
    query = re.fullmatch(rf"что (он|она|оно) ({VERB})[?]?", phrase.casefold())
    meaning = fragment.meaning
    if query or (meaning.roles and meaning.cue.casefold() in PRONOUNS):
        focus = implicit_subject(core.associative.semantic, sid, frame) if context else ""
        path = ("verb:" + query[2],) if query else meaning.roles
        fragment = Fragment(Meaning(cue=focus, roles=path) if focus else Meaning(), question=True)
    return process_fragment(core, observation, fragment, adapter, context=context, attentive=True)
