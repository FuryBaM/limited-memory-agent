"""Deterministic comparison and end-to-end CPU timing, run after build_libmara.py."""

from pathlib import Path
from dataclasses import asdict
import json
from statistics import median
from time import perf_counter
from tempfile import TemporaryDirectory

from eval_v19 import messages
from eval_v20 import ask
from eval_v21 import paired
from eval_v22 import replay
from mara import BrainScale, SocialCore, scale_brain, respond
from mara.adapter import StructuralInputAdapter
from mara.snapshot import pack, encode

ROOT = Path(__file__).parent
SCALE = BrainScale(4096, 2000, 512, 256, 2048)


def fixture(v):
    if v == 17:
        return ROOT / "v19/learned-42.json"
    if v == 20:
        return ROOT / "v21/A.json"
    return ROOT / f"v23/fixtures/v{v}.json"


def profiles(backend):
    results = {}
    with TemporaryDirectory() as folder:
        for name in "AB":
            c = SocialCore.load(ROOT / f"v21/{name}.json", backend=backend)
            old = dict(c.self_regulation.slots)
            scale_brain(c, SCALE)
            path = Path(folder) / "large.safetensors"
            c.save(path)
            new = SocialCore.load(path, backend=backend)
            assert old == new.self_regulation.slots
            for model in (c, new):
                model.field.energy = 0.5
                ask(model, "Сверим показания", "new")
            assert c.field.last_action == new.field.last_action
            results[name] = dict(action=new.field.last_action, controls=asdict(new.last_controls))
    return results


def run(backend):
    c, rows = replay("technical", backend)
    twin, other = replay("casual", backend)
    assert all(a[:5] == b[:5] for a, b in zip(rows, other, strict=True))
    pair, counts = paired(backend)
    return dict(
        rows=rows,
        other=other,
        profiles=profiles(backend),
        paired=counts,
        pair_energy=pair.energy,
        final_energy=c.energy,
    )


def benchmark(backend):
    c = SocialCore.load(fixture(22), backend=backend)
    adapter = StructuralInputAdapter()
    turns = list(messages())
    start = perf_counter()
    for i in range(1000):
        sid, line = turns[i % len(turns)]
        respond(c, dict(speaker_id=sid, features=adapter.extract(line)))
    return perf_counter() - start, encode(pack(c))


if __name__ == "__main__":
    py, cpp = run("py"), run("cpp")
    assert py == cpp
    times = {"py": [], "cpp": []}
    for i in range(3):
        states = []
        for backend in ("cpp", "py") if i % 2 else ("py", "cpp"):
            elapsed, state = benchmark(backend)
            times[backend].append(round(elapsed, 6))
            states.append(state)
        assert states[0] == states[1]
    print(
        json.dumps(
            dict(
                results=cpp,
                scale=asdict(SCALE),
                seconds=times,
                median={k: median(v) for k, v in times.items()},
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
