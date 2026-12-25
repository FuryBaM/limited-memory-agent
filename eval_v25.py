"""V25 evaluation and benchmark script. Run after build_libmara.py."""
import json
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from eval_v19 import messages
from eval_v20 import ask
from eval_v23 import fixture
from mara import Backend, BrainScale, SocialCore, respond, scale_brain
from mara.adapter import StructuralInputAdapter
from mara.frames import MAX_SLOTS
from mara.snapshot import encode, pack

ROOT = Path(__file__).resolve().parent


def benchmark_score(backend_name, n=1000, n_frames=512, n_toks=16, d_slot=64, slots=1):
    b = Backend(backend_name)
    protos = b.tensor((n_frames, MAX_SLOTS, d_slot), dtype="F32")
    obs = b.tensor((n_frames, MAX_SLOTS), dtype="I32")
    tightness = b.tensor((n_frames, MAX_SLOTS), dtype="F32")
    tok_vecs = b.tensor((n_toks, d_slot), dtype="F32")
    for f in range(n_frames):
        obs.data[f * MAX_SLOTS] = 5 + (f % 10)
        obs.data[f * MAX_SLOTS + 1] = 3 + (f % 7)
        tightness.data[f * MAX_SLOTS] = 0.25 + 0.05 * (f % 10)
        tightness.data[f * MAX_SLOTS + 1] = 0.20 + 0.04 * (f % 10)
        base = f * MAX_SLOTS * d_slot
        protos.data[base : base + d_slot] = b.token_project_form(f"frame{f}", d_slot, 42).data[:]
        protos.data[base + d_slot : base + 2 * d_slot] = b.token_project_form(f"slot{f}", d_slot, 42).data[:]
    for t in range(n_toks):
        tok_vecs.data[t * d_slot : (t + 1) * d_slot] = b.token_project_form(f"token{t}", d_slot, 42).data[:]
    frame_ids = list(range(n_frames))
    # Warm up once
    b.broca_slot_score(protos, obs, tightness, frame_ids, tok_vecs, slots=slots)
    start = perf_counter()
    for _ in range(n):
        out_fit, out_pass = b.broca_slot_score(protos, obs, tightness, frame_ids, tok_vecs, slots=slots)
    elapsed = perf_counter() - start
    return elapsed, out_fit, out_pass


def migrations():
    versions = {}
    with TemporaryDirectory() as tmp:
        for source in [fixture(i) for i in range(11, 23)] + [
            ROOT / "v24/v23.json",
            ROOT / "v24/v23.safetensors",
        ]:
            c = SocialCore.load(source, backend="cpp" if Backend().lib else "py")
            state = encode(pack(c))
            for ext in ("safetensors", "json"):
                p = Path(tmp) / ("restored." + ext)
                c.save(p)
                c = SocialCore.load(p, backend="py")
                assert state == encode(pack(c)), source
            versions[str(source.relative_to(ROOT))] = len(c.broca_frames)
    return versions


def branches(backend):
    result = {}
    for profile in "AB":
        outcomes = []
        for scale in (
            BrainScale(),
            BrainScale(broca_cap=2048, synaptic_v=2048, d_core=64, d_plast=16),
        ):
            c = SocialCore.load(ROOT / f"v21/{profile}.json", backend=backend)
            scale_brain(c, scale)
            c.field.energy = 0.5
            ask(c, "Сверим показания", "new")
            outcomes.append(c.field.last_action)
        result[profile] = outcomes
    return result


def replay(name, backend="auto"):
    c = SocialCore.load(ROOT / "v19/learned-42.json", backend=backend)
    c.ingest_text((ROOT / "v22" / (name + ".txt")).read_text(encoding="utf-8"))
    rows = []
    for sid, text in messages():
        d, line = respond(c, dict(speaker_id=sid, features=StructuralInputAdapter().extract(text)))
        trace = c.memory.speakers[sid].pending_turn
        fid = trace.frame_id if trace else None
        rows.append((sid, text, c.field.last_action or d.mode, c.energy, d.prev_delta, fid, line))
    return c, rows


def reading_circle(backend="auto"):
    left_c, left = replay("technical", backend)
    right_c, right = replay("casual", backend)
    core_match = sum(a[:5] == b[:5] for a, b in zip(left, right, strict=True))
    diff_lines = sum(a[-1] != b[-1] for a, b in zip(left, right, strict=True))
    hvatit_uses = sum(
        f.uses for f in right_c.broca_frames.entries.values() if f.pattern[0] == "хватит"
    )
    return dict(
        turns=len(left),
        core_match=core_match,
        diff_lines=diff_lines,
        hvatit_uses=hvatit_uses,
        technical_replies=[r[-1] for r in left],
        casual_replies=[r[-1] for r in right],
    )


if __name__ == "__main__":
    has_cpp = Backend().lib is not None
    if has_cpp:
        times = {"py": [], "cpp": []}
        py_fit = py_pass = cpp_fit = cpp_pass = None
        for attempt in range(3):
            for backend in (("py", "cpp") if attempt % 2 else ("cpp", "py")):
                elapsed, out_fit, out_pass = benchmark_score(backend, n=1000)
                times[backend].append(elapsed)
                if backend == "py":
                    py_fit, py_pass = out_fit, out_pass
                else:
                    cpp_fit, cpp_pass = out_fit, out_pass
        max_fit_err = max(abs(a - b) for a, b in zip(py_fit.data, cpp_fit.data))
        max_pass_err = max(abs(a - b) for a, b in zip(py_pass.data, cpp_pass.data))
        assert max_fit_err <= 1e-5 and max_pass_err == 0
        bench = dict(
            seconds=times,
            median_speedup=median(times["py"]) / median(times["cpp"]),
            max_fit_error=max_fit_err,
            max_pass_error=max_pass_err,
            calls=1000,
            frames=512,
            tokens=16,
            d_slot=64,
        )
    else:
        elapsed, _, _ = benchmark_score("py", n=100)
        bench = dict(seconds={"py_100": elapsed}, note="libmara unavailable")
    active = "cpp" if has_cpp else "py"
    result = dict(
        python=platform.python_version(),
        machine=platform.machine(),
        benchmark=bench,
        reading_circle=reading_circle(active),
        branches=branches(active),
        migrated=migrations(),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
