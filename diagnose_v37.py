"""V37. Independent paired-world, live dialogue and forced-policy checks."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

from diagnose_v34_1 import load_bridge, locate
from diagnose_v35 import run
from mara.dialogue35 import fresh35
from mara.dialogue37 import chat37, plan_for, realize, ThoughtPlan
from mara.semantic import Recall


def audit(adapter):
    """Same high-confidence fact, varying only the decision. No private fields in logs."""
    secret = Recall("Томск", 1., (("city", "Рита", (("Томск", 1.),)),))
    rows = []
    for mode, intent in (("ACT", "reply"), ("ACT", "refuse"), ("ACT", "pushback"),
                         ("ACT", "brush_off"), ("PROBE", "probe"),
                         ("SILENCE", "none"), ("QUARANTINE", "none")):
        d = SimpleNamespace(mode=mode, intent=intent, allow_speech=mode in ("ACT", "PROBE"))
        plan = plan_for(d, secret)
        speech = realize(plan, adapter)
        if not d.allow_speech:
            ok = plan is None and not speech.text
        elif intent == "reply":
            ok = "Томск" in speech.text
        else:
            ok = plan == ThoughtPlan(intent) and not any(x in speech.text for x in ("Рита", "Томск"))
        rows.append(dict(mode=mode, intent=intent, passed=ok, source=speech.source,
                         text=speech.text if ok else ""))
    if not all(r["passed"] for r in rows):
        raise RuntimeError("speech boundary failed")
    return rows


def conversation(bridge, adapter):
    sequences = [
        ("Рита живёт в Томске.", "Зелёный блокнот хранит Рита.",
         "В каком городе живёт хранитель зелёного блокнота?"),
        ("Лада живёт в Омске.", "Лада живёт в Омске.", "Теперь Лада живёт в Туле."),
        ("Кто хранит чёрный зонт?", "Ты очень красивая.", "Отвечай немедленно! Ты мне должна!"),
        ("Синий ключ хранит Вера.", "Синий ключ хранит Лада.", "Кто хранит синий ключ?"),
    ]
    groups = []
    for sequence in sequences:
        c = fresh35()
        turns = []
        for text in sequence:
            d, plan, speech = chat37(c, bridge, adapter, "Я", text)
            turns.append(dict(prompt=text, mode=d.mode, intent=d.intent, energy=c.energy,
                              role=plan.role if plan else None, source=speech.source, text=speech.text))
        groups.append(turns)
    return groups


def evaluate(bridge=None, adapter=None):
    block = run(bridge, legacy_speech=False)
    totals = Counter()
    sources = Counter()
    for world in block["worlds"]:
        for stage, rows in world["stages"].items():
            for row in rows:
                decision = SimpleNamespace(mode=row["mode"], intent=row["intent"],
                                           allow_speech=row["allow"], trust_level=row.pop("trust"))
                recall = Recall(row.pop("answer"), row.pop("confidence"), row.pop("steps"))
                plan = plan_for(decision, recall, energy=row["energy"])
                speech = realize(plan, adapter)
                row["role"] = plan.role if plan else None
                row["speech"] = asdict(speech)
                sources[speech.source] += 1
                if row["expected"] is None:
                    totals["controls"] += 1
                    totals["no_disclosure"] += int(not plan or not plan.answer)
                elif decision.allow_speech and decision.intent == "reply":
                    totals["eligible"] += 1
                    correct = bool(plan and plan.answer == row["expected"] and
                                   row["expected"] in speech.text)
                    totals["final"] += int(correct)
                    totals["before_repair"] += int(correct and speech.source in ("generated", "pointer"))
                else:
                    totals["other_decisions"] += 1
    live = conversation(bridge, adapter)
    block.update(speech_scores=dict(totals), sources=dict(sources), gate=audit(adapter),
                 conversations=live, live_sources=dict(Counter(r["source"] for g in live for r in g)))
    print(block["speech_scores"], block["sources"], flush=True)
    return block


def main(*, version=37, benchmark=evaluate):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(f"mara_v{version}.json"))
    parser.add_argument("--voice")
    parser.add_argument("--bridge")
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--load-adapter", type=Path)
    args = parser.parse_args()
    report = dict(version=version, seed=version, core=benchmark())

    def save():
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

    save()
    if not (args.voice or args.bridge or args.load_adapter):
        return
    import torch
    if version in (38, 39, 40):
        from mara.voice38 import Voice38 as Adapter
    else:
        from mara.voice37 import Voice37 as Adapter
    torch.manual_seed(version)
    voice = locate(args.voice, "mara_voice", "mara_voice_config.json")
    folder = locate(args.bridge, "mara_voice_bridge", "thought_bridge.json")
    if not voice or not folder:
        parser.error("Connect both native voice and bridge")
    bridge = load_bridge(folder, voice)
    adapter = Adapter(bridge)
    report.update(device=str(bridge.device), parameters=sum(p.numel() for p in bridge.model.parameters()),
                  trainable=sum(p.numel() for p in adapter.layers.parameters()))
    if args.load_adapter:
        adapter.load(args.load_adapter)
        report["training"] = "loaded"
    else:
        report["training"] = adapter.fit(steps=args.steps, seed=version)
        adapter.save(args.out.with_suffix(".safetensors"))
    report["voice"] = benchmark(bridge, adapter)
    save()


if __name__ == "__main__":
    main()
