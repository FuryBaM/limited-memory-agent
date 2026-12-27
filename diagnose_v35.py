"""Paired V35 tests. Answer keys are used only in the scorer."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnose_v34_1 import load_bridge, locate, fresh
from mara import SocialCore
from mara.dialogue35 import fresh35, think, speak

SID = "Visitor"
NOISE = ("На улице пошёл снег.", "Вчера я испёк хлеб.", "В саду распустились розы.")
CASES = (
    (("Лада", "Вера"), ("Омске", "Туле"), ("Омск", "Тула"), "синий ключ", "синего ключа"),
    (("Илья", "Нина"), ("Минске", "Пскове"), ("Минск", "Псков"), "белый зонт", "белого зонта"),
    (("Мира", "Олег"), ("Курске", "Томске"), ("Курск", "Томск"), "красный шар", "красного шара"),
)


def restore(path):
    return SocialCore.load(path, backend="py")


def probe(source, questions, expected, bridge, *, legacy_speech=True):
    results = []
    for text, target in zip(questions, expected):
        c = source() if callable(source) else restore(source)
        decision, recall = think(c, SID, text, bridge)
        row = dict(question=text, expected=target, **asdict(recall),
                   correct=recall.answer == target, energy=c.energy, mode=decision.mode,
                   intent=decision.intent, allow=decision.allow_speech)
        if not legacy_speech:
            row["trust"] = decision.trust_level
        if legacy_speech and bridge and decision.allow_speech:
            row["raw"] = speak(c, SID, text, bridge, decision, recall, grounded=False)
            row["with_recall"] = speak(c, SID, text, bridge, decision, recall)
            row["hint_sent"] = bool(recall.answer and decision.intent == "reply")
        results.append(row)
    return results


def world(case, owner, bridge=None, *, legacy_speech=True):
    names, locations, cities, item, genitive = case
    questions = (f"Кто хранит {item}?", f"В каком городе живёт хранитель {genitive}?")
    places = " ".join(f"{name} живёт в {city}." for name, city in zip(names, locations))
    observations = [places, f"{item.capitalize()} хранит {names[owner]}.", *NOISE]
    c = fresh35()
    old = fresh()
    stages = {}
    turns = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "world.json"

        def replay():
            live = fresh35()
            for turn in turns:
                think(live, SID, turn["text"], bridge)
            return live

        def check(label, person):
            c.save(path)
            expected = (None, None) if person is None else (names[person], cities[person])
            source = replay if label in ("before", "direct", "distracted") else path
            stages[label] = probe(source, questions, expected, bridge, legacy_speech=legacy_speech)

        check("before", None)
        for index, text in enumerate(observations):
            decision, learned = think(c, SID, text, bridge)
            think(old, SID, text, bridge)
            turns.append(dict(text=text, surprise=learned.surprise, mode=decision.mode,
                              energy=c.energy, energy_v34=old.energy))
            if index == 1:
                check("direct", owner)
        check("distracted", owner)
        c = restore(path)
        check("restart", owner)
        blank = restore(path)
        blank.associative.semantic.rows.clear()
        ablated = Path(tmp) / "ablated.json"
        blank.save(ablated)
        stages["no_memory"] = probe(ablated, questions, (None, None), bridge, legacy_speech=legacy_speech)
        for _ in range(6):
            c.tick_idle()
        check("idle", owner)
        consolidated = c.consolidate_meanings()
        check("consolidated", owner)
        text = f"Теперь {item} хранит {names[1-owner]}."
        _, update = think(c, SID, text, bridge)
        check("corrected", 1-owner)
        return dict(turns=turns, correction=text, surprise=update.surprise,
                    consolidated=consolidated, stages=stages,
                    used=len(c.associative), capacity=c.associative.capacity)


def run(bridge=None, *, legacy_speech=True):
    worlds = [world(case, i, bridge, legacy_speech=legacy_speech) for case in CASES for i in range(2)]
    scores = {}
    for stage in worlds[0]["stages"]:
        rows = [r for w in worlds for r in w["stages"][stage]]
        scores[stage] = dict(direct=sum(r["correct"] for r in rows[::2]),
                             two_hop=sum(r["correct"] for r in rows[1::2]),
                             per_question=len(worlds))
    return dict(scores=scores, worlds=worlds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice")
    parser.add_argument("--bridge")
    parser.add_argument("--out", type=Path, default=Path("mara_v35.json"))
    args = parser.parse_args()
    report = dict(version=35, seed=42, core=run())
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("Core", report["core"]["scores"], flush=True)
    if args.voice or args.bridge:
        voice = locate(args.voice, "mara_voice", "mara_voice_config.json")
        folder = locate(args.bridge, "mara_voice_bridge", "thought_bridge.json")
        if not voice or not folder:
            parser.error("Need both checkpoints for the voice comparison")
        import torch
        torch.manual_seed(42)
        report["voice"] = run(load_bridge(folder, voice))
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        print("Voice", report["voice"]["scores"])


if __name__ == "__main__":
    main()
