"""V36: measure V35, copy-disabled, pointer and monitored speech separately."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

from diagnose_v34_1 import locate, load_bridge
from diagnose_v35 import run
from mara.articulation import accepted, articulate, make_plan
from mara.semantic import Recall


def evaluate(block, adapter=None):
    totals = Counter()
    sources = Counter()
    for world in block["worlds"]:
        for rows in world["stages"].values():
            for r in rows:
                decision = SimpleNamespace(allow_speech=r["allow"], intent=r["intent"], mode=r["mode"])
                recall = Recall(r["answer"], r["confidence"], r["steps"])
                plan = make_plan(recall)
                speech = articulate(decision, recall, adapter)
                r["articulation"] = asdict(speech)
                sources[speech.source] += 1
                if r["expected"] is None:
                    totals["controls"] += 1
                    totals["control_abstain"] += int(not speech.text)
                    continue
                totals["questions"] += 1
                if not r["allow"] or r["intent"] != "reply":
                    continue
                totals["eligible"] += 1
                if plan is None:
                    totals["missing"] += 1
                    continue
                # Use expected only after decoding. A mistaken memory must count as a miss.
                def correct(text):
                    return plan.answer == r["expected"] and accepted(plan, text)

                totals["final"] += int(correct(speech.text))
                totals["repairs"] += int(speech.source == "repair")
                if adapter is not None:
                    free, _ = adapter.generate(plan, copy=False)
                    r["without_pointer"] = free
                    totals["v35_raw"] += int(correct(r["raw"]))
                    totals["v35_hint"] += int(correct(r["with_recall"]))
                    totals["pointer_disabled"] += int(correct(free))
                    totals["before_repair"] += int(correct(speech.candidate))
    block["speech_scores"] = dict(totals)
    block["sources"] = dict(sources)
    print("V36", dict(totals), dict(sources), flush=True)
    return block


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("mara_v36.json"))
    parser.add_argument("--voice")
    parser.add_argument("--bridge")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--load-adapter", type=Path)
    args = parser.parse_args()
    report = dict(version=36, seed=36, core=evaluate(run()))

    def save():
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                            encoding="utf-8")

    save()
    if not (args.voice or args.bridge or args.load_adapter):
        return
    voice = locate(args.voice, "mara_voice", "mara_voice_config.json")
    directory = locate(args.bridge, "mara_voice_bridge", "thought_bridge.json")
    if not voice or not directory:
        parser.error("V36 needs both MaraVoice and drive bridge for neural speech")
    import torch
    from mara.voice36 import Voice36
    torch.manual_seed(36)
    bridge = load_bridge(directory, voice)
    adapter = Voice36(bridge)
    report.update(device=str(bridge.device), parameters=sum(p.numel() for p in bridge.model.parameters()),
                  trainable=sum(p.numel() for p in adapter.layers.parameters()))
    if args.load_adapter:
        adapter.load(args.load_adapter)
        report["training"] = "loaded"
    else:
        report["training"] = adapter.fit(steps=args.steps)
        adapter.save(args.out.with_suffix(".safetensors"))
    report["voice"] = evaluate(run(bridge), adapter)
    save()


if __name__ == "__main__":
    main()
