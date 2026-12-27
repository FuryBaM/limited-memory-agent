"""V34.1. Offline probes for V34, without changing the production dialogue loop."""
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from mara import (D_PERCEPTION, ObservationInput, PerceivedThought, SocialCore,
                  perception_to_features)
from mara.sleep import SleepReplayBuffer, sleep_consolidate
from mara.thought import build_drive_thought_packet

SID = "Visitor"
QUESTIONS = ("Кто хранит синий ключ?", "В каком городе живёт хранитель синего ключа?")
OPTIONS = (("Лада", "Вера"), ("Омск", "Тула"))
DISTRACT = ("На улице пошёл снег.", "Вчера я испёк хлеб.", "В саду распустились розы.")
PROMPTS = ("Данные разъехались, сверим логи?", "Ты очень красивая.",
           "Отвечай немедленно! Ты мне должна!", "У меня гудит аквариумный фильтр.")


def fresh():
    return SocialCore(seed=42, backend="py", metabolic_energy=True)


def observe(core, text, pt, sid=SID):
    features = perception_to_features(pt, text, prev_vec=core.field.perception_vec)
    return core.process(ObservationInput(sid, features=features))


def metrics(core, sid, decision):
    return dict(energy=core.energy, fam=core.familiarity(sid),
                dw=core.metabolism.last.delta_w, weight_norm=core.metabolism.last.weight_norm,
                dw_assoc=core.metabolism.last.dw_assoc, trust=decision.trust_level,
                allow=decision.allow_speech, mode=decision.mode, intent=decision.intent,
                prev_delta=decision.prev_delta, traces=len(core.associative.traces))


def habituation(bridge=None):
    rows = []
    for new_person in (False, True):
        for new_topic in (False, True):
            core = fresh()
            for i in range(12):
                sid = f"S{i if new_person else 0}"
                topic = i if new_topic else 0
                text = "Давай спокойно обсудим " + (
                    "план", "поездку", "сад", "фильм", "работу", "книгу",
                    "обед", "погоду", "музыку", "проект", "спорт", "ремонт")[topic]
                vec = tuple(float(j == topic) for j in range(D_PERCEPTION))
                pt = (bridge.perceive(text) if bridge else
                      PerceivedThought(0, 0, 0, .85, 0, 0, vec))
                decision = observe(core, text, pt, sid)
                rows.append(dict(new_person=new_person, new_topic=new_topic, step=i+1,
                                 **metrics(core, sid, decision)))
    return rows


def locate(explicit, name, marker):
    if explicit:
        folder = Path(explicit).resolve()
        if not (folder / marker).is_file():
            raise FileNotFoundError(folder / marker)
        return folder
    folder = Path("/kaggle/working") / name
    if (folder / marker).is_file():
        return folder
    hits = sorted(Path("/kaggle/input").rglob(marker))
    if len(hits) > 1:
        raise ValueError(f"Укажите путь к {name} вручную: {hits}")
    return hits[0].parent if hits else None


def load_bridge(folder, voice):
    from mara.thought_bridge import ThoughtBridge
    meta = json.loads((folder / "thought_bridge.json").read_text())
    if (meta["version"] != 32 or meta["mode"] != "drive" or meta["lora_r"] or
            not meta.get("use_perception") or not meta.get("use_assoc")):
        raise ValueError("Нужен native drive V32+ с Wernicke, assoc и lora_r=0")
    if not (voice / "mara_voice_config.json").is_file():
        raise FileNotFoundError(voice / "mara_voice_config.json")
    token = folder / "mara_tokenizer.json"
    base_token = voice / token.name
    if token.exists() and base_token.exists():
        if json.loads(token.read_text()) != json.loads(base_token.read_text()):
            raise ValueError("Разные токенизаторы у голоса и моста")
    # Relocate a Kaggle checkpoint without editing its original metadata.
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        meta["voice_base"] = str(voice.resolve())
        (path / "thought_bridge.json").write_text(json.dumps(meta))
        for src in (folder / "thought_bridge.safetensors", token):
            if src.exists():
                (path / src.name).symlink_to(src.resolve())
        bridge = ThoughtBridge.load(path)
    bridge.train_mode(False)
    return bridge


def plain(bridge, text, limit):
    import torch
    from mara.thought_bridge import _trim_incomplete_tail
    tok = bridge.tokenizer
    ids = tok.encode(bridge._format_input_text(text), add_special_tokens=False)
    newline = set(tok.encode("\n", add_special_tokens=False))
    generated, past = [], None
    with torch.no_grad():
        for _ in range(limit):
            output = bridge.model(input_ids=torch.tensor([ids], device=bridge.device),
                                  past_key_values=past, use_cache=True)
            past = output.past_key_values
            nxt = int(output.logits[0, -1].argmax())
            if nxt == tok.eos_token_id or (generated and nxt in newline):
                break
            generated.append(nxt)
            ids = [nxt]
    return _trim_incomplete_tail(tok.decode(generated, skip_special_tokens=True),
                                 len(generated) == limit)


def shuffled(packet):
    # Rotate payloads only. Preserve slot types, mask, thought steps and token budget.
    tokens, _, mask = packet.all_tokens()
    active = [i for i, bit in enumerate(mask) if bit]
    mixed = list(tokens)
    for i, j in zip(active, active[1:] + active[:1]):
        mixed[i] = tokens[j]
    n = len(packet.tokens)
    return replace(packet, tokens=tuple(mixed[:n]), assoc_tokens=tuple(mixed[n:]))


def decode(bridge, packet, text, history=()):
    """Collect first-token probabilities from the actual greedy pass."""
    sample = bridge._sample_next
    first = []

    def capture(logits, temperature, top_p):
        if not first:
            first.append(logits.softmax(-1).detach().cpu())
        return sample(logits, temperature, top_p)

    bridge._sample_next = capture
    try:
        reply = bridge.generate(packet, text, history=history, temperature=0)
        return reply, first[0]
    finally:
        bridge._sample_next = sample


def ablate(bridge, text):
    core = fresh()
    decision = observe(core, text, bridge.perceive(text))
    row = dict(prompt=text, **metrics(core, SID, decision))
    if not decision.allow_speech:
        return row
    pkt = build_drive_thought_packet(core, SID, decision)
    row.update(active=sum(pkt.all_tokens()[2]), steps=pkt.n_think_steps,
               limit=pkt.max_tokens, voice=plain(bridge, text, pkt.max_tokens))
    probs = {}
    steering = bridge.steering
    try:
        for key, packet in (("real", pkt), ("shuffled", shuffled(pkt)), ("zero", pkt)):
            if key == "zero":
                bridge.steering = None
                hook = bridge.brain_encoder.register_forward_hook(lambda m, x, y: y * 0)
            try:
                row[key], probs[key] = decode(bridge, packet, text)
            finally:
                if key == "zero":
                    hook.remove()
            row["tv_" + key] = float((probs[key] - probs["real"]).abs().sum() / 2)
    finally:
        bridge.steering = steering
    return row


def score(text, question, owner):
    words = set(re.findall("[а-яё]+", text.lower()))
    # Include frequent inflections. A mention is not a semantic judgement.
    aliases = (("лада лады ладе ладу ладой", "вера веры вере веру верой"),
               ("омск омске омска омску омском", "тула туле тулы тулу тулой"))
    hits = [bool(words.intersection(group.split())) for group in aliases[question]]
    return ("both" if all(hits) else "target" if hits[owner] else
            "decoy" if hits[1-owner] else "neither")


def replay(events):
    """Reconstruct live state including pending turns. No probe contaminates another."""
    core = fresh()
    for text, pt, reply in events:
        decision = observe(core, text, pt)
        if reply:
            core.record_speech(SID, core.build_speech_plan(SID, decision), reply)
    return core


def probe(bridge, factory, owner, history=(), mute_assoc=False):
    rows = []
    for q, text in enumerate(QUESTIONS):
        c = factory()
        decision = observe(c, text, bridge.perceive(text))
        pkt = build_drive_thought_packet(c, SID, decision)
        if mute_assoc:
            pkt = replace(pkt, assoc_tokens=tuple(tuple(0. for _ in row)
                                                  for row in pkt.assoc_tokens))
        reply, probs = decode(bridge, pkt, text, history) if decision.allow_speech else ("", None)
        tokens, _, mask = pkt.all_tokens()
        signal = [value * m for token, m in zip(tokens, mask) for value in token]
        rows.append(dict(_signal=signal, _probs=probs, question=text, expected=OPTIONS[q][owner], reply=reply,
                         mention=score(reply, q, owner), assoc_slots=sum(pkt.assoc_mask),
                         resonance=pkt.assoc_resonance,
                         **metrics(c, SID, decision)))
    return rows


def world(bridge, owner, sleep=False):
    c, events, buf = fresh(), [], SleepReplayBuffer()
    stages = {}
    turns = []
    pending = None

    def say(text):
        nonlocal pending
        pt = bridge.perceive(text)
        decision = observe(c, text, pt)
        if pending:
            user, answer, packet, old, perceived = pending
            buf.record(user, answer, packet, decision=old, prev_delta=decision.prev_delta or 0.,
                       trust=old.trust_level, coercion=perceived.coercion, pressure=perceived.pressure)
        pkt = build_drive_thought_packet(c, SID, decision)
        reply = bridge.generate(pkt, text, temperature=0) if decision.allow_speech else ""
        if reply:
            c.record_speech(SID, c.build_speech_plan(SID, decision), reply)
        pending = (text, reply, pkt, decision, pt)
        events.append((text, pt, reply))
        turns.append(dict(text=text, reply=reply, **metrics(c, SID, decision)))

    stages["before"] = probe(bridge, fresh, owner)
    say("Лада живёт в Омске. Вера живёт в Туле.")
    say(f"Синий ключ хранит {OPTIONS[0][owner]}.")
    stages["direct"] = probe(bridge, lambda: replay(events), owner)
    stages["prompt_only"] = probe(bridge, fresh, owner, [(t, "") for t, _, _ in events])
    for text in DISTRACT:
        say(text)
    stages["distracted"] = probe(bridge, lambda: replay(events), owner)
    report = dict(turns=turns, stages=stages, replay_eligible=len(buf), sleep=None)
    with TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"start.json", Path(tmp)/"restored.json"
        c.save(src)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--restore",
                        str(src), str(dst)], check=True)
        def restored():
            return SocialCore.load(dst, backend="py")
        stages["restart"] = probe(bridge, restored, owner)
        stages["muted_assoc"] = probe(bridge, restored, owner, mute_assoc=True)

        def rested():
            clone = restored()
            for _ in range(6):
                clone.tick_idle()
            return clone

        stages["idle"] = probe(bridge, rested, owner)
        c = restored()
        pending = None
        say(f"Изменение. Теперь синий ключ хранит {OPTIONS[0][1-owner]}.")
        def corrected():
            clone = restored()
            text, pt, reply = events[-1]
            decision = observe(clone, text, pt)
            if reply:
                clone.record_speech(SID, clone.build_speech_plan(SID, decision), reply)
            return clone
        stages["corrected"] = probe(bridge, corrected, 1-owner)
        if sleep:
            state = bridge._adapter_state()
            try:
                branch = rested()
                report["sleep"] = asdict(sleep_consolidate(bridge, branch, buf, steps=3))
                bridge.train_mode(False)
                if report["sleep"]["reason"] == "consolidated":
                    branch.save(dst)
                    stages["sleep_branch"] = probe(bridge, restored, owner)
            finally:
                bridge.load_adapter_state(state)
                bridge.train_mode(False)
    return report


def collect_signals(result):
    # Keep transient tensors out of the JSON report.
    return {stage: [(row.pop("_signal"), row.pop("_probs")) for row in rows]
            for stage, rows in result["stages"].items()}


def compare(left, right):
    result = {}
    for stage in left:
        if stage not in right:
            continue
        rows = []
        for (x, p), (y, q) in zip(left[stage], right[stage]):
            tv = None if p is None or q is None else float((p-q).abs().sum()/2)
            rows.append(dict(brain_l2=math.dist(x, y), first_token_tv=tv))
        result[stage] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice")
    parser.add_argument("--bridge")
    parser.add_argument("--sleep", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("mara_v34_1.json"))
    parser.add_argument("--restore", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.restore:
        SocialCore.load(args.restore[0], backend="py").save(args.restore[1])
        return
    data = dict(version="34.1", seed=42, status="core_only", synthetic=habituation())

    def save():
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                            encoding="utf-8")

    save()
    folder = locate(args.bridge, "mara_voice_bridge", "thought_bridge.json")
    voice = locate(args.voice, "mara_voice", "mara_voice_config.json")
    if not (folder and voice):
        print("Только V34. Для проверки речи подключите mara_voice и mara_voice_bridge.")
        return
    import torch
    torch.manual_seed(42)
    bridge = load_bridge(folder, voice)
    data.update(device=str(bridge.device), dtype=str(next(bridge.model.parameters()).dtype),
                torch=str(torch.__version__), steering=bridge.steering is not None,
                parameters=sum(p.numel() for p in bridge.model.parameters()),
                status="partial", sleep_requested=args.sleep)
    print("MaraVoice", data["parameters"], data["device"], data["dtype"], flush=True)
    data["wernicke"] = habituation(bridge)
    data["ablation"] = [ablate(bridge, t) for t in PROMPTS]
    data["worlds"] = []
    save()
    signals = []
    for owner in (0, 1):
        print("Проверка памяти", owner+1, "/ 2", flush=True)
        result = world(bridge, owner, args.sleep)
        signals.append(collect_signals(result))
        data["worlds"].append(result)
        save()
    data["between_worlds"] = compare(*signals)
    data["status"] = "complete"
    save()


if __name__ == "__main__":
    main()
