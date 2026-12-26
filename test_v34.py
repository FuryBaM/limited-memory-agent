import importlib.util
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

from mara import (
    D_PERCEPTION,
    MetabolicConfig,
    MetabolicPlasticity,
    ObservationInput,
    PerceivedThought,
    SocialCore,
    perception_to_features,
)
from mara.field import EFFORT, REST
from mara.tensor_backend import Backend

HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


def _calm_obs(sid: str, msg: str = "спокойный разговор про план", idx: int = 0) -> ObservationInput:
    vec = tuple(1.0 if i == (idx % D_PERCEPTION) else 0.0 for i in range(D_PERCEPTION))
    pt = PerceivedThought(0.0, 0.0, 0.0, 0.85, 0.0, 0.0, vec)
    return ObservationInput(sid, features=perception_to_features(pt, msg))


def _whiplash_obs(sid: str, step: int) -> ObservationInput:
    vec = tuple(1.0 if i == ((step * 7) % D_PERCEPTION) else 0.0 for i in range(D_PERCEPTION))
    if step % 2 == 0:
        pt = PerceivedThought(0.0, 0.0, 0.0, 0.90, 0.0, 0.0, vec)
        msg = f"спасибо всё хорошо шаг{step}"
    else:
        pt = PerceivedThought(0.42, 0.42, 0.35, 0.0, 0.55, 0.80, vec)
        msg = f"быстрее давай спорь тема{step}"
    return ObservationInput(sid, features=perception_to_features(pt, msg))


class MetabolicPlasticityTests(unittest.TestCase):
    def test_habituation_friend_vs_strangers(self):
        c_friend = SocialCore(seed=42, backend="py", metabolic_energy=True)
        c_strangers = SocialCore(seed=42, backend="py", metabolic_energy=True)

        friend_energies = []
        friend_dws = []
        stranger_energies = []
        stranger_dws = []

        for step in range(12):
            c_friend.process(_calm_obs("Friend", "спокойный разговор про план", idx=0))
            friend_energies.append(c_friend.energy)
            friend_dws.append(c_friend.metabolism.last.delta_w)

            sid = f"S{step}"
            c_strangers.process(_calm_obs(sid, f"новый человек тема{step} задача{step}", idx=step))
            stranger_energies.append(c_strangers.energy)
            stranger_dws.append(c_strangers.metabolism.last.delta_w)

        self.assertGreater(
            c_friend.familiarity("Friend"),
            c_strangers.familiarity("S11"),
        )
        self.assertLess(sum(friend_dws[-4:]) / 4.0, sum(stranger_dws[-4:]) / 4.0)
        self.assertGreater(sum(friend_energies[-4:]) / 4.0, sum(stranger_energies[-4:]) / 4.0)

    def test_emotional_whiplash_drains_faster_than_calm(self):
        c_calm = SocialCore(seed=42, backend="py", metabolic_energy=True)
        c_whip = SocialCore(seed=42, backend="py", metabolic_energy=True)

        calm_dw = []
        whip_dw = []
        for step in range(10):
            c_calm.process(_calm_obs("Alex", "спокойный разговор про план", idx=0))
            calm_dw.append(c_calm.metabolism.last.delta_w)

            c_whip.process(_whiplash_obs("Alex", step))
            whip_dw.append(c_whip.metabolism.last.delta_w)

        self.assertGreater(sum(whip_dw), sum(calm_dw))
        self.assertLess(c_whip.familiarity("Alex"), c_calm.familiarity("Alex"))
        self.assertLess(c_whip.energy, c_calm.energy)

    def test_basal_weight_norm_maintenance_and_silence_recovery(self):
        c_empty = SocialCore(seed=42, backend="py", metabolic_energy=True)
        c_loaded = SocialCore(seed=42, backend="py", metabolic_energy=True)

        # Populate active/plastic/associative/synaptic weights on c_loaded.
        for i in range(10):
            c_loaded.process(_calm_obs(f"User{i}", f"слово{i} логи{i} база{i}", idx=i))

        c_empty.field.energy = 0.50
        c_loaded.field.energy = 0.50

        # Direct silence observation to isolate basal |W| maintenance vs REST.
        r_empty = c_empty.metabolism.observe(
            "X",
            "silence",
            w_field=c_empty.field.weight_norm_mean(),
            w_assoc=c_empty.associative.weight_norm_mean(),
            w_syn=c_empty.synaptic.weight_norm_mean(),
        )
        r_loaded = c_loaded.metabolism.observe(
            "X",
            "silence",
            w_field=c_loaded.field.weight_norm_mean(),
            w_assoc=c_loaded.associative.weight_norm_mean(),
            w_syn=c_loaded.synaptic.weight_norm_mean(),
        )
        self.assertGreater(r_loaded.maint_burn, r_empty.maint_burn)

        # Even with populated weights, silence still nets positive energy recovery.
        before = c_loaded.energy
        c_loaded.field.spend("silence", cost_override=r_loaded.total_cost)
        self.assertGreater(c_loaded.energy, before)
        self.assertLessEqual(c_loaded.energy - before, REST + 1e-9)

    def test_invariants_passive_read_frozen_and_disabled_parity(self):
        c = SocialCore(seed=42, backend="py", metabolic_energy=True)
        c.process(_calm_obs("Friend", "спокойный разговор"))
        e_before = c.energy
        fam_before = c.familiarity("Friend")
        cum_before = c.metabolism.cumulative_delta_w
        c.ingest_text("Сверим логи. Спокойно проверим данные.")
        self.assertEqual(c.energy, e_before)
        self.assertEqual(c.familiarity("Friend"), fam_before)
        self.assertEqual(c.metabolism.cumulative_delta_w, cum_before)

        # Frozen core produces zero delta_w and preserves familiarity.
        cf = SocialCore(seed=42, backend="py", frozen=True, metabolic_energy=True)
        for _ in range(4):
            cf.process(_calm_obs("FrozenUser", "тестовый вход"))
            self.assertEqual(cf.metabolism.last.delta_w, 0.0)
            self.assertEqual(cf.familiarity("FrozenUser"), 0.0)
            self.assertEqual(cf.metabolism.cumulative_delta_w, 0.0)

        # Disabled mode matches exact EFFORT[action] accounting.
        cd = SocialCore(seed=42, backend="py", metabolic_energy=False)
        for i in range(6):
            avail = min(1.0, cd.energy + cd.field.regen)
            cd.process(_calm_obs("Plain", f"ход{i}", idx=i))
            action = cd.field.last_action or "silence"
            expected = min(1.0, avail - EFFORT[action] + (REST if action == "silence" else 0.0))
            self.assertAlmostEqual(cd.energy, expected)

    def test_persistence_legacy_upgrade_and_cpp_parity(self):
        c = SocialCore(seed=42, backend="py", metabolic_energy=True)
        for step in range(6):
            c.process(_calm_obs("Friend", "спокойный разговор про план", idx=0))
        fam = c.familiarity("Friend")
        cum = c.metabolism.cumulative_delta_w
        self.assertGreater(fam, 0.0)

        with TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "m34.json"
            c.save(jpath)
            r = SocialCore.load(jpath, backend="py")
            self.assertTrue(r.metabolism.enabled)
            self.assertAlmostEqual(r.familiarity("Friend"), fam)
            self.assertAlmostEqual(r.metabolism.cumulative_delta_w, cum)

            if HAS_SAFETENSORS:
                spath = Path(tmp) / "m34.safetensors"
                c.save(spath)
                rs = SocialCore.load(spath, backend="py")
                self.assertTrue(rs.metabolism.enabled)
                self.assertAlmostEqual(rs.familiarity("Friend"), fam)
                self.assertAlmostEqual(rs.metabolism.cumulative_delta_w, cum)

        # Legacy V19 snapshot loads disabled and upgrades cleanly.
        legacy_path = Path("v19/learned-42.json")
        if legacy_path.exists():
            leg = SocialCore.load(legacy_path, backend="py")
            self.assertFalse(leg.metabolism.enabled)
            leg.enable_metabolic_energy(True)
            self.assertTrue(leg.metabolism.enabled)
            leg.process(_calm_obs("Guest", "привет давай спокойно"))
            self.assertGreater(leg.familiarity("Guest"), 0.0)

        # Validation rejects corrupt dump.
        mp = MetabolicPlasticity(MetabolicConfig(enabled=True))
        bad = mp.dump()
        bad["cumulative_delta_w"] = -1.0
        with self.assertRaises(ValueError):
            mp.restore(bad)

        # cpp vs py parity when native library is present.
        if Backend("auto").lib is not None:
            cp = SocialCore(seed=42, backend="py", metabolic_energy=True)
            cc = SocialCore(seed=42, backend="cpp", metabolic_energy=True)
            for step in range(8):
                obs = _calm_obs("Friend", f"проверка паритета шаг{step % 2}", idx=step % 2)
                cp.process(obs)
                cc.process(obs)
                self.assertAlmostEqual(cp.metabolism.last.delta_w, cc.metabolism.last.delta_w, places=4)
                self.assertAlmostEqual(cp.familiarity("Friend"), cc.familiarity("Friend"), places=4)
                self.assertAlmostEqual(cp.energy, cc.energy, places=4)
