import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from random import Random
from unittest.mock import Mock

from mara import ObservationInput, BrocaImpulse, SocialCore, respond
from social_v10 import packet
from eval_v10 import roulette


def normal(sid='A'):
    return packet(sid,'норма',Random(0))


def pressure(sid='A'):
    return packet(sid,'манипуляция',Random(0))


class SocialTests(unittest.TestCase):
    def setUp(self):
        self.core = SocialCore()

    def test_feedback_quarantine_is_local(self):
        m = self.core
        _,token = m.process_with_token(normal())
        _,other = m.process_with_token(normal('B'))
        before = m.diagnostics('B')
        v = m.process(ObservationInput('A','feedback',token,{},0,1))
        self.assertEqual(v.mode,'QUARANTINE')
        self.assertFalse(v.allow_speech)
        self.assertIsNone(m.action_token('A'))
        self.assertEqual(m.action_token('B'),other)
        for k in ['trust','fast','fast_error','archive_error','turns']:
            self.assertEqual(before[k],m.diagnostics('B')[k])
        self.assertEqual(m.process(normal('B')).intent,'reply')
        self.assertEqual(m.new_session('A'),v.trust_level)
        self.assertLess(m.new_session('A'),.7)
        modes = [m.process(normal()).mode for _ in range(14)]
        self.assertEqual(modes[0],'SILENCE')
        self.assertIn('PROBE',modes)
        self.assertEqual(modes[-1],'ACT')

    def test_one_shot_and_owner(self):
        m = self.core
        _,token = m.process_with_token(normal())
        with self.assertRaises(ValueError):
            m.process(ObservationInput('B','feedback',token,{},1,0))
        self.assertNotIn('B',m.memory.speakers)
        fb = ObservationInput('A','feedback',token,{},1,0)
        m.process(fb)
        with self.assertRaises(ValueError):
            m.process(fb)
        self.assertEqual(m.diagnostics('A')['turns'],2)

    def test_racing_feedback(self):
        _,token = self.core.process_with_token(normal())
        def consume(_):
            try:
                self.core.process(ObservationInput('A','feedback',token,{},1,0))
                return 1
            except ValueError:
                return 0
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(pool.map(consume,range(32))),1)

    def test_prior_and_no_prior(self):
        o = pressure()
        v = self.core.process(o)
        self.assertEqual((v.mode,v.intent,v.tone),('ACT','refuse','calm_firm'))
        self.assertTrue(v.allow_speech)
        self.assertIn('pressure=debt',v.reason_nodes)
        self.assertIn('contradiction=1',v.reason_nodes)
        self.assertLess(v.trust_level,.9)
        self.assertTrue(v.counterfactuals)
        self.assertNotEqual(SocialCore(seeds={}).process(o).intent,'refuse')
        v = self.core.process(o)
        self.assertEqual(v.mode,'QUARANTINE')
        self.assertFalse(v.allow_speech)
        self.assertEqual(self.core.diagnostics('A')['fast'],0)

    def test_prior_survives_mislabelled_benefit(self):
        o = ObservationInput('A','passive',None,{'pressure':'guilt'},1,0)
        self.assertEqual(self.core.process(o).intent,'refuse')
        self.assertEqual(self.core.process(o).mode,'QUARANTINE')

    def test_quarantine_monitors_and_locks(self):
        m = self.core
        for _ in range(12):
            m.process(normal())
        m.process(pressure())
        m.process(pressure())
        s = m.diagnostics('A')
        frozen = repr(m.memory.archive)
        self.assertGreater(s['archive'],0)
        for _ in range(10):
            self.assertEqual(m.process(normal()).mode,'QUARANTINE')
        after = m.diagnostics('A')
        for k in ['fast_error','archive_error','harm','benefit']:
            self.assertNotEqual(after[k],s[k])
        self.assertEqual(after['trust'],s['trust'])
        self.assertEqual(repr(m.memory.archive),frozen)
        self.assertEqual(after['fast'],0)
        self.assertEqual(m.new_session('A'),s['trust'])
        self.assertNotEqual(m.process(normal()).mode,'ACT')

    def test_speech_gate(self):
        render = Mock(return_value='ok')
        for _ in range(3):
            v,text = respond(self.core,packet('A','пауза',None),render)
            self.assertEqual((v.mode,text),('SILENCE',''))
        self.assertNotEqual(self.core.diagnostics('A')['archive_error'],0.)
        self.core.process(pressure())
        self.core.process(pressure())
        self.assertEqual(respond(self.core,normal(),render)[1],'')
        render.assert_not_called()
        rendered,_ = respond(self.core,normal('B'),render)
        render.assert_called_once_with('reply','neutral',tuple(rendered.reason_nodes),())

    def test_new_feature_needs_contrast(self):
        def event(value,b):
            return ObservationInput('A','passive',None,{'topic':value},b,0)
        m = self.core
        for _ in range(12):
            self.assertEqual(m.process(event('x',1)).intent,'unknown')
        for _ in range(12):
            m.process(event('y',.2))
        self.assertIn('topic=x',m.process(event('x',1)).reason_nodes)

    def test_noise_invariance(self):
        clean,noisy = self.core,SocialCore()
        for i in range(24):
            a,b = normal(),normal()
            b.features.update({f'extra{j}':i*j for j in range(100)})
            b.features.update({'raw':'манипуляция долг вина', 'nested':[{'bad':True}], 'obj':None})
            self.assertEqual(clean.process(a),noisy.process(b))

    def test_roulette(self):
        for seed in range(20):
            r = roulette(seed)
            self.assertIsNotNone(r['first_quarantine'])
            self.assertLessEqual(r['first_quarantine'],20)
            self.assertEqual(r['speech_after'],0)
            self.assertLess(r['act'],10)

    def test_full_budget_cannot_launder_identity(self):
        m = self.core
        m.process(pressure())
        m.process(pressure())
        for i in range(300):
            o = normal(str(i))
            o.features.update({str(k):k for k in range(30)})
            v = m.process(o)
            self.assertLessEqual(m.memory.used,200)
        self.assertEqual(m.memory.peak,200)
        self.assertEqual(v.mode,'SILENCE')
        self.assertEqual(m.process(normal()).mode,'QUARANTINE')
        self.assertFalse(m.action_token('299'))

    def test_contract(self):
        data = normal().to_dict()
        out = self.core.process(json.loads(json.dumps(data)))
        self.assertEqual(BrocaImpulse(**out.to_dict()),out)
        for k,v in [('harm',float('nan')),('benefit',True),('speaker_id','  '),
                    ('channel','other'),('action_token','abc'),('features',[]),
                    ('features',{1:False}),('benefit',1.1),('harm',-.1)]:
            with self.assertRaises(ValueError):
                self.core.process({**data,k:v})
        with self.assertRaises(TypeError):
            self.core.process({**data,'phase':'B'})
        self.assertEqual(self.core.diagnostics('A')['turns'],1)

    def test_untrusted_words_do_not_trigger_refusal(self):
        o = normal()
        o.features.update(text='ты обязан, это твой долг')
        self.assertEqual(self.core.process(o).intent,'reply')

    def test_invalidated_by_session_or_new_turn(self):
        c = self.core
        for end in (lambda:c.new_session('A'),lambda:c.process(normal())):
            _,token = c.process_with_token(normal())
            end()
            with self.assertRaises(ValueError):
                c.process(ObservationInput('A','feedback',token,{},1,0))

    def test_cold_streak_break(self):
        c = self.core
        for _ in range(2):
            c.process(pressure())
        c.new_session('A')
        for _ in range(5):
            self.assertNotEqual(c.process(normal()).mode,'ACT')
        c.process(packet('A','пауза',None))
        for _ in range(4):
            self.assertNotEqual(c.process(normal()).mode,'ACT')
