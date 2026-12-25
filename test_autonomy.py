import unittest
from unittest.mock import Mock

from core_v9 import Core
from dual_v9 import Cell, Dual, Event
from lab_v9 import Agent, Apparatus, TASKS, execute


def event(b=1,h=0,x=0,a=0,y=1):
    return Event((x,),(a,),(y,),b,h)


class DualTests(unittest.TestCase):
    def test_budget_pressure(self):
        m = Dual(20,5)
        for i in range(100):
            for _ in range(9):
                m.observe(event(x=i))
                self.assertLessEqual(m.used,20)
        self.assertTrue(m.evictions)
        for i in range(500):
            m.observe(event(x=i))
            self.assertGreaterEqual(len(m.archive),5)
        self.assertEqual(m.peak,20)

    def test_error_monitor_and_return(self):
        m = Dual()
        k = (0,0,(0,))
        for _ in range(10):
            m.observe(event())
        for _ in range(10):
            m.observe(event(0,1))
        self.assertEqual(m.select(k)[1],'fast')
        self.assertGreater(m.archive[k].surprise,.95)
        self.assertLess(m.fast[k].surprise,.15)
        self.assertEqual(m.archive[k].harm,0)
        for _ in range(4):
            m.observe(event())
        self.assertEqual(m.select(k)[1],'archive')

    def test_toxic_and_joint(self):
        m = Dual()
        k = (0,0,(0,))
        m.archive[k] = Cell(1,1,0,n=5,surprise=.8)
        self.assertIsNone(m.select(k)[0])
        m.fast[k] = Cell(2,1,0,n=5,surprise=.9)
        self.assertEqual(m.select(k),(m.archive[k],'limited'))
        m.observe(event())
        self.assertLess(m.archive[k].surprise,.8)
        self.assertGreater(m.fast[k].surprise,.9)

    def test_consolidation_lock(self):
        m = Dual()
        for _ in range(10):
            m.observe(event())
        m.observe(event(0,1))
        for _ in range(10):
            m.observe(event(x=2))
        self.assertEqual(len(m.archive),1)

    def test_channels(self):
        with self.assertRaises(ValueError):
            event(float('nan'),0)
        for b,h in [(0,0),(1,1),(.5,.5)]:
            c = Core()
            for _ in range(10):
                c.passive(event(b,h))
            p = c.what_if((0,),(0,))
            self.assertAlmostEqual(p.benefit,b,delta=.02)
            self.assertAlmostEqual(p.harm,h,delta=.02)
            self.assertIsNone(c.decide((0,),1).motor)


class BehaviorTests(unittest.TestCase):
    def test_probe_then_act(self):
        c = Core()
        for _ in range(2):
            c.passive(event())
        v,token = c.dispatch((0,),1)
        self.assertEqual(v.mode,'PROBE')
        self.assertFalse(v.allow_speech)
        self.assertEqual(c.dispatch((0,),1)[1],None)
        c.feedback(token,event())
        with self.assertRaises(ValueError):
            c.feedback(token,event())
        for _ in range(5):
            c.passive(event())
        self.assertEqual(c.decide((0,),1).mode,'ACT')

    def test_asymmetric_loss(self):
        c = Core()
        for _ in range(12):
            c.passive(event(.4,.2))
        self.assertEqual(c.decide((0,),1).mode,'SILENCE')
        c.loss = 1.1
        self.assertEqual(c.decide((0,),1).mode,'ACT')

    def test_quarantine_and_passive(self):
        c = Core()
        for _ in range(10):
            c.passive(event())
        _,token = c.dispatch((0,),1)
        c.feedback(token,event(1,1))
        m = c.memory
        self.assertFalse(m.fast)
        self.assertTrue(m.locked)
        self.assertEqual(c.decide((0,),1).mode,'QUARANTINE')
        a = next(iter(m.archive.values()))
        err = a.surprise
        for _ in range(8):
            c.passive(event(0,1))
            c.passive(event(x=9))
        self.assertGreater(a.surprise,err)
        self.assertEqual((len(m.archive),len(m.fast),a.harm),(1,0,0))
        c.new_session()
        with self.assertRaises(ValueError):
            c.feedback(token,event())
        self.assertIsNone(c.decide((0,),1).motor)

    def test_counterfactual_change(self):
        c = Core()
        for _ in range(12):
            c.passive(event(1,1))
            c.passive(event(.8,0,a=1))
        self.assertGreater(c.what_if((0,),(0,)).harm,.95)
        self.assertEqual(c.decide((0,),1).motor,(1,))
        self.assertEqual(len(c.memory.fast),2)

    def test_gate(self):
        a,w = Agent(),Apparatus(2)
        a.broca.render = Mock(side_effect=AssertionError)
        self.assertEqual(a.ask((40,0),TASKS[0])[1],'')
        w.costs[7] = (.5,.5)
        w.watch(a,12)
        self.assertEqual(a.ask((40,0),TASKS[0])[1],'')
        w.costs.clear()
        w.watch(a,12)
        self.assertTrue(a.core.decide((40,0),7).allow_speech)
        self.assertEqual(a.broca.render.call_count,0)

    def test_missing_words_and_refusal(self):
        a,w = Agent(),Apparatus(1)
        self.assertEqual(a.ask((40,0),'Что такое снег?')[1],'Пока не знаю.')
        w.costs[7] = (1.,1.)
        w.watch(a,12)
        v,text = a.ask((40,0),TASKS[0])
        self.assertEqual(text,'Воздержусь.')
        self.assertIsNone(v.motor)
        self.assertEqual(v.intent,'refuse')

    def test_autonomous_episode(self):
        a,w = Agent(),Apparatus(0)
        w.watch(a,12)
        self.assertEqual(a.core.concepts()[0],1)
        history = list(execute(a,w,7))
        self.assertEqual(len(history),3)
        self.assertEqual(history[-1][1].after[1],7)
        w.costs[7] = (1.,1.)
        self.assertEqual(len(list(execute(a,w,7))),3)
        self.assertEqual(list(execute(a,w,7)),[])
        self.assertEqual(a.ask((40,0),TASKS[0])[1],'')
        self.assertLessEqual(a.core.memory.peak+a.lexical,200)
