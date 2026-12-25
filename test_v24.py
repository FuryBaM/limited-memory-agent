import importlib.util
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from eval_v24 import branches, divergence, migrations, ROOT
from mara import Backend, BrainScale, SocialCore, SynapticTokenLayer, scale_brain
from mara.adapter import StructuralInputAdapter
from mara.tensor_backend import LIB

NATIVE = LIB.is_file()
BACKENDS = ('py','cpp') if NATIVE else ('py',)
TORCH = all(importlib.util.find_spec(x) for x in ('torch','safetensors'))


class SynapticTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)/'model.safetensors'

    def test_l2_vector_rows_and_zero(self):
        for name in BACKENDS:
            b = Backend(name)
            x = b.tensor((4,2),[0.,0.,1e-10,0.,3.,4.,3e38,3e38])
            out = b.l2_norm(x)
            self.assertEqual(out.data[:4],[0.]*4)
            self.assertAlmostEqual(out.data[4],.6)
            self.assertAlmostEqual(out.data[7],math.sqrt(.5))
            self.assertEqual(b.l2_norm(b.tensor((1,),[-1.])).data[:],[-1.])
            with self.assertRaises(ValueError):
                b.l2_norm(b.tensor((1,),[math.nan]))

    def test_conflicts_and_gain(self):
        for name in BACKENDS:
            l = SynapticTokenLayer(3,backend=name,plastic_max_norm=.7)
            i = l.alloc('скрипт')
            self.assertTrue(all(t.raw.data%64==0 for t in l.buffers()))
            self.assertTrue(l.core.readonly)
            before = bytes(l.core)
            for step in range(100):
                l.update([i],[1.]*8,1. if step%2 else -.4)
                norm = math.hypot(*l.plastic.data[:8])
                self.assertLessEqual(norm,.700001)
            self.assertGreater(norm,.1)
            self.assertEqual(l.obs.data[i],101)
            self.assertEqual(l.gain.data[i],2.5)
            self.assertAlmostEqual(math.hypot(*l.forward([i]).data),1.,delta=1e-5)
            for _ in range(1000):
                l.update([i],[1.]*8,0.)
            self.assertAlmostEqual(l.gain.data[i],.1)
            self.assertEqual(bytes(l.core),before)

    def test_projection_and_divergence(self):
        for name in BACKENDS:
            l = SynapticTokenLayer(backend=name,seed=42)
            v = [l.forward([l.alloc(t)]) for t in ('скрипт','скрипты','облако')]
            self.assertGreater(l.backend.dot(v[0],v[1]).data[0],
                               l.backend.dot(v[0],v[2]).data[0])
            result = divergence(name)
            self.assertLess(result['single'],.2)
            self.assertNotEqual(*result['gain'])

    def test_injection_and_weighted_direction(self):
        for name in BACKENDS:
            l = SynapticTokenLayer(3,2,1,backend=name)
            l.inject_vector('x',[4.,0.])
            l.inject_vector('y',[0.,-3.])
            l.inject_vector('z',[0.,0.])
            self.assertEqual(list(l.core),[1.,0.,0.,-1.,0.,0.])
            for ids in ([],[2]):
                self.assertEqual(l.forward(ids).data[:],[0.]*3)
            l.update([0],[0.],1.,lr_gain=1.)
            self.assertAlmostEqual(l.forward([0,1]).data[0],2/math.sqrt(5))
            with self.assertRaises(ValueError):
                l.inject_vector('x',[1.,1.])

    def test_eviction_and_idle(self):
        for name in BACKENDS:
            l = SynapticTokenLayer(3,backend=name)
            for i,h in enumerate([10.,0.,9.]):
                self.assertEqual(l.alloc(str(i),h),i)
            l.update([1],[1.]*8,1.)
            self.assertEqual(l.alloc('новый'),1)
            self.assertNotIn('1',l.slots)
            self.assertEqual(l.plastic.data[8:16],[0.]*8)
            self.assertEqual((l.gain.data[1],l.heat.data[1],l.obs.data[1]),(1,1,1))
            c = SocialCore(backend=name)
            c.lexicon.settle(['звук'],.7)
            l = c.synaptic
            spy = Mock()
            for _ in range(100):
                heat,norm,gain = l.heat.data[0],math.hypot(*l.plastic.data[:8]),l.gain.data[0]
                c.tick_idle(spy)
                self.assertLess(l.heat.data[0],heat)
                self.assertLess(math.hypot(*l.plastic.data[:8]),norm)
                self.assertEqual(l.gain.data[0],gain)
            spy.assert_not_called()

    def test_invalid_operations_atomic(self):
        for name in BACKENDS:
            l = SynapticTokenLayer(2,backend=name)
            l.alloc('one')
            state = [t.bytes() for t in l.buffers()]
            for ids,x in (([0,1],[0.]*8),([0],[math.nan]*8),([-1],[1.]*8)):
                with self.assertRaises(ValueError):
                    l.update(ids,x,1.)
            with self.assertRaises(ValueError):
                l.decay(-1.,1.)
            with self.assertRaises(ValueError):
                l.inject_vector('bad',[math.inf]*32)
            self.assertEqual(state,[t.bytes() for t in l.buffers()])

    def test_real_turn_and_scale(self):
        for name in BACKENDS:
            c = SocialCore(backend=name)
            f = StructuralInputAdapter().extract('Проверим скрипт')
            query = dict(speaker_id='A',features=f)
            c.process(query)
            self.assertEqual(c.field.token_vector.shape,(40,))
            l = c.synaptic
            i = l.slots['скрипт']
            self.assertEqual(l.obs.data[i],1)
            outcome = c.process(query)
            self.assertIsNotNone(outcome.prev_delta)
            self.assertEqual(l.obs.data[i],2)
            self.assertAlmostEqual(c.lexicon.scalar('скрипт')[0],.25*outcome.prev_delta)
            self.assertAlmostEqual(c.field.token_cosine,c.field.token_vector.data[32])
            old = [t.bytes() for t in l.buffers()]
            scale_brain(c,BrainScale(synaptic_v=2048))
            self.assertEqual(c.lexicon.capacity,2048)
            self.assertTrue(all(t.bytes().startswith(o) for t,o in zip(c.synaptic.buffers(),old)))
            scale_brain(c,BrainScale(synaptic_v=2048,d_core=64,d_plast=16))
            l2 = c.synaptic
            self.assertEqual(l.slots,l2.slots)
            self.assertEqual(list(l2.core[i*64:i*64+32]),list(l.core[i*32:i*32+32]))
            self.assertFalse(any(l2.core[i*64+32:(i+1)*64]))
            self.assertEqual(l2.plastic.data[i*16:i*16+8],l.plastic.data[i*8:i*8+8])
            self.assertEqual(branches(name),{'A':['engage']*2,'B':['silence']*2})

    def test_checkpoint_guards(self):
        c = SocialCore()
        c.synaptic.alloc('one')
        for key,v in [('gain',3.),('core',math.nan),('plastic',2.),('obs',0)]:
            c.save(self.path)
            tensors,meta = c.backend.load(self.path)
            tensors['synaptic.'+key].data[0] = v
            c.backend.save(self.path,tensors,meta)
            with self.assertRaises(ValueError):
                SocialCore.load(self.path)

    @unittest.skipUnless(NATIVE,'build libmara')
    def test_native_migrations(self):
        self.assertEqual(len(migrations()),14)

    @unittest.skipUnless(NATIVE,'build libmara')
    def test_parity(self):
        layers = [SynapticTokenLayer(12,backend=name) for name in BACKENDS]
        for k in range(150):
            for l in layers:
                idx = l.alloc('слово'+str(k%15))
                l.update([idx],[1.,-.7,.3,0.]*2,(-.031 if k%2 else .06))
                l.decay()
            a,b = layers
            self.assertEqual(a.tokens,b.tokens)
            for x,y in zip(a.buffers(),b.buffers()):
                self.assertLessEqual(max(abs(i-j) for i,j in zip(x.data,y.data)),1e-5)
            self.assertEqual(a.forward(a.slots.values()).data[:],b.forward(b.slots.values()).data[:])

    @unittest.skipUnless(TORCH and NATIVE,'optional torch and safetensors')
    def test_external_patch(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file,save_file
        c = SocialCore(backend='cpp')
        i = c.synaptic.inject_vector('audio',[1.]*32)
        c.save(self.path)
        with safe_open(str(self.path),framework='pt') as f:
            meta = f.metadata()
        tensors = load_file(str(self.path))
        x = torch.arange(32,dtype=torch.float32)-7
        tensors['synaptic.core'][i] = x
        save_file(tensors,str(self.path),metadata=meta)
        layer = SocialCore.load(self.path,backend='cpp').synaptic
        self.assertEqual(list(layer.core[:32]),x.tolist())
        self.assertTrue(torch.allclose(torch.tensor(layer.forward('audio').data[:32]),
                                       x/torch.linalg.vector_norm(x)))

    def test_cli(self):
        cmd = [sys.executable,str(ROOT/'social_v10.py'),'--backend','py']
        subprocess.check_output(cmd+['--import-tensors',str(ROOT/'v24/v23.safetensors'),
            '--scale','synaptic_v=2048,d_core=64,d_plast=16','--export-tensors',str(self.path)])
        c = SocialCore.load(self.path)
        self.assertEqual(c.synaptic.d_out,80)
        a,b = list(c.synaptic.slots)[:2]
        out = subprocess.check_output(cmd+['--import-tensors',str(self.path),'--chat'],
                      input=f'/синапсы\n/синапсы {a} {b}\n/выход\n',text=True)
        self.assertIn('||plastic||',out)
        self.assertIn('cos(forward)',out)

    def test_online_core_unchanged_thousands_of_turns(self):
        for name in BACKENDS:
            l = SynapticTokenLayer(2,backend=name)
            slot = l.alloc('проверка')
            fixed = bytes(l.core)
            for k in range(2000):
                l.update([slot],[1.,.5,.25,.125,0.,0.,0.,0.],1. if k%2 else -.97)
            self.assertEqual(bytes(l.core),fixed)
            self.assertLessEqual(math.hypot(*l.plastic.data),1.000001)

    def test_injected_sensor_survive_save(self):
        for name in BACKENDS:
            c = SocialCore(backend=name)
            i = c.synaptic.inject_vector('audio:0',[1.]*32)
            c.synaptic.update([i],[1.]*8,.6)
            before = [t.bytes() for t in c.synaptic.buffers()]
            for path in (self.path,self.path.with_suffix('.json')):
                c.save(path)
                out = SocialCore.load(path,backend=name)
                self.assertEqual(out.synaptic.slots,{'audio:0':i})
                self.assertEqual([t.bytes() for t in out.synaptic.buffers()],before)
