"""Run after build_libmara.py. No test dependencies needed."""
import json
import math
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from eval_v23 import fixture
from mara import BrainScale, SocialCore, SynapticTokenLayer, scale_brain
from mara.snapshot import pack, encode
from eval_v20 import ask

ROOT = Path(__file__).resolve().parent


def cycles(backend, n=1000):
    layer = SynapticTokenLayer(2048,64,16,backend=backend,seed=42)
    # Outside timing: fill the entire vocabulary, not just the accessed rows.
    for i in range(layer.capacity):
        layer.alloc(f'слово{i}')
    ids = list(range(0,2048,128))
    ctx = [1.,.5,.25,-1.]+[.125]*12
    start = perf_counter()
    for k in range(n):
        layer.forward(ids)
        layer.update(ids,ctx,.17 if k%3 else -.24)
        layer.decay(.995,.99)
    elapsed = perf_counter()-start
    return elapsed,layer


def migrations():
    versions = {}
    with TemporaryDirectory() as tmp:
        for source in [fixture(i) for i in range(11,23)] + [
                ROOT/'v24/v23.json',ROOT/'v24/v23.safetensors']:
            c = SocialCore.load(source,backend='cpp')
            state = encode(pack(c))
            for ext in ('safetensors','json'):
                p = Path(tmp)/('restored.'+ext)
                c.save(p)
                c = SocialCore.load(p,backend='py')
                assert state == encode(pack(c)),source
            versions[str(source.relative_to(ROOT))] = len(c.synaptic.slots)
    return versions


def branches(backend):
    result = {}
    for profile in 'AB':
        outcomes = []
        for scale in (BrainScale(), BrainScale(synaptic_v=2048,d_core=64,d_plast=16)):
            c = SocialCore.load(ROOT/f'v21/{profile}.json',backend=backend)
            scale_brain(c,scale)
            c.field.energy = .5
            ask(c,'Сверим показания','new')
            outcomes.append(c.field.last_action)
        result[profile] = outcomes
    return result


def divergence(backend):
    clones = [SynapticTokenLayer(backend=backend,seed=42) for _ in range(2)]
    for l,d in zip(clones,(.4,-.25)):
        l.alloc('скрипт')
        l.alloc('пример')
        for _ in range(16):
            l.update([0],[1.,.5,0.,0.,0.,0.,0.,0.],d)
    assert bytes(clones[0].core)==bytes(clones[1].core)
    def cosine(ids):
        x,y = [l.forward(ids).data for l in clones]
        return sum(a*b for a,b in zip(x,y))
    return dict(single=cosine([0]),mixed=cosine([0,1]),
                gain=[l.gain.data[0] for l in clones])


if __name__=='__main__':
    times = {'py':[], 'cpp':[]}
    for attempt in range(3):
        for backend in (('py','cpp') if attempt%2 else ('cpp','py')):
            elapsed,layer = cycles(backend)
            times[backend].append(elapsed)
            if backend=='py':
                py = layer
            else:
                cpp = layer
    errors = {name:max(abs(x-y) for x,y in zip(a.data,b.data))
              for name,a,b in zip(py.names,py.buffers(),cpp.buffers())}
    assert max(errors.values())<=1e-5
    result = dict(seconds=times,median_speedup=median(times['py'])/median(times['cpp']),
                  python=platform.python_version(),machine=platform.machine(),
                  cycles=1000,V=2048,d_core=64,d_plast=16,tokens=16,
                  max_error=errors,divergence=divergence('cpp'),
                  branches=branches('cpp'),migrated=migrations())
    print(json.dumps(result,indent=2,ensure_ascii=False))
