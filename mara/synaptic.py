"""Bounded token SoA. IDs remain stable until their slot is evicted."""
from ctypes import byref, memmove
from hashlib import blake2b
import math

from .tensor_backend import Backend, F, I, SynapticRaw, Tensor, check


def f32(x):
    x = F(x).value
    if not math.isfinite(x):
        raise ValueError('expected finite F32')
    return x


def project(token, width, seed):
    """Signed feature hashing, Unicode trigrams and a light Russian stem."""
    word = token.casefold().replace('ё', 'е')
    stem = word
    for suffix in ('иями','ами','ями','ого','ему','ать','ить','ов','ом','ам','ах','ый','ая','ое','ые','а','ы','и','у','е','я'):
        if word.endswith(suffix) and len(word)-len(suffix)>=3:
            stem = word[:-len(suffix)]
            break
    padded = '^'+word+'$'
    grams = [padded[i:i+3] for i in range(len(word))] + ['#'+stem]*2
    v = [0.]*width
    for g in grams:
        code = int.from_bytes(blake2b(f'{seed}:{g}'.encode(),digest_size=8).digest(),'little')
        v[(code>>1)%width] += 1 if code & 1 else -1
    if not any(v):
        v[0] = 1
    return v


class SynapticTokenLayer:
    names = ('core','plastic','gain','heat','obs')

    def __init__(self, synaptic_v=500, d_core=32, d_plast=8, *, backend='auto',
                 seed=0, plastic_max_norm=1.):
        if any(type(n) is not int or n<1 for n in (synaptic_v,d_core,d_plast)):
            raise ValueError('invalid synaptic dimensions')
        if synaptic_v>1_000_000 or synaptic_v*(d_core+d_plast+3)>2**26:
            raise ValueError('synaptic allocation too large')
        self.backend = backend if isinstance(backend,Backend) else Backend(backend)
        self.seed = seed
        self.capacity, self.d_core, self.d_plast = synaptic_v,d_core,d_plast
        self.plastic_max_norm = f32(plastic_max_norm)
        if not 0 < self.plastic_max_norm <= F(1e30).value:
            raise ValueError('invalid norm bound')
        make = self.backend.tensor
        self._core = make((synaptic_v,d_core))
        self.plastic = make((synaptic_v,d_plast))
        self.gain = make((synaptic_v,))
        self.heat = make((synaptic_v,))
        self.obs = make((synaptic_v,),dtype='I32')
        self._raw = SynapticRaw(*(t.raw for t in self.buffers()),self.plastic_max_norm)
        self.on_evict = None
        self.slots = {}
        self.tokens = [None]*synaptic_v
        self.last_delta_w = 0.0

    def buffers(self):
        return self._core,self.plastic,self.gain,self.heat,self.obs

    @property
    def core(self):
        return memoryview(self._core.data).cast('B').cast('f').toreadonly()

    @property
    def d_out(self):
        return self.d_core+self.d_plast

    def _vector(self, data, dim):
        if isinstance(data,Tensor):
            if data.shape!=(dim,) or data.dtype!='F32':
                raise ValueError('expected F32 vector')
            return data
        # Python-owned aligned arguments avoid extra create/free FFI calls.
        return Tensor(self.backend,(dim,),'F32',data,local=True)

    def _ids(self, ids):
        if isinstance(ids,str):
            ids = (self.slots[ids],)
        ids = tuple(ids)
        if any(type(i) is not int or not 0<=i<self.capacity for i in ids):
            raise ValueError('invalid slot')
        if self.backend.lib:
            return (I*len(ids))(*ids)
        if any(not self.obs.data[i] for i in ids):
            raise ValueError('unallocated slot')
        return ids

    def inject_vector(self, token, vector, init_heat=1.):
        if not isinstance(token,str) or not token or token in self.slots:
            raise ValueError('expected a new token')
        heat = f32(init_heat)
        if heat<0:
            raise ValueError('negative heat')
        x = self._vector(vector,self.d_core)
        if self.backend.lib:
            slot = I()
            check(self.backend.lib.mara_synaptic_alloc(self._raw,x.raw,heat,byref(slot)))
            i = slot.value
        else:
            norm = self.backend.l2_norm(x)
            i = next((k for k,n in enumerate(self.obs.data) if not n),None)
            if i is None:
                i = min(range(self.capacity),key=self.heat.data.__getitem__)
            d,p = self.d_core,self.d_plast
            self._core.data[i*d:(i+1)*d] = norm.data[:]
            self.plastic.data[i*p:(i+1)*p] = [0.]*p
            self.gain.data[i], self.heat.data[i], self.obs.data[i] = 1.,heat,1
        if self.tokens[i] is not None:
            del self.slots[self.tokens[i]]
            if self.on_evict:
                self.on_evict(self.tokens[i])
        self.tokens[i] = token
        self.slots[token] = i
        self.last_delta_w = min(2.0, self.last_delta_w + 0.20)
        return i

    def alloc(self, token, init_heat=1.):
        if token in self.slots:
            return self.slots[token]
        return self.inject_vector(token,project(token,self.d_core,self.seed),init_heat)

    def forward(self, slot_ids):
        ids = self._ids(slot_ids)
        out = Tensor(self.backend,(self.d_out,),'F32',local=True)
        if self.backend.lib:
            check(self.backend.lib.mara_synaptic_forward(self._raw,ids,len(ids),out.raw))
            return out
        sums = [0.]*self.d_out
        for i in ids:
            j = 0
            for matrix,d in ((self._core,self.d_core),(self.plastic,self.d_plast)):
                for v in matrix.data[i*d:(i+1)*d]:
                    sums[j] += v*self.gain.data[i]
                    j += 1
        if ids:
            out.data[:] = [x/len(ids) for x in sums]
        return self.backend.l2_norm(out)

    def update(self, slot_ids, state_ctx, prev_delta, lr_plast=.25, lr_gain=.05):
        raw_ids = (self.slots[slot_ids],) if isinstance(slot_ids, str) else tuple(slot_ids)
        ids = self._ids(raw_ids)
        x = self._vector(state_ctx,self.d_plast)
        delta,lr,eta = map(f32,(prev_delta,lr_plast,lr_gain))
        if min(lr,eta)<0:
            raise ValueError('negative learning rate')
        p_dim = self.d_plast
        before = [
            (list(self.plastic.data[idx*p_dim:(idx+1)*p_dim]), float(self.gain.data[idx]))
            for idx in raw_ids
        ]
        if self.backend.lib:
            check(self.backend.lib.mara_synaptic_update(self._raw,ids,len(ids),x.raw,delta,lr,eta))
        else:
            if not all(map(math.isfinite,x.data)):
                raise ValueError('non-finite context')
            for i in ids:
                start = i*self.d_plast
                row = [self.plastic.data[start+j]+lr*delta*v for j,v in enumerate(x.data)]
                norm = math.sqrt(sum(v*v for v in row))
                if norm>self.plastic_max_norm:
                    row = [v*(self.plastic_max_norm/norm) for v in row]
                self.plastic.data[start:start+self.d_plast] = row
                mag = abs(delta)
                effect = mag if mag>F(.02).value else (-.1 if self.obs.data[i]>=4 else 0.)
                self.gain.data[i] = max(.1,min(2.5,self.gain.data[i]+eta*effect))
                self.heat.data[i] = min(1e30,self.heat.data[i]+1.+mag)
                self.obs.data[i] = min(2**31-1,self.obs.data[i]+1)
        if raw_ids:
            dw_sum = 0.0
            for idx, (old_row, old_g) in zip(raw_ids, before):
                new_row = self.plastic.data[idx*p_dim:(idx+1)*p_dim]
                dw_sum += math.hypot(*(a - b for a, b in zip(new_row, old_row))) + abs(
                    float(self.gain.data[idx]) - old_g
                )
            self.last_delta_w += dw_sum / len(raw_ids)

    def weight_norm_mean(self):
        if not self.slots:
            return 0.0
        p_dim = self.d_plast
        total = 0.0
        for idx in self.slots.values():
            row = self.plastic.data[idx*p_dim:(idx+1)*p_dim]
            total += math.hypot(*row) + abs(float(self.gain.data[idx]) - 1.0)
        return total / len(self.slots)

    def decay(self,gamma_heat=.995,gamma_plastic=.99):
        self.last_delta_w = 0.0
        gh,gp = map(f32,(gamma_heat,gamma_plastic))
        if not (0<=gh<=1 and 0<=gp<=1):
            raise ValueError('invalid decay')
        if self.backend.lib:
            check(self.backend.lib.mara_synaptic_decay(self._raw,gh,gp))
            return
        for buf,g in ((self.heat.data,gh),(self.plastic.data,gp)):
            for i in range(len(buf)):
                buf[i] *= g

    def resized(self,v,d,p):
        if v<self.capacity or d<self.d_core or p<self.d_plast:
            raise ValueError('synaptic resize only supports growth')
        if (v,d,p)==(self.capacity,self.d_core,self.d_plast):
            return self
        out = type(self)(v,d,p,backend=self.backend,seed=self.seed,
                         plastic_max_norm=self.plastic_max_norm)
        out.slots.update(self.slots)
        out.tokens[:self.capacity] = self.tokens
        for src,dst in zip(self.buffers(),out.buffers()):
            a,b = src.size//self.capacity,dst.size//v
            for i in self.slots.values():
                dst.data[i*b:i*b+a] = src.data[i*a:i*a+a]
        # Padding preserves unit rows exactly. Reproject only non-unit
        # external patches when the identity dimension changes.
        if d != self.d_core:
            for i in out.slots.values():
                row = out._core.data[i*d:(i+1)*d]
                norm = math.hypot(*row)
                if abs(norm-1.)>1e-6:
                    out._core.data[i*d:(i+1)*d] = ([x/norm for x in row]
                                                   if norm>=1e-8 else [0.]*d)
        return out

    def manifest(self, include_values):
        block = dict(version=24, max_norm=self.plastic_max_norm,
                     slots=[[i,t] for i,t in enumerate(self.tokens) if t is not None])
        if include_values:
            block['rows'] = [
                [list(self.core[i*self.d_core:(i+1)*self.d_core]),
                 self.plastic.data[i*self.d_plast:(i+1)*self.d_plast],
                 self.gain.data[i], self.heat.data[i], self.obs.data[i]]
                for i,_ in block['slots']]
        return block

    def migrate(self, entries):
        for token,e in entries.items():
            i = self.alloc(token,e.heat)
            self.plastic.data[i*self.d_plast] = max(-1.,min(1.,e.expected_delta))
            self.obs.data[i] = min(2**31-1,e.hits)

    def restore(self, block, tensors=None):
        def require(ok):
            if not ok:
                raise ValueError('invalid synaptic checkpoint')
        keys = {'version','max_norm','slots'}
        if tensors is None:
            keys.add('rows')
        require(type(block) is dict and set(block)==keys and block['version']==24)
        slots = block['slots']
        require(type(slots) is list and len(slots)<=self.capacity)
        bound = block['max_norm']
        require(type(bound) in (int,float) and 0<f32(bound)<=F(1e30).value)
        self._raw.max_norm = self.plastic_max_norm = f32(bound)
        if tensors is None:
            require(type(block['rows']) is list and len(block['rows'])==len(slots))
        else:
            for name,dst in zip(self.names,self.buffers()):
                src = tensors.pop('synaptic.'+name)
                require(src.shape==dst.shape and src.dtype==dst.dtype)
                memmove(dst.raw.data,src.raw.data,src.size*4)
        for j,(i,t) in enumerate(slots):
            require(type(i) is int and 0<=i<self.capacity and self.tokens[i] is None)
            require(type(t) is str and t and t not in self.slots)
            self.slots[t] = i
            self.tokens[i] = t
            if tensors is None:
                core,plastic,g,h,n = block['rows'][j]
                require(type(n) is int and 0<n<2**31)
                for row,dst,d in ((core,self._core,self.d_core),(plastic,self.plastic,self.d_plast)):
                    require(type(row) is list and len(row)==d and all(type(x) in (int,float) for x in row))
                    dst.data[i*d:(i+1)*d] = row
                require(type(g) in (int,float) and type(h) in (int,float))
                self.gain.data[i],self.heat.data[i],self.obs.data[i] = g,h,n
        for i,t in enumerate(self.tokens):
            if t is None:
                continue
            core = self.core[i*self.d_core:(i+1)*self.d_core]
            plastic = self.plastic.data[i*self.d_plast:(i+1)*self.d_plast]
            # Preserve external F32 core edits verbatim. Only alloc normalizes inputs.
            require(all(math.isfinite(x) for x in core))
            require(math.hypot(*plastic)<=self.plastic_max_norm*(1+1e-6))
            require(.1<=self.gain.data[i]<=2.5 and self.obs.data[i]>0)
            require(0<=self.heat.data[i]<math.inf)
        # Never revive ghost slots from padded storage.
        start = 0
        for end in sorted(self.slots.values())+[self.capacity]:
            if end>start:
                for buf in self.buffers():
                    width = buf.size//self.capacity
                    raw = memoryview(buf.data).cast('B')
                    require(not any(raw[4*start*width:4*end*width]))
            start = end+1
