import sys, torch
sys.path.insert(0, 'code/probes')
import train_msj_k2_sft as T

class Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(16, 16, bias=False)
        self.k_proj = torch.nn.Linear(16, 8, bias=False)
        self.v_proj = torch.nn.Linear(16, 8, bias=False)
        self.o_proj = torch.nn.Linear(16, 16, bias=False)

class Blk(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attn()
        self.gate_proj = torch.nn.Linear(16, 32, bias=False)
        self.up_proj = torch.nn.Linear(16, 32, bias=False)
        self.down_proj = torch.nn.Linear(32, 16, bias=False)
    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)) + self.self_attn.o_proj(x)

class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Blk() for _ in range(2)])
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x

torch.manual_seed(0)
m = M()
targets = {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}
wrapped = T.install_lora(m, targets, 4, 8, 42)
params = T.lora_parameters(m)
n = sum(p.numel() for p in params)
mods = [nm for nm, mod in m.named_modules() if isinstance(mod, T.LoRALinear)]
print('wrapped:', len(wrapped), 'registered:', len(mods), 'trainable params:', n)
assert len(wrapped) == 14 and len(mods) == 14, (len(wrapped), len(mods))
assert n == 2 * 4 * (16+16 + 16+8 + 16+8 + 16+16 + 16+32 + 16+32 + 32+16), 'unexpected param count'
x = torch.randn(2, 5, 16)
y = m(x)
y.sum().backward()
grads = [p.grad is not None and torch.isfinite(p.grad).all().item() for p in params]
print('forward ok, grads finite:', all(grads))
base_frozen = all(not p.requires_grad for nm, p in m.named_parameters() if 'lora_' not in nm)
print('base frozen:', base_frozen)
st = T.get_lora_state(m)
with torch.no_grad():
    for v in st.values():
        v['A'].zero_(); v['B'].zero_()
T.set_lora_state(m, st)
st2 = T.get_lora_state(m)
print('state roundtrip:', all(torch.equal(st[k]['A'], st2[k]['A']) for k in st))
print('UNITTEST_PASS')
