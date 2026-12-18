"""Small, offline byte-level decoder. 0 = EOS, 1 = BOS."""
import argparse
import random
import struct
import torch
from torch import nn
from torch.nn import functional as F

D, H, L, FF, CTX = 128, 4, 3, 256, 128


def rotate(x):
    n = x.shape[-1]
    freq = 10000 ** (-torch.arange(0, n, 2, device=x.device).float() / n)
    phase = torch.arange(x.size(2), device=x.device)[:, None] * freq
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = phase.cos(), phase.sin()
    return torch.stack((a*c - b*s, a*s + b*c), dim=-1).flatten(-2)


def norm(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.att = nn.Parameter(torch.ones(D))
        self.ff = nn.Parameter(torch.ones(D))
        self.qkv = nn.Linear(D, 3*D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, FF*2, bias=False)
        self.down = nn.Linear(FF, D, bias=False)

    def forward(self, x):
        batch, seq, _ = x.shape
        q, k, v = self.qkv(norm(x, self.att)).view(
            batch, seq, 3, H, D//H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape_as(x))
        gate, up = self.up(norm(x, self.ff)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, D)
        self.layers = nn.Sequential(*(Block() for _ in range(L)))
        self.scale = nn.Parameter(torch.ones(D))
        self.head = nn.Linear(D, 256, bias=False)

    def forward(self, tokens):
        return self.head(norm(self.layers(self.emb(tokens)), self.scale))

    def weights(self):
        yield self.emb.weight
        for b in self.layers:
            yield from (b.att, b.qkv.weight, b.out.weight, b.ff, b.up.weight, b.down.weight)
        yield self.scale
        yield self.head.weight

    def checkpoint(self, path, load=False):
        header = struct.pack('<8s5I', b'MINI01', D, H, L, FF, CTX)
        with open(path, 'rb' if load else 'wb') as f, torch.no_grad():
            if load:
                assert f.read(len(header)) == header
            else:
                f.write(header)
            for w in self.weights():
                if load:
                    buf = bytearray(f.read(w.numel()*4))
                    w.copy_(torch.frombuffer(buf, dtype=torch.float32).view_as(w))
                else:
                    f.write(w.detach().cpu().numpy().astype('<f4').tobytes())


def example(rng):
    x = ''.join(rng.choices('abcdefghijklmnopqrstuvwxyz', k=rng.randint(3, 10)))
    op = rng.choice(['copy', 'reverse', 'upper'])
    return f'{op} {x}=', {'copy': x, 'reverse': x[::-1], 'upper': x.upper()}[op]


def train(args):
    rng = random.Random(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('high')
    m = Model().to(args.device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00015)
    for step in range(args.steps):
        inputs, labels = [], []
        for _ in range(64):
            prompt, answer = example(rng)
            seq = [1, *(prompt + answer).encode()]
            inputs.append(seq + [0]*(32-len(seq)))
            labels.append([-100]*len(prompt) + list(answer.encode()) + [0] + [-100]*(32-len(seq)))
        logits = m(torch.tensor(inputs, device=args.device))
        loss = F.cross_entropy(logits.transpose(1, 2), torch.tensor(labels, device=args.device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step % 250 == 0:
            print(step, loss.item(), flush=True)
    print('final loss', loss.item())
    m.checkpoint(args.path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    train(parser.parse_args())
