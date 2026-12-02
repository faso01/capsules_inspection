"""Segmentatore della bolla: piccola U-Net addestrata da zero sui ritagli delle capsule."""
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

IN = 96    # lato del ritaglio in ingresso alla rete


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(s, c=(12, 24, 48, 64)):
        super().__init__()
        s.d1, s.d2, s.d3, s.d4 = cbr(3, c[0]), cbr(c[0], c[1]), cbr(c[1], c[2]), cbr(c[2], c[3])
        s.u3, s.u2, s.u1 = cbr(c[3] + c[2], c[2]), cbr(c[2] + c[1], c[1]), cbr(c[1] + c[0], c[0])
        s.out = nn.Conv2d(c[0], 1, 1)

    def forward(s, x):
        d1 = s.d1(x); d2 = s.d2(F.max_pool2d(d1, 2)); d3 = s.d3(F.max_pool2d(d2, 2)); d4 = s.d4(F.max_pool2d(d3, 2))
        up = lambda a, b: F.interpolate(a, size=b.shape[2:], mode='bilinear', align_corners=False)
        u3 = s.u3(torch.cat([up(d4, d3), d3], 1)); u2 = s.u2(torch.cat([up(u3, d2), d2], 1))
        u1 = s.u1(torch.cat([up(u2, d1), d1], 1))
        return s.out(u1)


def to_input(crop_bgr):
    """Ritaglio BGR -> tensore normalizzato per canale sul ritaglio stesso (compensa la luce della foto)."""
    x = cv2.resize(crop_bgr, (IN, IN), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = (x - x.reshape(-1, 3).mean(0)) / (x.reshape(-1, 3).std(0) + 1e-3)
    return x


def augment(img, mask, rng):
    """Stessa trasformazione geometrica a ritaglio e maschera; luce e colore solo al ritaglio."""
    S = img.shape[0]
    M = cv2.getRotationMatrix2D((S / 2, S / 2), rng.uniform(0, 360), rng.uniform(0.9, 1.1))
    M[:, 2] += rng.uniform(-0.05, 0.05, 2) * S
    img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(mask, M, (S, S), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    if rng.random() < .5: img, mask = img[:, ::-1], mask[:, ::-1]
    img = img.astype(np.float32) * rng.uniform(0.8, 1.2, 3)[None, None] * rng.uniform(0.75, 1.25)
    img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.8, 1.25)
    if rng.random() < .3: img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.ascontiguousarray(img.clip(0, 255).astype(np.uint8)), np.ascontiguousarray(mask)


def train(crops, masks, epochs=60, bs=16, seed=0, log=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = UNet(); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    n = len(crops); steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.15)
    for ep in range(epochs):
        net.train(); tot = 0
        for i in range(0, n, bs):
            xs, ys = [], []
            idx = rng.permutation(n)[:bs]
            for j in idx:
                c, m = augment(crops[j], masks[j], rng)
                xs.append(to_input(c)); ys.append(cv2.resize(m, (IN, IN), interpolation=cv2.INTER_NEAREST) > 127)
            x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2); y = torch.from_numpy(np.stack(ys)[:, None].astype(np.float32))
            p = net(x); pr = torch.sigmoid(p)
            dice = 1 - (2 * (pr * y).sum((1, 2, 3)) + 1) / (pr.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(p, y) + dice.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        if log and (ep % 10 == 9 or ep == epochs - 1): log(f'  epoca {ep + 1}: loss {tot / ((n + bs - 1) // bs):.3f}')
    return net


@torch.no_grad()
def predict(net, crops, tta=True):
    """Probabilita' della bolla per pixel (IN x IN), media su 4 orientamenti."""
    net.eval(); out = []
    for i in range(0, len(crops), 32):
        x = torch.from_numpy(np.stack([to_input(c) for c in crops[i:i + 32]])).permute(0, 3, 1, 2)
        p = torch.sigmoid(net(x))
        if tta:
            p = p + torch.flip(torch.sigmoid(net(torch.flip(x, [3]))), [3])
            p = p + torch.flip(torch.sigmoid(net(torch.flip(x, [2]))), [2])
            p = p + torch.rot90(torch.sigmoid(net(torch.rot90(x, 1, [2, 3]))), -1, [2, 3])
            p = p / 4
        out.append(p[:, 0].numpy())
    return np.concatenate(out)


def mask_from_prob(p, thr=0.5, min_frac=0.01):
    """Soglia, poi tiene le componenti connesse non trascurabili (piu' bolle possibili)."""
    m = (p > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= min_frac * m.size:
            keep[lab == k] = 1
    return keep
