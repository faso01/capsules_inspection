# -*- coding: utf-8 -*-
"""Prova esplorativa DefectFill (modifica 9): reimplementazione di DefectFill (Song et al., CVPR 2025), il cui codice
non e' pubblico, con diffusers + peft. Un modello (LoRA) per tipo di difetto, addestrato SOLO su capsule vere delle
sessioni di addestramento (riferimenti/<tipo>/ di prepara_df.py).
Dall'articolo (appendice A): Stable Diffusion 2 inpainting; LoRA rango 8, dropout 0,1, alpha 16 sugli strati di
attenzione della UNet e sul codificatore del testo; lr 2e-4 (UNet) e 4e-5 (testo), 100 passi di riscaldamento lineare;
2000 passi, batch 4; perdite 0,5 L_def + 0,2 L_obj + 0,05 L_attn, alpha = 0,3; aumento: ridimensiona 1,0-1,125 e ritaglia.
Scelte nostre (l'articolo non le dice): 512 px; batch 4 = 1 x 4 accumuli di gradiente (la 2080 Ti ha 11 GB); 30 riquadri
casuali di lato 3-20% per L_obj; la parola nuova [V*] e' "sks"; prompt "A photo of sks" (difetto) e
"A detergent pod with sks" (oggetto); mappa di attenzione = media delle mappe di sks negli strati di cross-attention del
decoder, portate a 64x64; AdamW, weight decay 1e-2; fp16 misto con GradScaler.
Uso: python addestra_df.py --modello <sd2-inpainting> --dati dati_df --tipo blu_rotta --out modelli_df [--passi 2000]"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--modello", required=True); ap.add_argument("--dati", required=True); ap.add_argument("--tipo", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--passi", type=int, default=2000); ap.add_argument("--accumula", type=int, default=4)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--risoluzione", type=int, default=512)
ap.add_argument("--senza-checkpoint", action="store_true")
a = ap.parse_args()

from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model_state_dict

PAROLA, P_DIF, P_OGG = "sks", "A photo of sks", "A detergent pod with sks"
L_DEF, L_OBJ, L_ATT, ALFA = 0.5, 0.2, 0.05, 0.3
LR_UNET, LR_TESTO, RISCALDA = 2e-4, 4e-5, 100
dev = "cuda" if torch.cuda.is_available() else "cpu"   # cpu solo per il collaudo di Claude
MEZZA = torch.float16 if dev == "cuda" else torch.float32
AMP = torch.float16 if dev == "cuda" else torch.bfloat16
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
R = a.risoluzione

# ---- dati ----
cart = Path(a.dati) / "riferimenti" / a.tipo
coppie = []
for p in sorted(cart.glob("*.jpg")):
    img = np.asarray(Image.open(p).convert("RGB").resize((R, R), Image.LANCZOS))
    msk = (np.asarray(Image.open(p.with_name(p.stem + "_mask.png")).convert("L").resize((R, R), Image.NEAREST)) > 127)
    coppie.append((img, msk))
assert coppie, f"nessun riferimento in {cart}"
print(f"{a.tipo}: {len(coppie)} riferimenti", flush=True)


def esempio():
    img, msk = random.choice(coppie)
    s = random.uniform(1.0, 1.125); n = int(round(R * s))
    im = Image.fromarray(img).resize((n, n), Image.LANCZOS); mk = Image.fromarray(msk.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)
    x0, y0 = random.randint(0, n - R), random.randint(0, n - R)
    im = np.asarray(im)[y0:y0 + R, x0:x0 + R]; mk = np.asarray(mk)[y0:y0 + R, x0:x0 + R] > 127
    x = torch.from_numpy(im).permute(2, 0, 1).float() / 127.5 - 1
    return x[None], torch.from_numpy(mk).float()[None, None]


def riquadri_casuali(n=30, lmin=0.03, lmax=0.20):
    m = torch.zeros(1, 1, R, R)
    for _ in range(n):
        w, h = int(R * random.uniform(lmin, lmax)), int(R * random.uniform(lmin, lmax))
        x, y = random.randint(0, R - w), random.randint(0, R - h)
        m[..., y:y + h, x:x + w] = 1
    return m


# ---- modelli ----
tok = CLIPTokenizer.from_pretrained(a.modello, subfolder="tokenizer")
testo = CLIPTextModel.from_pretrained(a.modello, subfolder="text_encoder", torch_dtype=MEZZA).to(dev)
vae = AutoencoderKL.from_pretrained(a.modello, subfolder="vae").to(dev)   # fp32: solo codifica, senza gradiente
unet = UNet2DConditionModel.from_pretrained(a.modello, subfolder="unet", torch_dtype=MEZZA).to(dev)
sched = DDPMScheduler.from_pretrained(a.modello, subfolder="scheduler")
for mod in (testo, vae, unet):
    mod.requires_grad_(False)
unet.add_adapter(LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, init_lora_weights="gaussian",
                            target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
testo.add_adapter(LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, init_lora_weights="gaussian",
                             target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]))
par_u = [p for p in unet.parameters() if p.requires_grad]; par_t = [p for p in testo.parameters() if p.requires_grad]
for p in par_u + par_t:
    p.data = p.data.float()
if not a.senza_checkpoint:
    unet.enable_gradient_checkpointing()
unet.train(); testo.train()   # dropout dei LoRA (0,1) attivo
print(f"parametri addestrati: UNet {sum(p.numel() for p in par_u):,}, testo {sum(p.numel() for p in par_t):,}", flush=True)


def ids(prompt):
    return tok(prompt, padding="max_length", max_length=min(tok.model_max_length, 77), truncation=True, return_tensors="pt").input_ids.to(dev)


id_dif, id_ogg = ids(P_DIF), ids(P_OGG)
tok_parola = tok(PAROLA, add_special_tokens=False).input_ids
assert len(tok_parola) == 1, f"'{PAROLA}' non e' un solo token: {tok_parola}"
pos = (id_dif[0] == tok_parola[0]).nonzero()
assert len(pos) == 1, "token della parola non trovato nel prompt"
POS = int(pos[0])


# ---- mappe di attenzione di "sks" nel decoder ----
class Raccolta:
    attivo = False
    mappe = []


class ProcAttn:
    """Come AttnProcessor (non fuso), ma tiene la colonna di "sks" delle probabilita' di attenzione."""
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        residuo = hidden_states
        nd = hidden_states.ndim
        if nd == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        bs, sl, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        attention_mask = attn.prepare_attention_mask(attention_mask, sl, bs)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        q = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        k = attn.head_to_batch_dim(attn.to_k(encoder_hidden_states)); v = attn.head_to_batch_dim(attn.to_v(encoder_hidden_states))
        q = attn.head_to_batch_dim(q)
        prob = attn.get_attention_scores(q, k, attention_mask)
        if Raccolta.attivo:
            Raccolta.mappe.append(prob[:, :, POS].float())   # (b*teste, h*w)
        hidden_states = attn.batch_to_head_dim(torch.bmm(prob, v))
        hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
        if nd == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            hidden_states = hidden_states + residuo
        return hidden_states / attn.rescale_output_factor


proc = {}
for nome in unet.attn_processors.keys():
    proc[nome] = ProcAttn() if (nome.startswith("up_blocks") and "attn2" in nome) else AttnProcessor2_0()
unet.set_attn_processor(proc)

opt = torch.optim.AdamW([{"params": par_u, "lr": LR_UNET}, {"params": par_t, "lr": LR_TESTO}], weight_decay=1e-2)
lr_base = [LR_UNET, LR_TESTO]
scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
sf = vae.config.scaling_factor
pred_v = sched.config.prediction_type == "v_prediction"
print(f"prediction_type {sched.config.prediction_type}; posizione di '{PAROLA}' nel prompt: {POS}", flush=True)


@torch.no_grad()
def codifica(x):
    return vae.encode(x.to(dev)).latent_dist.sample() * sf


def passo_unet(lat, rumore, t, mask, img, prompt_ids, raccogli):
    noisy = sched.add_noise(lat, rumore, t)
    mlat = F.interpolate(mask.to(dev), size=lat.shape[-2:], mode="nearest")
    mimg = codifica(img * (1 - mask))
    Raccolta.attivo, Raccolta.mappe = raccogli, []
    with torch.autocast(dev, dtype=AMP):
        emb = testo(prompt_ids)[0]
        pred = unet(torch.cat([noisy, mlat, mimg], 1).to(MEZZA), t, emb).sample
    Raccolta.attivo = False
    target = sched.get_velocity(lat, rumore, t) if pred_v else rumore
    return pred.float(), target, mlat


t0 = time.time(); storia = []
micro = a.passi * a.accumula
for i in range(micro):
    passo = i // a.accumula
    for g, lb in zip(opt.param_groups, lr_base):
        g["lr"] = lb * min(1.0, (passo + 1) / RISCALDA)
    x, M = esempio()
    lat = codifica(x); rumore = torch.randn_like(lat)
    t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev).long()
    # L_def + L_attn: maschera = difetto, prompt del difetto
    pred, target, mlat = passo_unet(lat, rumore, t, M, x, id_dif, True)
    l_def = (((pred - target) ** 2) * mlat).sum() / (mlat.sum() * pred.shape[1] + 1e-6)
    mappe = []
    for mp in Raccolta.mappe:
        n = int(math.isqrt(mp.shape[1])); teste = mp.shape[0]
        mappe.append(F.interpolate(mp.mean(0, keepdim=True).view(1, 1, n, n), size=mlat.shape[-2:], mode="bilinear", align_corners=False))
    l_att = ((torch.stack(mappe).mean(0) - mlat) ** 2).mean()
    # due backward separati (difetto, poi oggetto): in memoria c'e' un solo grafo alla volta
    scaler.scale((L_DEF * l_def + L_ATT * l_att) / a.accumula).backward()
    if i == 0:   # i gradienti arrivano davvero ai LoRA (anche attraverso il gradient checkpointing)?
        nz = lambda ps: sum(int(p.grad is not None and bool(p.grad.abs().sum() > 0)) for p in ps)
        su = [p for n, p in unet.named_parameters() if p.requires_grad and "up_blocks" in n and "attn2" in n]
        print(f"controllo gradienti: LoRA UNet con gradiente {nz(par_u)}/{len(par_u)}, nel decoder attn2 {nz(su)}/{len(su)}, "
              f"testo {nz(par_t)}/{len(par_t)}", flush=True)
        assert nz(su) > 0 and nz(par_t) > 0, "i gradienti non arrivano ai LoRA: fermo tutto"
    # L_obj: maschera = riquadri casuali, prompt dell'oggetto, peso M' = M + alfa (1 - M)
    Mr = riquadri_casuali()
    pred2, target2, _ = passo_unet(lat, rumore, t, Mr, x, id_ogg, False)
    peso = mlat + ALFA * (1 - mlat)
    l_obj = (((pred2 - target2) ** 2) * peso).sum() / (peso.sum() * pred2.shape[1])
    scaler.scale(L_OBJ * l_obj / a.accumula).backward()
    if i == 0:
        if dev == "cuda":
            print(f"memoria GPU di picco dopo il primo passo: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    if (i + 1) % a.accumula == 0:
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(par_u + par_t, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        storia.append((l_def.item(), l_obj.item(), l_att.item()))
        if (passo + 1) % 50 == 0 or passo == 0:
            m = np.mean(storia[-50:], axis=0); s = (time.time() - t0) / (passo + 1)
            print(f"passo {passo + 1}/{a.passi}  L_def {m[0]:.4f}  L_obj {m[1]:.4f}  L_attn {m[2]:.4f}  "
                  f"{s:.2f} s/passo, mancano {s * (a.passi - passo - 1) / 60:.0f} min", flush=True)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
torch.save({"unet": get_peft_model_state_dict(unet), "testo": get_peft_model_state_dict(testo),
            "config": dict(tipo=a.tipo, riferimenti=len(coppie), passi=a.passi, accumula=a.accumula, seed=a.seed, risoluzione=R,
                           parola=PAROLA, prompt_difetto=P_DIF, prompt_oggetto=P_OGG, pesi=[L_DEF, L_OBJ, L_ATT], alfa=ALFA,
                           lr=[LR_UNET, LR_TESTO], lora=dict(r=8, alpha=16, dropout=0.1))}, out / f"{a.tipo}.pt")
(out / f"{a.tipo}_perdite.json").write_text(json.dumps(storia))
print(f"{a.tipo}: finito in {(time.time() - t0) / 60:.1f} min -> {out / (a.tipo + '.pt')}", flush=True)
