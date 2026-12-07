"""Offline watermark generation, robustness evaluation and empirical governance bridge."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import io
import os
import tarfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
CACHE = ROOT / 'cache' / 'hf'
os.environ.update(HF_HOME=str(CACHE), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageFilter
from scipy.io import loadmat
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

DEVICE = 'cuda'
REPO = 'Qwen/Qwen2.5-0.5B-Instruct'
SEED = 42


class KGW(LogitsProcessor):
    """Exact fixed-cardinality KGW green list, previous-token seeding."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.size = vocab // 4
        self.green_rate = self.size / vocab
        self.generator = torch.Generator(device=DEVICE)

    @lru_cache(maxsize=512)
    def green_mask(self, previous):
        self.generator.manual_seed((15485863 * previous) % (2**64 - 1))
        selected = torch.randperm(self.vocab, device=DEVICE, generator=self.generator)[:self.size]
        mask = torch.zeros(self.vocab, device=DEVICE, dtype=torch.bool)
        mask[selected] = True
        return mask

    def __call__(self, ids, scores):
        masks = torch.stack([self.green_mask(i) for i in ids[:, -1].tolist()])
        return scores + 2.0 * masks

    def score(self, rows):
        # Reuse each permutation once per scoring condition; ignore repeated bigrams.
        pairs = [list(dict.fromkeys(zip(row[:-1], row[1:]))) for row in rows]
        by_previous = {}
        for row_index, row_pairs in enumerate(pairs):
            for prev, token in row_pairs:
                by_previous.setdefault(prev, []).append((row_index, token))
        values = []
        row_ids = []
        for prev, entries in by_previous.items():
            indexes, tokens = zip(*entries)
            values.append(self.green_mask(prev)[list(tokens)])
            row_ids.extend(indexes)
        counts = np.bincount(row_ids, weights=torch.cat(values).cpu().numpy(), minlength=len(rows))
        n = np.array([len(p) for p in pairs])
        expected = n * self.green_rate
        z = (counts - expected) / np.sqrt(np.maximum(n, 1) * self.green_rate * (1 - self.green_rate))
        return z, n


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def text_experiment():
    began = time.perf_counter()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tokenizer = AutoTokenizer.from_pretrained(REPO, cache_dir=CACHE, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(REPO, cache_dir=CACHE, local_files_only=True,
                                                dtype=torch.float16, attn_implementation='sdpa').to(DEVICE).eval()
    watermark = KGW(model.config.vocab_size)
    topics = ('urban trees; renewable energy; ancient pottery; coral reefs; musical instruments; '
              'public libraries; astronomical observation; bicycle design; soil conservation; '
              'bread making; mountain weather; optical illusions; migratory birds; city planning; '
              'computer graphics; ocean currents; paper recycling; open source software; '
              'historical maps; insect pollination; the water cycle; ceramics; astronomy education; '
              'public parks; documentary filmmaking; wetland ecology').split('; ')
    angles = ('introduce the topic to a curious teenager; explain a common misconception; describe a practical example; '
              'explain the underlying science; compare past and present practices; explain how specialists measure change; '
              'describe a classroom activity; describe a real-world application').split('; ')
    formats = ('a short magazine article', 'an accessible explanatory essay')
    prompts = [f'Write {style} on {topic}. Specifically, {angle}. Use clear English in a continuous '
               'passage of at least 180 words, with concrete details.'
               for topic in topics for angle in angles for style in formats]
    assert len(prompts) == 416
    def chat(prompt):
        return tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                             add_generation_prompt=True)

    @torch.inference_mode()
    def generate(requests, label, marked=False, rewrite=False):
        output = []
        prefix = []
        for start in range(0, len(requests), 32):
            batch = requests[start:start + 32]
            enc = tokenizer(batch, padding=True, add_special_tokens=False, return_tensors='pt').to(DEVICE)
            options = dict(max_new_tokens=128, min_new_tokens=1 if rewrite else 128, do_sample=True,
                           top_p=0.9, top_k=50, temperature=0.65 if rewrite else 0.85,
                           pad_token_id=tokenizer.pad_token_id)
            if marked:
                options['logits_processor'] = LogitsProcessorList([watermark])
            result = model.generate(**enc, **options)[:, enc.input_ids.shape[1]:].cpu().tolist()
            ends = set(tokenizer.all_special_ids)
            output.extend([sequence[:next((i for i, t in enumerate(sequence) if t in ends), len(sequence))]
                           if rewrite else sequence for sequence in result])
            prefix.extend([row[mask].tolist() for row, mask in zip(enc.input_ids.cpu(), enc.attention_mask.cpu().bool())])
            print(f'{label}: {start + len(batch)}/{len(requests)}', flush=True)
        return output, prefix

    @torch.inference_mode()
    def nll(prefixes, rows):
        losses = []
        for offset in range(0, len(rows), 4):
            p = prefixes[offset:offset+4]
            y = rows[offset:offset+4]
            enc = tokenizer.pad({'input_ids': [a + b for a, b in zip(p, y)]}, return_tensors='pt').to(DEVICE)
            positions = enc.attention_mask.cumsum(1).sub(1).clamp_min(0)
            logits = model(**enc, position_ids=positions, use_cache=False, logits_to_keep=129).logits
            losses.extend(torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2),
                          enc.input_ids[:, -128:], reduction='none').mean(dim=1).cpu().tolist())
        return np.array(losses)

    samples = {}
    requests = [chat(p) for p in prompts]
    for label, marked in [('negative', False), ('positive', True)]:
        rows, prefixes = generate(requests, label, marked=marked)
        assert all(len(row) == 128 for row in rows)
        samples[label] = rows
        samples[f'{label}_nll'] = nll(prefixes, rows)

    texts = {label: tokenizer.batch_decode(samples[label], skip_special_tokens=True)
             for label in ('negative', 'positive')}
    scored = {'prompt': np.array(prompts)}
    corpus = np.array([t for row in samples['negative'] for t in row if t not in tokenizer.all_special_ids])
    for label in ('negative', 'positive'):
        conditions = {'clean': samples[label]}
        for pct in (20, 35):
            count = round(128 * pct / 100)
            deletions, substitutions = [], []
            for row in samples[label]:
                indexes = rng.choice(len(row), size=count, replace=False)
                keep = np.ones(len(row), dtype=bool)
                keep[indexes] = False
                deletions.append(np.asarray(row)[keep].tolist())
                replaced = np.array(row)
                for idx in indexes:
                    token = row[idx]
                    while token == row[idx]:
                        token = rng.choice(corpus)
                    replaced[idx] = token
                substitutions.append(replaced.tolist())
            conditions[f'delete{pct}'] = deletions
            conditions[f'substitute{pct}'] = substitutions
        rewrite_requests = [chat('Paraphrase the following passage in English. Preserve its main facts and '
                                 'meaning, but rewrite the vocabulary and sentence structure. Output only the '
                                 f'paraphrased passage.\n\n{passage}') for passage in texts[label]]
        rewrites, _ = generate(rewrite_requests, f'{label} paraphrase', rewrite=True)
        conditions['paraphrase'] = rewrites
        for condition, rows in conditions.items():
            name = f'kgw__{condition}__{label}'
            scored[name], scored[f'{name}__pairs'] = watermark.score(rows)
            retained = np.full((len(rows), 128), -1, dtype=np.int32)
            for i, row in enumerate(rows):
                retained[i, :len(row)] = row
            scored[f'{name}__tokens'] = retained
        paraphrases = tokenizer.batch_decode(rewrites, skip_special_tokens=True)
        def overlap(a, b):
            x = Counter(a.lower().split())
            y = Counter(b.lower().split())
            return 2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values()))
        scored[f'kgw__paraphrase__{label}__lexical_f1'] = np.array([overlap(a, b) for a, b in zip(texts[label], paraphrases)])
        scored[f'kgw__clean__{label}__nll'] = samples[f'{label}_nll']
    scored['text_seconds'] = np.array(time.perf_counter() - began)
    snapshot = CACHE / 'models--Qwen--Qwen2.5-0.5B-Instruct' / 'refs' / 'main'
    scored['qwen_snapshot'] = np.array(snapshot.read_text(encoding='utf-8').strip())
    np.savez_compressed(ROOT / 'cache' / 'phase2a_text.npz', **scored)


def flowers():
    folder = ROOT / 'data' / 'flowers-102'
    ids = loadmat(folder / 'setid.mat')['tstid'].ravel()
    assert len(ids) == 6149 and len(np.unique(ids)) == len(ids)
    chosen = np.random.default_rng(SEED).permutation(ids)[:4500]
    index = {int(image_id): i for i, image_id in enumerate(chosen)}
    pixels = np.empty((len(chosen), 128, 128, 3), dtype=np.uint8)
    loaded = set()
    # Read existing archive directly, including when the extracted jpg folder is inaccessible.
    with tarfile.open(folder / '102flowers.tgz', mode='r|gz') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.jpg'):
                continue
            image_id = int(Path(member.name).stem.split('_')[-1])
            if image_id in index:
                with Image.open(archive.extractfile(member)) as image:
                    pixels[index[image_id]] = np.asarray(image.convert('RGB').resize((128, 128), Image.Resampling.LANCZOS))
                loaded.add(image_id)
    assert len(loaded) == len(chosen)
    return torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous(), chosen


def energy_limited(image, residual, db=33.0):
    rms = residual.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-7)
    return (image + 10 ** (-db / 20) * residual / rms).clamp(0, 1)


class Ring:
    def __init__(self):
        freq = torch.fft.fftfreq(128, device=DEVICE) * 128
        radius = torch.hypot(freq[:, None], freq[None, :])
        self.ring = (radius >= 8) & (radius <= 18)
        key = torch.randn((3, 128, 128), generator=torch.Generator(device=DEVICE).manual_seed(1742), device=DEVICE)
        self.key = torch.fft.fft2(key, norm='ortho') * self.ring
        self.carrier = torch.fft.ifft2(self.key, norm='ortho').real

    def embed(self, image):
        return energy_limited(image, self.carrier.expand_as(image))

    def detect(self, image):
        spectrum = torch.fft.fft2(image, norm='ortho')[..., self.ring]
        key = self.key[..., self.ring]
        return (spectrum * key.conj()).sum((1, 2)).real / (spectrum.norm(dim=(1, 2)) * key.norm()).clamp_min(1e-9)


class Hidden(nn.Module):
    """Residual CNN with a spatial payload seed and a learned correlation decoder."""

    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(2742)
        tile = torch.randn((8, 3, 8, 8), generator=rng)
        tile -= tile.mean((2, 3), keepdim=True)
        self.register_buffer('carriers', tile.repeat(1, 1, 16, 16).contiguous())
        self.register_buffer('key', torch.tensor([1, -1, 1, -1, -1, 1, -1, 1.]))
        self.encoder = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 3, 1))
        self.features = nn.Sequential(nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.SiLU(),
                                      nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(16, 8, 1))
        self.correlation_head = nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            self.correlation_head.weight.copy_(torch.eye(8) * 100)

    def embed(self, image, bits=None):
        if bits is None:
            bits = self.key.expand(len(image), -1)
        payload = torch.einsum('nk,kchw->nchw', bits, self.carriers) / np.sqrt(8)
        adjustment = self.encoder(torch.cat((image, payload), dim=1))
        return energy_limited(image, payload * (1 + 0.5 * adjustment.tanh()) + 0.25 * adjustment)

    def decode(self, image):
        correlations = torch.einsum('nchw,kchw->nk', image, self.carriers) / (3 * 128**2)
        return self.correlation_head(correlations) + self.features(image).mean((2, 3))

    def detect(self, image):
        return (self.decode(image) * self.key).mean(1)


def train_noise(image, mode):
    if mode == 0:
        return image
    if mode == 1:
        return (image + torch.randn_like(image) * 0.012).clamp(0, 1)
    if mode == 2:
        quantized = (image * 40).round() / 40
        return image + (quantized - image).detach()
    if mode == 3:
        return F.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
    side = 112
    start = int(torch.randint(0, 17, (1,)))
    return F.interpolate(image[:, :, start:start+side, start:start+side], (128, 128), mode='bilinear', align_corners=False)


def attack_image(array, condition, image_id):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(image_id)]))
    image = Image.fromarray(array)
    if condition in ('crop75', 'composite'):
        length = 96 if condition == 'crop75' else round(128 * 0.85)
        left, top = rng.integers(0, 129 - length, size=2)
        image = image.crop((left, top, left + length, top + length)).resize((128, 128), Image.Resampling.BICUBIC)
    if condition in ('jpeg70', 'jpeg50', 'composite'):
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality={'jpeg70': 70, 'jpeg50': 50, 'composite': 65}[condition])
        buffer.seek(0)
        with Image.open(buffer) as restored:
            return np.asarray(restored.convert('RGB')).copy()
    if condition == 'blur_noise':
        blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
        return np.rint((blurred + rng.normal(0, 3, blurred.shape)).clip(0, 255)).astype(np.uint8)
    return np.asarray(image).copy()


@torch.no_grad()
def fidelity(original, marked):
    axis = torch.arange(-5, 6, device=DEVICE, dtype=torch.float32) / 1.5
    window = (-axis.square() / 2).exp()
    window /= window.sum()
    kernel = (window[:, None] * window[None, :]).expand(3, 1, 11, 11).contiguous()
    def window_mean(image):
        return F.conv2d(image, kernel, groups=3)
    u, v = window_mean(original), window_mean(marked)
    a, b = window_mean(original.square()) - u.square(), window_mean(marked.square()) - v.square()
    covariance = window_mean(original * marked) - u * v
    ssim = (2*u*v + 0.01**2) * (2*covariance + 0.03**2) / ((u.square() + v.square() + 0.01**2) * (a+b+0.03**2))
    psnr = -10 * (original - marked).square().mean((1, 2, 3)).log10()
    return psnr.cpu().numpy(), ssim.mean((1, 2, 3)).cpu().numpy()


def image_experiment():
    began = time.perf_counter()
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = True
    pixels, ids = flowers()
    train, test = pixels[:3000], pixels[3000:]
    model = Hidden().to(DEVICE, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    curve = []
    batch_size = 24
    epochs = 12
    for epoch in range(epochs):
        log = torch.zeros(2, device=DEVICE)
        for step, indexes in enumerate(torch.randperm(len(train)).split(batch_size)):
            image = train[indexes].to(DEVICE, memory_format=torch.channels_last).float().div_(255)
            bits = torch.randint(0, 2, (len(image), 8), device=DEVICE).float().mul_(2).sub_(1)
            marked = model.embed(image, bits)
            mode = (epoch + step) % 5
            prediction = model.decode(train_noise(marked, mode))
            null = model.decode(train_noise(image, mode))
            loss = F.binary_cross_entropy_with_logits(prediction, (bits + 1) / 2) + 0.1 * null.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            log += torch.stack((loss.detach(), (prediction.detach().sign() == bits).float().mean()))
        curve.append((log / (len(train) // batch_size)).tolist())
        print(f'CNN epoch {epoch + 1}/{epochs}: loss={curve[-1][0]:.4f}, bit accuracy={curve[-1][1]:.4f}', flush=True)
    torch.save(model.state_dict(), OUT / 'watermark_hidden_checkpoint.pt')

    scored = {'flowers_train_ids': ids[:3000], 'flowers_test_ids': ids[3000:],
              'hidden_train_loss_and_bit_accuracy': np.array(curve)}
    image_to_tensor = lambda array: torch.as_tensor(array, device=DEVICE).permute(0, 3, 1, 2).float().div_(255)
    conditions = ('clean', 'jpeg70', 'jpeg50', 'crop75', 'blur_noise', 'composite')
    for name, detector in [('fft', Ring()), ('cnn', model.eval())]:
        with torch.inference_mode():
            marked_parts = []
            for batch in test.split(batch_size):
                source = batch.to(DEVICE).float().div_(255)
                marked = (detector.embed(source) * 255).round_().div_(255)
                psnr, ssim = fidelity(source, marked)
                scored.setdefault(f'{name}_psnr', []).append(psnr)
                scored.setdefault(f'{name}_ssim', []).append(ssim)
                marked_parts.append((marked * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
            unmarked = test.permute(0, 2, 3, 1).numpy()
            watermarked = np.concatenate(marked_parts)
            for condition in conditions:
                for label, data in [('negative', unmarked), ('positive', watermarked)]:
                    parts = []
                    for offset in range(0, len(test), batch_size):
                        attacked = [attack_image(im, condition, idx) for im, idx in
                                    zip(data[offset:offset+batch_size], ids[3000+offset:3000+offset+batch_size])]
                        parts.append(detector.detect(image_to_tensor(np.stack(attacked))).cpu().numpy())
                    scored[f'{name}__{condition}__{label}'] = np.concatenate(parts)
                print(f'{name}: {condition} scored ({len(test)} images per label)', flush=True)
            scored[f'{name}_psnr'] = np.concatenate(scored[f'{name}_psnr'])
            scored[f'{name}_ssim'] = np.concatenate(scored[f'{name}_ssim'])
    scored['image_seconds'] = np.array(time.perf_counter() - began)
    np.savez_compressed(ROOT / 'cache' / 'phase2a_image.npz', **scored)


CONDITIONS = {
    'kgw': ('clean','delete20','delete35','substitute20','substitute35','paraphrase'),
    'fft': ('clean','jpeg70','jpeg50','crop75','blur_noise','composite'),
    'cnn': ('clean','jpeg70','jpeg50','crop75','blur_noise','composite'),
}
CW, FMAX, LFP, XREF, KMAX = .18, 6., 1.35, .70, 8.
CG, SA, CBUDGET, BUDGET = .10, .05, .32, .40
XI_MIN = .001  # Positive inclusion probability for the HT policy class.


def detection_rate(samples, thresholds):
    return (len(samples) - np.searchsorted(np.sort(samples), thresholds, side='left')) / len(samples)


def thresholds_for(*scores):
    distinct = np.unique(np.concatenate(scores).astype(np.float64))[::-1]
    return np.r_[np.nextafter(distinct[0], np.inf), distinct]


def roc(negative, positive):
    threshold = thresholds_for(negative, positive)
    fpr = detection_rate(negative, threshold)
    tpr = detection_rate(positive, threshold)
    assert np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0)
    admissible = np.flatnonzero(fpr <= .01)
    i = int(admissible[-1])
    j = int(np.argmax(tpr - fpr))
    def operating(idx):
        return dict(threshold=float(threshold[idx]), fpr=float(fpr[idx]), tpr=float(tpr[idx]))
    return dict(auc=float(np.trapezoid(tpr,fpr)), at_fpr_le_1pct=operating(i), youden=operating(j),
                thresholds=threshold.tolist(),fpr=fpr.tolist(),tpr=tpr.tolist(),n_negative=len(negative),n_positive=len(positive))


def cutoff_e2(a,b,h):
    """Minimum xi for both C/Fmax and C/Lfp likelihood-ratio inequalities, w=e=1."""
    needed = b + np.maximum(CW/FMAX,CW*b/LFP) - a*(1-h)
    increment = a*h
    return np.where(needed <= 1e-12, 0., np.divide(needed,increment,out=np.full_like(needed,np.inf),where=increment>0))


def scan_bridge(threshold,a,clean,att,alt_negative,method,condition):
    gammas=np.array([*np.linspace(0,.95,20),.99])
    collusion=np.linspace(0,.99,51)
    xi_grid=(0.,.25,.5,.75,1.)
    count=np.zeros((len(xi_grid),len(gammas),len(collusion),6),dtype=np.int32)
    witnesses=[]
    for i,gamma in enumerate(gammas):
        b=1-((1-gamma)*clean+gamma*att)
        a_alt=(1-gamma)*a+gamma*alt_negative
        a2=a[:,None]
        b2=b[:,None]
        hh=collusion[None,:]
        strict_min=cutoff_e2(a2,b2,hh)
        possible_honest=cutoff_e2(a2,b2,0)==0
        flip=b2-a2*(1-hh)
        for j,xi in enumerate(xi_grid):
            diff=-flip+a2*xi*hh
            interval=(flip>1e-12)&(diff>1e-12)
            feasible=(strict_min<=xi+1e-12)
            feasible_alt=(cutoff_e2(a_alt[:,None],b2,hh)<=xi+1e-12)
            metrics=(feasible, np.broadcast_to(~possible_honest,feasible.shape), possible_honest&~feasible,
                     interval, interval&feasible,feasible_alt)
            count[j,i]=np.stack([m.sum(axis=0) for m in metrics],axis=-1)
            if xi in (.25,.5,.75) and gamma>0 and (interval&feasible).any():
                # Hold the same actual x,z equilibrium in both channels by anchoring the observations.
                values=np.where(interval&feasible,.25*diff*4*flip,-np.inf)
                row,col=np.unravel_index(np.argmax(values),values.shape)
                aa,bb,hh0,dd=float(a[row]),float(b[row]),float(hh[0,col]),float(diff[row,col])
                x,z=.5,1-hh0
                f0=CW/dd
                k=4.
                a1=-1.
                eta=1.
                # Nonnegative §4.3 bribe rate: a1 = alpha*eta*(b_w-xi*F_a0).
                fa0=(1/aa+1)/xi
                bw=xi*fa0+a1/(aa*eta)
                bz=z*(1-z)
                j_ob=np.array([[values[row,col],.25*(f0*aa*(1-xi)+dd*k*aa*(1-x))],[bz*a1,0.]])
                j_tr=np.array([[-.25*dd*k,.25*f0*aa*(1-xi)],[bz*a1,0.]])
                true_abscissa=float(np.linalg.eigvals(j_tr).real.max())
                report_abscissa=float(np.linalg.eigvals(j_ob).real.max())
                assert true_abscissa<0<report_abscissa and bb*f0<=LFP+1e-9 and f0<=FMAX+1e-9
                witnesses.append(dict(method=method,attack=condition,threshold=float(threshold[row]),gamma=float(gamma),
                    h=hh0,xi=xi,alpha=aa,beta=bb,delta=dd,F0=f0,k=k,false_penalty=bb*f0,a1=a1,Fa0=fa0,bw=bw,
                    x=x,z=z, v_ref=aa*(1-hh0)*(1-x)+bb*x,
                    report_abscissa=report_abscissa,truth_abscissa=true_abscissa,J_report=j_ob.tolist(),J_truth=j_tr.tolist(),
                    attacked_negative_sensitivity_e2=bool(feasible_alt[row,col])))
    witnesses.sort(key=lambda row:row['report_abscissa'],reverse=True)
    return {'gammas':gammas.tolist(),'h':collusion.tolist(),'xi':list(xi_grid),'number_of_thresholds':len(threshold),
            'count_axis':['E2_feasible','technology_infeasible_at_h0','collusion_infeasible','gradient_flip_gap',
                          'flip_and_E2','E2_feasible_mixed_negative_sensitivity'],
            'counts':count.tolist(),'witnesses':witnesses}


def nondominated(a,b):
    order=np.lexsort((b,-a))
    ordered=b[order]
    previous=np.r_[np.inf,np.minimum.accumulate(ordered)[:-1]]
    return order[ordered<previous-1e-14]


def welfare(a,b,h,scenario,xi,f0,k,dt):
    """RK4 on an invariant fixed-z S0 face, integrating the discount path concurrently."""
    initial=np.array([.15,.4,.65])
    shape=np.broadcast(a,b,xi,f0,k).shape
    x=np.broadcast_to(initial,(*shape,len(initial))).copy()
    a,b,xi,f0,k=(np.asarray(v)[...,None] for v in (a,b,xi,f0,k))
    delta=a*(1-h+xi*h)-b
    mu=scenario['mu_fp']
    penalty_cost=CG+CBUDGET*xi+SA*(1-h)
    def rhs(u,t):
        f=np.minimum(FMAX,f0+k*(XREF-u))
        violation=1-u
        instantaneous=-2.6*violation-CW*u-penalty_cost-mu*b*u*f*f/8
        return u*violation*(delta*f-CW), np.exp(-.06*t)*instantaneous
    W=np.zeros_like(x)
    steps=round(12/dt)
    for i in range(steps):
        t=i*dt
        m1,w1=rhs(x,t)
        m2,w2=rhs(x+dt*m1/2,t+dt/2)
        m3,w3=rhs(x+dt*m2/2,t+dt/2)
        m4,w4=rhs(x+dt*m3,t+dt)
        x+=dt/6*(m1+2*m2+2*m3+m4)
        W+=dt/6*(w1+2*w2+2*w3+w4)
    return W.mean(-1),x.mean(-1)


def worst_ht_variance(a,b,h,xi):
    gap=a-b
    extra=(1-xi)/xi*a*h
    u=np.clip((gap*(1-2*b)+extra)/np.maximum(2*gap**2,1e-100),0,1)
    ps=b+gap*u
    return np.divide(ps*(1-ps)+extra*u,32*gap**2,out=np.full_like(ps,np.inf),where=gap>0)


def min_variance_review(a,b,h,var_limit):
    if var_limit is None:
        return np.full_like(a,XI_MIN)
    lo=np.full_like(a,XI_MIN)
    hi=np.ones_like(a)
    unattainable=worst_ht_variance(a,b,h,hi)>var_limit
    for _ in range(38):
        mid=(lo+hi)/2
        over=worst_ht_variance(a,b,h,mid)>var_limit
        lo=np.where(over,mid,lo)
        hi=np.where(over,hi,mid)
    return np.where(unattainable,np.inf,hi)


def decode_policy(a,b,h,cube,xi_hi,xi_var_min):
    u,v,t=np.moveaxis(cube,-1,0)
    margin=1e-4
    cap=np.minimum(FMAX,np.divide(LFP,b,out=np.full_like(b,np.inf),where=b>0))
    baseline=a*(1-h)-b
    slope=a*h
    xi_lo=np.maximum(xi_var_min,np.divide((CW+margin)/cap-baseline,slope,out=np.zeros_like(baseline),where=slope>0))
    xi=xi_lo+(xi_hi-xi_lo)*u
    delta=baseline+slope*xi
    f_at_full=(CW+margin)/delta
    k_hi=np.maximum(0.,np.minimum(KMAX,np.where(cap<FMAX,cap-f_at_full,(FMAX-f_at_full)/(1-XREF))))
    k=k_hi*v
    lower=f_at_full+k*(1-XREF)
    upper=np.where(cap<FMAX,cap-k*XREF,FMAX)
    f0=lower+(upper-lower)*t
    return xi,f0,k


def optimize_case(threshold,a,b,r0,r1,clean,scenario):
    from itertools import product
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize

    h=scenario['h']
    xi_hi=min(1.,(BUDGET-CG-SA*(1-h))/CBUDGET)
    assert 2.6-CW-scenario['mu_fp']*FMAX**2/8>0  # statewise objective rises with x at fixed F(x)
    # At higher x, HT feedback F(x) is also lower. Hence the Pareto dominance rule is exact here.
    e2_eligible=a*(1-h+xi_hi*h)-b >= (CW+1e-4)*np.maximum(1/FMAX,b/LFP)-1e-12
    var_limit=scenario.get('variance_budget')
    variance_min=min_variance_review(a,b,h,var_limit)
    eligible=e2_eligible&(variance_min<=xi_hi)
    valid=np.flatnonzero(eligible)
    pareto=valid[nondominated(a[valid],b[valid])] if len(valid) else valid
    fixed_1=int(np.flatnonzero(r0<=.01)[-1])
    youden=int(np.argmax(r1-r0))
    clean_youden=int(np.argmax(clean-r0))
    coarse_cube=np.array(list(product(np.linspace(0,1,5),repeat=3)))
    candidates=np.unique(np.r_[pareto,[fixed_1,youden,clean_youden]])
    candidates=candidates[eligible[candidates]]
    potential={}
    for indices in np.array_split(candidates,max(1,int(np.ceil(len(candidates)/32)))):
        if not len(indices):
            continue
        aa,bb=a[indices,None],b[indices,None]
        xi,f0,k=decode_policy(aa,bb,h,coarse_cube[None,:,:],xi_hi,variance_min[indices,None])
        values,_=welfare(aa,bb,h,scenario,xi,f0,k,.15)
        potential.update(zip(indices.tolist(),values))

    def refine(idx,held):
        aa,bb=float(a[idx]),float(b[idx])
        static=dict(threshold=float(threshold[idx]),alpha=aa,beta=bb,fpr=float(r0[idx]),mixed_recall=float(r1[idx]),
                    xi_e2=float(cutoff_e2(np.asarray(aa),np.asarray(bb),h)) if np.isfinite(cutoff_e2(np.asarray(aa),np.asarray(bb),h)) else None,
                    e2_budget_feasible=bool(e2_eligible[idx]),
                    variance_policy_floor=float(variance_min[idx]) if np.isfinite(variance_min[idx]) else None)
        if not eligible[idx]:
            return static | {'feasible':False,'welfare':None}

        def integrate(cube, precision=1.):
            xi,f0,gain=decode_policy(np.asarray(aa),np.asarray(bb),h,cube,xi_hi,variance_min[idx])
            delta=aa*(1-h+xi*h)-bb
            def rhs(t,state):
                x=state[:3]
                fine=np.minimum(FMAX,f0+gain*(XREF-x))
                w=-2.6*(1-x)-CW*x-CG-CBUDGET*xi-SA*(1-h)-scenario['mu_fp']*bb*x*fine*fine/8
                return np.concatenate((x*(1-x)*(delta*fine-CW),np.exp(-.06*t)*w))
            solution=solve_ivp(rhs,(0.,12.),[.15,.4,.65,0,0,0],method='DOP853',rtol=2e-8*precision,atol=2e-10*precision)
            assert solution.success
            return solution.y[3:,-1].mean(),solution.y[:3,-1].mean()

        def objective(cube):
            return -integrate(cube,.025)[0]
        def objective_gradient(cube):
            gradient=[]
            for j in range(3):
                lo=cube.copy()
                hi=cube.copy()
                lo[j]=max(0.,lo[j]-1e-4)
                hi[j]=min(1.,hi[j]+1e-4)
                gradient.append((objective(hi)-objective(lo))/(hi[j]-lo[j]))
            return np.array(gradient)
        cubes,screen_values=localized[idx]
        sol=minimize(objective,cubes[np.argmax(screen_values)],jac=objective_gradient,method='L-BFGS-B',bounds=[(0,1)]*3,
                     options={'ftol':1e-11,'gtol':5e-6,'maxiter':30,'maxfun':32})
        val,terminal=integrate(sol.x,.025)
        xi,f0,k=decode_policy(np.asarray(aa),np.asarray(bb),h,sol.x,xi_hi,variance_min[idx])
        fine_peak=min(FMAX,f0+XREF*k)
        fine_full=min(FMAX,f0-(1-XREF)*k)
        delta=aa*(1-h+xi*h)-bb
        alt,_=welfare(aa,bb,h,scenario,xi,f0,k,.005)
        gradient=objective_gradient(sol.x)
        projected=sol.x-np.clip(sol.x-gradient,0,1)
        fp=bb*fine_peak
        budget=CG+CBUDGET*xi+SA*(1-h)
        margin=delta*fine_full-CW
        assert fp<=LFP+1e-8 and budget<=BUDGET+1e-8 and margin>=1e-4-1e-8
        assert abs(alt-val)<1e-4
        ps=.75*aa+.25*bb
        sup=.75*aa*h
        var=(ps*(1-ps)+(1-xi)/xi*sup)/(32*(aa-bb)**2) if xi>0 else None
        worst_var=float(worst_ht_variance(aa,bb,h,xi))
        if var_limit is not None:
            assert worst_var<=var_limit+1e-8
        return static | dict(feasible=True,welfare=float(val),terminal_compliance=float(terminal),xi=float(xi),F0=float(f0),k=float(k),
             budget=float(budget),peak_false_penalty=float(fp),stability_margin=float(margin), HT_variance_N32_initial_x025=var,
             HT_variance_N32_worst_x=worst_var,
             cube=sol.x.tolist(),projected_gradient_inf=float(np.linalg.norm(projected,np.inf)),objective_gradient=gradient.tolist(),
             multistart_min=float(screen_values.min()),multistart_max=float(screen_values.max()),
             local_runs=len(cubes),rk4_check_abs_error=float(abs(alt-val)),incumbent_source=held)

    # Screen the full discrete frontier, then refine its strongest points and their neighbors.
    coarse_max=np.array([potential[int(idx)].max() for idx in pareto])
    leaders=np.argsort(coarse_max)[-8:]
    adjacent=np.unique(np.clip(leaders[:,None]+np.array([-1,0,1]),0,max(len(pareto)-1,0)))
    local_ids=np.unique(np.r_[pareto[adjacent],[fixed_1,youden,clean_youden]])
    local_ids=local_ids[eligible[local_ids]]
    localized={}
    if len(local_ids):
        starts=np.array([[*coarse_cube[np.argsort(potential[idx])[-3:]],np.full(3,.5)] for idx in local_ids])
        directions=np.array(list(product((-1,0,1),repeat=3)))
        aa,bb=a[local_ids,None,None],b[local_ids,None,None]
        for size in [.18,.075,.03,.012,.004,.0015,.0005,.00015]:
            for _ in range(2):
                options=np.clip(starts[:,:,None,:]+size*directions[None,None,:,:],0,1)
                review,fine,gain=decode_policy(aa,bb,h,options,xi_hi,variance_min[local_ids,None,None])
                objective_values,_=welfare(aa,bb,h,scenario,review,fine,gain,.15)
                best=np.argmax(objective_values,axis=-1)
                starts=np.take_along_axis(options,best[:,:,None,None],axis=2).squeeze(2)
        values=np.take_along_axis(objective_values,best[:,:,None],axis=2).squeeze(2)
        localized=dict(zip(local_ids.tolist(),zip(starts,values)))
    ranked=sorted(localized,key=lambda idx:localized[idx][1].max(),reverse=True)
    refine_ids=np.unique(np.r_[np.asarray(ranked[:3],dtype=int),[fixed_1,youden,clean_youden]])
    refined={int(idx):refine(int(idx),'threshold multistart refinement') for idx in refine_ids}
    social_candidates=[row for row in refined.values() if row['feasible']]
    social=max(social_candidates,key=lambda x:x['welfare']).copy() if social_candidates else None
    if social is not None:
        aa,bb,f0,xi=(social[key] for key in ('alpha','beta','F0','xi'))
        delta=aa*(1-h+xi*h)-bb
        bounds=[KMAX,(f0-(CW+1e-4)/delta)/(1-XREF)]
        if bb*FMAX>LFP:
            bounds.append((LFP/bb-f0)/XREF)
        gain_ceiling=max(0.,min(bounds))
        gain_grid=np.linspace(0,gain_ceiling,41)
        values,_=welfare(aa,bb,h,scenario,xi,f0,gain_grid,.005)
        interior_modes=int(np.sum((np.diff(values)[:-1]>1e-7)&(np.diff(values)[1:]< -1e-7)))
        social['fixed_tau_xi_F0_gain_profile']={'k':gain_grid.tolist(),'welfare':values.tolist(),
            'gain_ceiling':gain_ceiling,'positive_second_differences':int(np.sum(np.diff(values,n=2)>1e-7)),
            'interior_local_maxima_on_gain_grid':interior_modes}
    benchmarks={'FPR_1pct':refined[fixed_1].copy(),'Youden':refined[youden].copy(),'Youden_clean':refined[clean_youden].copy()}
    for item in benchmarks.values():
        item['social_gain']=social['welfare']-item['welfare'] if social is not None and item['feasible'] else None
        if item['social_gain'] is not None:
            assert item['social_gain']>=-1e-5
    return {'scenario':scenario,'xi_max_budget':xi_hi,'eligible_thresholds':len(valid),'pareto_thresholds':len(pareto),
            'coarse_policy_points_per_threshold':len(coarse_cube), 'coarse_RK4_dt':.15,
            'pareto_coarse_search':np.column_stack((threshold[pareto],coarse_max)).tolist(),
            'social':social,'benchmarks':benchmarks,'refined_thresholds':social_candidates}


def summaries(saved_scores=None):
    began=time.perf_counter()
    arrays={}
    inputs=[saved_scores] if saved_scores else [ROOT/'cache'/f'phase2a_{modality}.npz' for modality in ('text','image')]
    for source in inputs:
        with np.load(source,allow_pickle=False) as data:
            arrays.update({name:data[name] for name in data.files})
    summary={'comparators':{},'runs':{'text_seconds':float(arrays['text_seconds']),'image_seconds':float(arrays['image_seconds']),
                                    'qwen_snapshot':str(arrays['qwen_snapshot']),'gpu':torch.cuda.get_device_name(),
                                    'torch':torch.__version__,'seed':SEED}}
    bridge={'parameters':{'structure':'II','review':'R-Signal','w':1,'e':1,'eta':1,'Cw':CW,'Fmin':0.,'Fmax':FMAX,'Lfp':LFP,
                          'xref':XREF,'kmax':KMAX,'Cg':CG,'Sa':SA,'c_xi':CBUDGET,'Bmax':BUDGET},
            'score_rule':'Watermark detected for score >= threshold; primary alpha=1-FPR_clean.',
            'optimization':'Deterministic expected HT feedback, S0 w=1 face with fixed z at vanishing audit payoff; x_c=y=0; T=12, r=.06.',
            'scans':{},'optimization_cases':{}}
    npz_bridge={}
    for method,conditions in CONDITIONS.items():
        clean_neg=arrays[f'{method}__clean__negative']
        clean_pos=arrays[f'{method}__clean__positive']
        n=len(clean_neg)
        summary['comparators'][method]={}
        for condition in conditions:
            name=f'{method}__{condition}'
            neg,pos=(arrays[f'{name}__{label}'] for label in ('negative','positive'))
            assert len(neg)==len(pos)==n and np.isfinite(neg).all() and np.isfinite(pos).all()
            arrays[f'{name}__labels']=np.repeat(np.arange(2,dtype=np.int8),n)
            arrays[f'{name}__scores']=np.r_[neg,pos]
            summary['comparators'][method][condition]=roc(neg,pos)
            if condition=='clean':
                continue
            summary['comparators'][method][condition]['with_clean_negative']=roc(clean_neg,pos)
            threshold=thresholds_for(clean_neg,clean_pos,neg,pos)
            r0,clean,attack,alt0=(detection_rate(scores,threshold) for scores in (clean_neg,clean_pos,pos,neg))
            npz_bridge[f'{name}__thresholds_r0_clean_attack_r0_attack']=np.array([threshold,r0,clean,attack,alt0])
            bridge['scans'][name]=scan_bridge(threshold,1-r0,clean,attack,1-alt0,method,condition)
            print(f'Bridge scanned {name}: {len(threshold)} thresholds',flush=True)
            primary={'kgw':'paraphrase','fft':'composite','cnn':'composite'}
            secondary={'kgw':'substitute35','fft':'jpeg50','cnn':'jpeg50'}
            if condition not in (primary[method],secondary[method]):
                continue
            cases=[('moderate',dict(h=.45,gamma=.35,mu_fp=.40)),('severe',dict(h=.80,gamma=.80,mu_fp=.48))]
            if condition==primary[method]:
                cases += [(f'{tag}_variance',scenario|{'variance_budget':.07}) for tag,scenario in cases]
            for tag,scenario in cases:
                mixed=(1-scenario['gamma'])*clean+scenario['gamma']*attack
                key=f'{name}__{tag}'
                bridge['optimization_cases'][key]=optimize_case(threshold,1-r0,1-mixed,r0,mixed,clean,scenario)
                print(f'Bridge optimized {key}: {bridge["optimization_cases"][key]["pareto_thresholds"]} Pareto thresholds',flush=True)
    def describe(values):
        return dict(mean=float(np.mean(values)),median=float(np.median(values)),p05=float(np.quantile(values,.05)),
                    p95=float(np.quantile(values,.95)),min=float(np.min(values)),max=float(np.max(values)))
    summary['fidelity']={method:{metric:describe(arrays[f'{method}_{metric}']) for metric in ('psnr','ssim')}
                         for method in ('fft','cnn')}
    for label in ('positive','negative'):
        nll=arrays[f'kgw__clean__{label}__nll']
        tokens=arrays[f'kgw__paraphrase__{label}__tokens']
        summary['fidelity'][f'kgw_{label}']={'corpus_ppl':float(np.exp(nll.mean())),
                'mean_document_ppl':float(np.exp(nll).mean()),'paraphrase_length':describe((tokens>=0).sum(axis=1)),
                'paraphrase_lexical_f1':describe(arrays[f'kgw__paraphrase__{label}__lexical_f1'])}
    assert summary['fidelity']['cnn']['psnr']['min'] >= 32
    summary['cnn_training']={'epochs':len(arrays['hidden_train_loss_and_bit_accuracy']),
                            'train_n':len(arrays['flowers_train_ids']),'test_n':len(arrays['flowers_test_ids']),
                            'loss_and_bit_accuracy':arrays['hidden_train_loss_and_bit_accuracy'].tolist()}
    np.savez_compressed(OUT/'watermark_scores_empirical.npz',**arrays)
    np.savez_compressed(OUT/'empirical_mechanism_thresholds.npz',**npz_bridge)
    summary['runs']['summary_seconds']=time.perf_counter()-began
    write_json(OUT/'watermark_roc_summary.json',summary)
    write_json(OUT/'empirical_mechanism_bridge.json',bridge)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('all', 'text', 'image', 'summary'), default='all')
    parser.add_argument('--scores', type=Path, help='Recompute summaries from a previously delivered raw score NPZ.')
    args = parser.parse_args()
    if args.scores and args.stage!='summary':
        parser.error('--scores requires --stage summary')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for Phase 2A')
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    if args.stage in ('all', 'text'):
        text_experiment()
    if args.stage in ('all', 'image'):
        image_experiment()
    if args.stage in ('all', 'summary'):
        summaries(args.scores)


if __name__ == '__main__':
    main()
