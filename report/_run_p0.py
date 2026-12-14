# -*- coding: utf-8 -*-
"""Run P0-1 (annotation agreement) and P0-2 (three-evaluator comparison).

Run with an environment that has working torch/transformers, e.g.
  E:/Anaconda/envs/showo2/python.exe report/_run_p0.py

All images are the saved 1x4 strips in report/_ann/, built from shots/.
The VQA threshold is tuned on the three development stories and evaluated
on the two held-out stories.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
from PIL import Image

ROOT = 'E:/PyProj/t2i-story-agent'
sys.path.insert(0, os.path.join(ROOT, 'report'))
from p0_annotation_set import ITEMS, RUNS, STORIES  # noqa: E402

import torch  # noqa: E402
from transformers import CLIPModel, CLIPProcessor  # noqa: E402

OUT = os.path.join(ROOT, 'report')
ANN = os.path.join(OUT, '_ann')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DEV_STORIES = {'ccjj', 'chensheng', 'dayu'}
TEST_STORIES = {'nvwa', 'xhgm'}
BASE_TEXT = 'a photo of people in historical costumes, generic scene'
THRESH_COS, THRESH_S = 0.60, 0.60
UNCLEAR_BAND = 0.50


# ---------------------------------------------------------------------------
# P0-1: two source-annotation channels
# ---------------------------------------------------------------------------
def shot_action(story, shot):
    p = os.path.join(ROOT, 'output', RUNS[story]['raw'], 'storyboard.json')
    j = json.load(open(p, encoding='utf-8'))
    for s in j.get('shots', []):
        if s.get('shot_id') == shot:
            return str(s.get('action') or '')
    return ''


def annotator_b(item):
    text = shot_action(item['story'], item['shot'])
    return int(all(k in text for k in item['keywords']))


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    p1, p2 = float(a.mean()), float(b.mean())
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def p01():
    la = [i['essential_a'] for i in ITEMS]
    lb = [annotator_b(i) for i in ITEMS]
    po, k = kappa(la, lb)
    per_story = {}
    for story in STORIES:
        idx = [n for n, i in enumerate(ITEMS) if i['story'] == story]
        sa = np.array([la[n] for n in idx]); sb = np.array([lb[n] for n in idx])
        per_story[story] = dict(n=len(idx), agreement=round(float((sa == sb).mean()), 3))
    return dict(n=len(ITEMS), agreement=round(po, 4), kappa=round(k, 4),
                a_positive=int(sum(la)), b_positive=int(sum(lb)), per_story=per_story,
                items=[dict(id=i['id'], a=int(a), b=int(b)) for i, a, b in zip(ITEMS, la, lb)])


# ---------------------------------------------------------------------------
# Saved scores from the runs (weighted reviewer)
# ---------------------------------------------------------------------------
def load_weighted_scores():
    out = {}
    # This old run has an empty report.md and no per-shot scores in run.log;
    # use its run-level total recorded in the earlier evaluation log.
    fallback = {('chensheng', 'raw'): 0.649}
    for story, styles in RUNS.items():
        for style, folder in styles.items():
            scores = {}
            md = os.path.join(ROOT, 'output', folder, 'report.md')
            if os.path.exists(md):
                txt = open(md, encoding='utf-8').read()
                for m in re.finditer(r'^\|\s*(\d{2})\s*\|[^|]*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|', txt, re.M):
                    scores[int(m.group(1))] = dict(T=float(m.group(2)), C=float(m.group(3)),
                                                   A=float(m.group(4)), V=float(m.group(5)), S=float(m.group(6)))
            if not scores:
                log = os.path.join(ROOT, 'output', folder, 'run.log')
                txt = open(log, encoding='utf-8').read()
                vals = re.findall(r'CLIP=([\d.]+).*?一致性=([\d.]+).*?审美=([\d.]+).*?VLM=([\d.]+)', txt)
                for n, v in enumerate(vals, start=1):
                    T, C, A, V = (float(x) for x in v)
                    T = min(1.0, 2.5 * T)  # this run logs raw cosine
                    S = 0.30 * T + 0.15 * C + 0.25 * A + 0.30 * V
                    scores[n] = dict(T=round(T, 4), C=C, A=A, V=V, S=round(S, 4))
            if not scores and (story, style) in fallback:
                s = fallback[(story, style)]
                scores = {n: dict(S=s) for n in range(1, 5)}
            out[(story, style)] = scores
    return out


# ---------------------------------------------------------------------------
# CLIP
# ---------------------------------------------------------------------------
clip_dir = os.path.join(ROOT, 'models', 'eval', 'clip')
model = CLIPModel.from_pretrained(clip_dir, local_files_only=True).to(DEVICE).eval()
proc = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)


def load_strip(story, style):
    folder = RUNS[story][style]
    return Image.open(os.path.join(ANN, folder + '.png')).convert('RGB')


def frame(strip, shot):
    return strip.crop((512 * (shot - 1), 0, 512 * shot, 288))


def shot_prompt(story, style, shot):
    jp = os.path.join(ROOT, 'output', RUNS[story][style], 'storyboard.json')
    if os.path.exists(jp):
        j = json.load(open(jp, encoding='utf-8'))
        for s in j.get('shots', []):
            if s.get('shot_id') == shot:
                return str(s.get('prompt') or '')[:400]
    lp = os.path.join(ROOT, 'output', RUNS[story][style], 'run.log')
    if os.path.exists(lp):
        leads = re.findall(r'prompt: (.*?)\s*\.\.\.', open(lp, encoding='utf-8').read())
        if len(leads) >= shot:
            return leads[shot - 1]
    return ''


@torch.no_grad()
def clip_sims(image, texts):
    """CLIP logits = cosine x logit_scale (100). Used only by the VQA proxy,
    whose threshold tau is tuned on this same logit scale, so it stays self-consistent."""
    inp = proc(text=texts, images=image, return_tensors='pt', padding=True, truncation=True)
    inp = {k: v.to(DEVICE) for k, v in inp.items()}
    return model(**inp).logits_per_image[0].detach().cpu().numpy()


@torch.no_grad()
def clipscore(image, text):
    """Same convention as story_agent.metrics.clipscore(): normalize the image/text
    embeddings, take the raw cosine, then clamp(2.5 * cos, 0, 1) onto the 0-1 scale
    used by the reviewer. THRESH_COS is defined on this CLIPScore, NOT on logits."""
    inp = proc(text=[text[:400]], images=image, return_tensors='pt',
               padding=True, truncation=True)
    inp = {k: v.to(DEVICE) for k, v in inp.items()}
    f = model(**inp)
    raw = float(torch.nn.functional.cosine_similarity(
        f.image_embeds, f.text_embeds).item())
    return max(0.0, min(1.0, 2.5 * raw))


@torch.no_grad()
def vqa_diff(image, desc):
    """Source-grounded VQA proxy: target-description similarity minus a
    generic-scene baseline. Higher = the described anchor is more supported."""
    s = clip_sims(image, ['a clear photo of ' + desc, BASE_TEXT])
    return float(s[0] - s[1])


# ---------------------------------------------------------------------------
# P0-2 helpers
# ---------------------------------------------------------------------------
def prf(pairs):
    tp = sum(1 for g, p in pairs if g and p)
    fp = sum(1 for g, p in pairs if not g and p)
    fn = sum(1 for g, p in pairs if g and not p)
    tn = sum(1 for g, p in pairs if not g and not p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(n=len(pairs), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4),
                false_reject=fp, false_accept=fn)


def tune_threshold(rows):
    sub = [r for r in rows if r['story'] in DEV_STORIES]
    g = np.array([r['gold'] == 0 for r in sub])
    d = np.array([r['diff'] for r in sub])
    best = (-1, None)
    for t in np.arange(np.percentile(d, 2), np.percentile(d, 98), 0.02):
        pred = d < t
        tp = int((g & pred).sum()); fp = int((~g & pred).sum()); fn = int((g & ~pred).sum())
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1]


def evaluate(rows, tau):
    gold = [r['gold'] == 0 for r in rows]
    vqa_pred = []
    for r in rows:
        if abs(r['diff'] - tau) <= UNCLEAR_BAND:
            vqa_pred.append(None)          # abstain
        else:
            vqa_pred.append(r['diff'] < tau)
    comb = []
    for r, vp in zip(rows, vqa_pred):
        if vp is None:
            comb.append(not r['weighted_pass'])   # fall back to weighted
        else:
            comb.append((not r['weighted_pass']) or vp)
    out = dict(
        cosine=prf(list(zip(gold, [not r['cos_pass'] for r in rows]))),
        weighted=prf(list(zip(gold, [not r['weighted_pass'] for r in rows]))),
        weighted_vqa=prf(list(zip(gold, comb))),
        vqa_only=prf(list(zip(gold, [vp is True for vp in vqa_pred]))),
    )
    return out, vqa_pred, comb


def p02():
    weighted = load_weighted_scores()
    cos_by_shot = {}
    for story in STORIES:
        for style in ('raw', 'comic'):
            strip = load_strip(story, style)
            for shot in range(1, 5):
                cos_by_shot[(story, style, shot)] = clipscore(frame(strip, shot), shot_prompt(story, style, shot))

    rows = []
    for item in ITEMS:
        for style in ('raw', 'comic'):
            key = (item['story'], style, item['shot'])
            d = vqa_diff(frame(load_strip(item['story'], style), item['shot']), item['desc_en'])
            w = weighted.get(key[:2], {}).get(item['shot'], {})
            sw = w.get('S', 0.0)
            rows.append(dict(id=item['id'], story=item['story'], shot=item['shot'], style=style,
                             error_type=item['error_type'], gold=item['gold'][style],
                             diff=round(d, 4), cos=round(cos_by_shot[key], 4),
                             cos_pass=cos_by_shot[key] >= THRESH_COS,
                             S=round(sw, 4), weighted_pass=sw >= THRESH_S))

    tau = tune_threshold(rows)
    dev_rows = [r for r in rows if r['story'] in DEV_STORIES]
    test_rows = [r for r in rows if r['story'] in TEST_STORIES]
    dev_metrics, _, _ = evaluate(dev_rows, tau)
    test_metrics, vqa_pred_test, comb_test = evaluate(test_rows, tau)

    by_type = {}
    for et in sorted(set(r['error_type'] for r in rows)):
        sub = [r for r in test_rows if r['error_type'] == et and r['gold'] == 0]
        if sub:
            idx = [test_rows.index(r) for r in sub]
            by_type[et] = dict(n=len(sub),
                               cos_detected=sum(1 for r in sub if not r['cos_pass']),
                               weighted_detected=sum(1 for r in sub if not r['weighted_pass']),
                               vqa_detected=sum(1 for j in idx if vqa_pred_test[j] is True),
                               combined_detected=sum(1 for j in idx if comb_test[j]))

    met_d = [r['diff'] for r in test_rows if r['gold'] == 1]
    unmet_d = [r['diff'] for r in test_rows if r['gold'] == 0]
    return dict(n=len(rows), dev_n=len(dev_rows), test_n=len(test_rows),
                threshold=round(tau, 4), unclear_band=UNCLEAR_BAND,
                thresholds=dict(cos=THRESH_COS, S=THRESH_S),
                dev_metrics=dev_metrics, test_metrics=test_metrics, by_type=by_type,
                unclear_n=sum(1 for p in vqa_pred_test if p is None),
                mean_diff_met=round(float(np.mean(met_d)), 4),
                mean_diff_unmet=round(float(np.mean(unmet_d)), 4),
                cos_mean=round(float(np.mean([r['cos'] for r in rows])), 4),
                rows=rows)


if __name__ == '__main__':
    res = dict(p01=p01(), p02=p02())
    with open(os.path.join(OUT, 'p0_results.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    p1 = res['p01']; p2 = res['p02']
    print('P0-1 agreement=%.4f kappa=%.4f (n=%d, A+=%d, B+=%d)' %
          (p1['agreement'], p1['kappa'], p1['n'], p1['a_positive'], p1['b_positive']))
    print('P0-2 tau=%.3f dev_n=%d test_n=%d unclear=%d' %
          (p2['threshold'], p2['dev_n'], p2['test_n'], p2['unclear_n']))
    for split in ('dev_metrics', 'test_metrics'):
        print(split)
        for name, m in p2[split].items():
            print('  %-12s P=%.3f R=%.3f F1=%.3f FA=%d FR=%d' %
                  (name, m['precision'], m['recall'], m['f1'], m['false_accept'], m['false_reject']))
    print('mean diff met/unmet=%.3f/%.3f' % (p2['mean_diff_met'], p2['mean_diff_unmet']))
    print('by_type=', json.dumps(p2['by_type'], ensure_ascii=False))
