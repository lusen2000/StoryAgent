# -*- coding: utf-8 -*-
"""Build 1x4 horizontal strips directly from each run's shots/ folder."""
import glob
import json
import os

from PIL import Image

ROOT = 'E:/PyProj/t2i-story-agent'
OUT = os.path.join(ROOT, 'output')
ANN = os.path.join(ROOT, 'report', '_ann')
FIG = os.path.join(ROOT, 'report', 'figures')
os.makedirs(ANN, exist_ok=True)

RUNS = {
    'ccjj_raw': 'ccjj_20261209_045248',
    'ccjj_comic': 'ccjj_20261209_051541',
    'chensheng_raw': 'chensheng_20261125_051516',
    'chensheng_comic': 'chensheng_20261209_012727',
    'dayu_raw': 'dayuzhishui_20261209_022723',
    'dayu_comic': 'dayuzhishui_20261209_033240',
    'nvwa_raw': 'nvwa_20261209_024759',
    'nvwa_comic': 'nvwa_20261209_030916',
    'xhgm_raw': 'xhgm_20261125_202256',
    'xhgm_comic': 'xhgm_20261201_045957',
}

# Recover the one damaged source frame (shot 2 of the pre-style Chen Sheng run)
# from the previously saved contact-sheet figure; all other frames come from shots/.
RECOVER = {
    ('chensheng_20261125_051516', 2): os.path.join(FIG, 'chensheng.png'),
}

# The first-page figure uses the newest real-style Chen Sheng run (era/qin_rain,
# re-generated with the current config). The P0 annotation strips above keep the
# original runs so the confirmed P0 numbers stay reproducible.
FIGURE_FOLDER = {
    'chensheng_raw': 'chensheng_20261212_103258',
}


def valid(path):
    try:
        im = Image.open(path)
        im.verify()
        return True
    except Exception:
        return False


def get_frame(folder, idx):
    shots = os.path.join(OUT, folder, 'shots')
    json_path = os.path.join(OUT, folder, 'storyboard.json')
    prefer = None
    if os.path.exists(json_path):
        j = json.load(open(json_path, encoding='utf-8'))
        for s in j.get('shots', []):
            if s.get('shot_id') == idx:
                prefer = s.get('image_path')
                break
    cands = []
    if prefer:
        cands.append(prefer)
    cands += sorted(glob.glob(os.path.join(shots, 'shot_%02d_*.png' % idx)))
    for p in cands:
        if os.path.exists(p) and valid(p):
            return Image.open(p).convert('RGB'), os.path.basename(p)
    if (folder, idx) in RECOVER:
        im = Image.open(RECOVER[(folder, idx)]).convert('RGB')
        crop = im.crop((622, 52, 1146, 346)).resize((512, 288))
        return crop, 'recovered from figures/chensheng.png'
    raise RuntimeError('no valid frame for %s shot %d' % (folder, idx))


for key, folder in RUNS.items():
    frames = []
    srcs = []
    for i in range(1, 5):
        im, src = get_frame(folder, i)
        frames.append(im.resize((512, 288)))
        srcs.append(src)
    strip = Image.new('RGB', (512 * 4, 288), 'white')
    for i, im in enumerate(frames):
        strip.paste(im, (512 * i, 0))
    dest_ann = os.path.join(ANN, folder + '.png')
    strip.save(dest_ann)
    if key in ('ccjj_raw', 'ccjj_comic', 'chensheng_raw', 'chensheng_comic'):
        fig_folder = FIGURE_FOLDER.get(key, folder)
        if fig_folder != folder:
            fig_frames, fig_srcs = [], []
            for i in range(1, 5):
                im, src = get_frame(fig_folder, i)
                fig_frames.append(im.resize((512, 288)))
                fig_srcs.append(src)
            fig_strip = Image.new('RGB', (512 * 4, 288), 'white')
            for i, im in enumerate(fig_frames):
                fig_strip.paste(im, (512 * i, 0))
            fig_strip.save(os.path.join(FIG, 'row_%s.png' % key))
            print('figure', key, '->', fig_folder)
            print('   sources:', fig_srcs)
        else:
            strip.save(os.path.join(FIG, 'row_%s.png' % key))
    print(key, '->', dest_ann)
    print('   sources:', srcs)
