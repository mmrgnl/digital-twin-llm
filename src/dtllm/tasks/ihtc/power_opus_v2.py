"""Мощность H3 Sonnet 5.5 на 60 задачах при Холме по двум главным (худший случай: порог 0,0125) и при 0,025.

Запуск: .venv/bin/python -m dtllm.tasks.ihtc.power_opus_v2 (читает записи test C-v1 из закрытой папки, печатает агрегаты).
"""
import numpy as np
from dtllm.tasks.ihtc.power_wave_v2 import load
from dtllm.tasks.ihtc.paths import closed_dir_c
G,S,H,h,e,_=load(closed_dir_c()/'runs'/'test_C_v1')
D=G[:,2]-G[:,0]; rng=np.random.default_rng(1); sg=rng.choice([-1,1],(4000,60)); mix=(32*D[h].mean()+28*D[e].mean())/60
for s in (0,.35,.5):
    P=[]
    for _ in range(4000):
        x=np.concatenate([rng.choice(D[h],32),rng.choice(D[e],28)])-s*mix; P.append((sg@x>=x.sum()-1e-9).mean())
    P=np.array(P); print('эффект',1-s,'0,0125: %.2f  0,025: %.2f'%((P<=.0125).mean(),(P<=.025).mean()))
