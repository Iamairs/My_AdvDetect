"""Load reviewed author numerical definitions, without training entrypoints."""
import ast
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import windows as wind

from advdetect.utils.config import project_root


def smgaa_author():
    path = project_root()/'third_party/smgaa/utils.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    ns = dict(np=np, torch=torch, nn=nn, F=F, wind=wind, math=math, random=random, os=os)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def sraw_author():
    path = project_root()/'third_party/sar_atr_transattack/attack/sraw.py'
    source = ast.parse(path.read_text(encoding='utf-8'))
    definitions = [n for n in source.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    class Base:
        def __init__(self, model, image, epsilon, alpha, steps, target, decay, random_start, norm, device):
            self.model, self.steps, self.target, self.decay, self.device = model, steps, target, decay, device
    ns = dict(torch=torch, nn=nn, np=np, MIFGSMAttack=Base, tqdm=lambda x: x)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def author_smgaa_loop_node():
    path = project_root()/'third_party/smgaa/SMGAA.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    # Execute the unmodified restart/search loop, with explicitly supplied
    # tensors and a SAVE=False namespace; no original dataset/weight loader.
    node = next(n for n in ast.walk(main) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'rest')
    return compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec')
