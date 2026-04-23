from parameters import *
from transformer import *
from fingerprints import *

import argparse
import heapq
import json
import math
import os
import re
import warnings
from functools import lru_cache

import numpy as np
import sentencepiece as spm
import selfies as sf

from rdkit import Chem
from rdkit import RDLogger
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolDescriptors
from openbabel import pybel
from openbabel import openbabel as ob

# Silence RDKit/OpenBabel warnings (e.g., aromaticity issues in raw data)
RDLogger.DisableLog('rdApp.*')
ob.obErrorLog.StopLogging()

import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torch.utils.data.distributed import DistributedSampler

# --- utils ---
# 1. Models
# 2. Metrics
# 3. DataLoader & Dataset
# 4. Custom LR scheduler/optim
# 5. Miscellaneous


# -------------------
# 1. Models

def build_model(args, print_=True):
    #print("Loading vocabs...")
    src_i2w = {}
    trg_i2w = {}

    with open(f"{args.src_sp_prefix}.vocab", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        word = line.strip().split('\t')[0]
        src_i2w[i] = word

    with open(f"{args.trg_sp_prefix}.vocab", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        word = line.strip().split('\t')[0]
        trg_i2w[i] = word

    if "output_only" not in args: 
        print(f"The size of src vocab is {len(src_i2w)} and that of trg vocab is {len(trg_i2w)}.")
    model = Transformer(src_vocab_size=len(src_i2w), trg_vocab_size=len(trg_i2w), args=args)
    #model = Transformer(src_vocab_size=len(src_i2w), trg_vocab_size=len(trg_i2w)).to(device)

    return model

def make_mask(src_input, trg_input, args):
    e_mask = (src_input != pad_id).unsqueeze(1)  # (B, 1, L)
    d_mask = (trg_input != pad_id).unsqueeze(1)  # (B, 1, L)

    nopeak_mask = torch.ones([1, trg_seq_len, trg_seq_len], dtype=torch.bool)  # (1, L, L)
    nopeak_mask = torch.tril(nopeak_mask).to(args.rank)  # (1, L, L) to triangular shape
    d_mask = d_mask & nopeak_mask  # (B, L, L) padding false

    return e_mask, d_mask


# -----------------
# 2. Metrics

def FpSimilarity(smiles1, smiles2,
                 metric=DataStructs.TanimotoSimilarity, #DiceSimilarity
                 fingerprint=rdMolDescriptors.GetMorganFingerprint,
                 rdLogger=False, # RDKit logger
                 **kwargs,):
    RDLogger.EnableLog('rdApp.*') if rdLogger else RDLogger.DisableLog('rdApp.*')
    try:
        mol1 = Chem.MolFromSmiles(smiles1, sanitize=True)
        mol2 = Chem.MolFromSmiles(smiles2, sanitize=True)
        if mol2 is not None and mol1 is not None:
            fp1 = fingerprint(mol1, **kwargs)
            fp2 = fingerprint(mol2, **kwargs)
            return metric(fp1, fp2)
        else:
            if rdLogger:
                warnings.warn(f'{smiles1=}, {smiles2=}')
            return 0
    except:
        return 0


def fpBitVec(mol, radius=2, nBits=4096):
    return AllChem.GetMorganFingerprintAsBitVect(mol,radius,nBits)

def morganfpTc(truth_smi, pred_smi, inchi_standardise=True):
    RDLogger.DisableLog('rdApp.*')
    try:
        pred_mol = Chem.MolFromSmiles(pred_smi)
        if pred_mol is None:
            return 0
        truth_mol = Chem.MolFromSmiles(truth_smi)
        if truth_mol is None:
            return 0
    except:
        return 0
    if inchi_standardise:
        pred_mol = Chem.MolFromInchi(Chem.MolToInchi(pred_mol))
        truth_mol = Chem.MolFromInchi(Chem.MolToInchi(truth_mol))
        if pred_mol is None or truth_mol is None:
            return 0 
    return DataStructs.TanimotoSimilarity(fpBitVec(truth_mol), fpBitVec(pred_mol))


def Tanimoto_coeff(s1, s2):
    c = len(set(s1)&set(s2))
    return float(c) / (len(s1) + len(s2) - c)


# -----------------
# 3. DataLoaders & Dataset

@lru_cache(maxsize=100000)
def _connection_inchikey_prefix(smiles):
    try:
        cleaned = smiles.replace(" ", "")
        mol = pybel.readstring("smi", cleaned)
        inchikey = mol.write("inchikey").strip()
        if not inchikey:
            return None
        return inchikey.split("-")[0]
    except Exception:
        return None

_exclude_inchikeys_cache = {}
STREAMING_FILESIZE_BYTES = 1 * 1024**3

def _load_exclude_inchikeys(path):
    if not path or not os.path.exists(path):
        return set()
    if path in _exclude_inchikeys_cache:
        return _exclude_inchikeys_cache[path]
    keys = set()
    with open(path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            key = line.strip().split(",")[0]
            if key:
                keys.add(key)
    _exclude_inchikeys_cache[path] = keys
    return keys

def _is_train_file(file_path):
    base = os.path.basename(str(file_path))
    return base == TRAIN_DATA or base.endswith(".train")


def _linecount_cache_path(file_path):
    return f"{file_path}.linecount.json"


def _read_linecount_cache(file_path):
    cache_path = _linecount_cache_path(file_path)
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        stat = os.stat(file_path)
        if payload.get("size") != stat.st_size:
            return None
        if payload.get("mtime_ns") != stat.st_mtime_ns:
            return None
        return int(payload["line_count"])
    except Exception:
        return None


def _write_linecount_cache(file_path, line_count):
    cache_path = _linecount_cache_path(file_path)
    stat = os.stat(file_path)
    payload = {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "line_count": int(line_count),
    }
    tmp_path = f"{cache_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp_path, cache_path)


def _count_lines(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def _get_line_count(file_path, args):
    cached = _read_linecount_cache(file_path)
    if cached is not None:
        return cached

    use_dist = (
        getattr(args, "ddp", False)
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    if use_dist:
        if getattr(args, "rank", 0) == 0:
            line_count = _count_lines(file_path)
            _write_linecount_cache(file_path, line_count)
        torch.distributed.barrier()
        cached = _read_linecount_cache(file_path)
        if cached is not None:
            return cached

    line_count = _count_lines(file_path)
    _write_linecount_cache(file_path, line_count)
    return line_count


def _use_streaming_loader(file_path, args):
    if getattr(args, "streaming_data", False):
        return True
    if not _is_train_file(file_path):
        return False
    try:
        return os.path.getsize(file_path) >= STREAMING_FILESIZE_BYTES
    except OSError:
        return False


def _encode_src_text(text, args, src_sp):
    tokenized = src_sp.EncodeAsIds(text.strip())
    return torch.LongTensor(pad_or_truncate(tokenized + [eos_id], args.src_seq_len))


def _encode_trg_text(text, args, trg_sp):
    tokenized = trg_sp.EncodeAsIds(text.strip())
    trg_input = [sos_id] + tokenized
    trg_output = tokenized + [eos_id]
    return (
        torch.LongTensor(pad_or_truncate(trg_input, args.trg_seq_len)),
        torch.LongTensor(pad_or_truncate(trg_output, args.trg_seq_len)),
    )


class StreamingCustomDataset(IterableDataset):
    def __init__(self, file_path, args, save_smiles=False, start_from=0):
        super().__init__()
        self.file_path = str(file_path)
        self.args = args
        self.save_smiles = save_smiles
        self.start_from = start_from
        self.rank = getattr(args, "rank", 0) if getattr(args, "ddp", False) else 0
        self.world_size = getattr(args, "world_size", 1) if getattr(args, "ddp", False) else 1

        total_lines = _get_line_count(self.file_path, args)
        remaining = max(0, total_lines - start_from)
        if hasattr(args, "num_samples") and args.num_samples is not None:
            remaining = min(remaining, int(args.num_samples))
        self.total_lines = remaining
        if self.world_size > 1:
            self.num_samples = int(math.ceil(self.total_lines / self.world_size))
        else:
            self.num_samples = self.total_lines

        if hasattr(args, "exclude_inchikeys_path") and args.exclude_inchikeys_path and _is_train_file(file_path):
            self.exclude_keys = _load_exclude_inchikeys(args.exclude_inchikeys_path)
        else:
            self.exclude_keys = set()

    def __len__(self):
        return self.num_samples

    def _iter_assigned_lines(self):
        logical_stop = self.start_from + self.total_lines
        with open(self.file_path, "r", encoding="utf-8") as f:
            for physical_idx, line in enumerate(f):
                if physical_idx < self.start_from:
                    continue
                if physical_idx >= logical_stop:
                    break
                logical_idx = physical_idx - self.start_from
                if logical_idx % self.world_size == self.rank:
                    yield line

    def _line_to_example(self, line, src_sp, trg_sp):
        try:
            t, s = line.strip().split('\t')
        except Exception:
            return None, "invalid"

        if self.exclude_keys:
            conn_key = _connection_inchikey_prefix(t)
            if conn_key and conn_key in self.exclude_keys:
                return None, "excluded"

        src_tensor = _encode_src_text(s, self.args, src_sp)
        input_trg_tensor, output_trg_tensor = _encode_trg_text(t, self.args, trg_sp)
        if self.save_smiles:
            return (src_tensor, input_trg_tensor, output_trg_tensor, t), None
        return (src_tensor, input_trg_tensor, output_trg_tensor), None

    def __iter__(self):
        src_sp = spm.SentencePieceProcessor()
        trg_sp = spm.SentencePieceProcessor()
        src_sp.Load(f"{self.args.src_sp_prefix}.model")
        trg_sp.Load(f"{self.args.trg_sp_prefix}.model")

        if self.rank == 0:
            print(f"Streaming source/target {self.file_path}")

        yielded = 0
        invalid = 0
        excluded = 0

        while yielded < self.num_samples:
            progress = False
            for line in self._iter_assigned_lines():
                example, reason = self._line_to_example(line, src_sp, trg_sp)
                if example is None:
                    if reason == "excluded":
                        excluded += 1
                    else:
                        invalid += 1
                    continue
                yield example
                yielded += 1
                progress = True
                if yielded >= self.num_samples:
                    break
            if yielded >= self.num_samples:
                break
            if not progress:
                raise RuntimeError(
                    f"Streaming dataset for {self.file_path} could not produce any valid samples "
                    f"for rank {self.rank}/{self.world_size}."
                )

        print(f"Number of invalid fingerprint inputs: {invalid}")
        if self.exclude_keys and self.rank == 0:
            print(f"Number of excluded molecules by InChIKey filter: {excluded}")

def get_data_loader(file_path, args, save_smiles=False, shuffle=True, start_from=0):
    if _use_streaming_loader(file_path, args):
        if getattr(args, "rank", 0) == 0:
            print(
                f"Using streaming dataloader for {file_path} "
                f"(workers forced to 0; file size exceeds {STREAMING_FILESIZE_BYTES} bytes or --streaming_data was set)."
            )
        dataset = StreamingCustomDataset(file_path, args, save_smiles=save_smiles, start_from=start_from)
        if args.ddp:
            batch_size = args.batch_size // args.world_size
        else:
            batch_size = args.batch_size
        return DataLoader(dataset, batch_size=batch_size, num_workers=0)

    src_sp = spm.SentencePieceProcessor()
    trg_sp = spm.SentencePieceProcessor()
    src_sp.Load(f"{args.src_sp_prefix}.model")
    trg_sp.Load(f"{args.trg_sp_prefix}.model")

    src_text_list,  trg_text_list  = [], []
    invalid = 0
    excluded = 0
    to_skip = 0
    exclude_keys = set()
    if hasattr(args, "exclude_inchikeys_path") and args.exclude_inchikeys_path and _is_train_file(file_path):
        exclude_keys = _load_exclude_inchikeys(args.exclude_inchikeys_path)
        if exclude_keys and getattr(args, "rank", 0) == 0:
            print(f"Loaded {len(exclude_keys)} exclude InChIKeys from {args.exclude_inchikeys_path}")
    print(f"Getting source/target {file_path}")
    with open(f"{file_path}", 'r', encoding="utf-8") as f:
        for line in f:
            if to_skip < start_from:
                to_skip += 1
                continue
            try:
                t, s = line.strip().split('\t')
            except Exception as e:
                print(line)
                invalid += 1
                continue

            if exclude_keys:
                conn_key = _connection_inchikey_prefix(t)
                if conn_key and conn_key in exclude_keys:
                    excluded += 1
                    continue

            src_text_list.append(s)
            trg_text_list.append(t)

            if "num_samples" in args and len(src_text_list) >= args.num_samples:
                break

    print(f"Number of invalid fingerprint inputs: {invalid}")
    if exclude_keys and getattr(args, "rank", 0) == 0:
        print(f"Number of excluded molecules by InChIKey filter: {excluded}")

    # print("Tokenizing & Padding src data...")
    src_list = process_src(src_text_list, args.src_seq_len, src_sp) # (sample_num, L)
    # print(f"The shape of src data: {np.shape(src_list)}")
    # print(src_list[:3])

    # print("Tokenizing & Padding trg data...")
    input_trg_list, output_trg_list = process_trg(trg_text_list, args.trg_seq_len, trg_sp) # (sample_num, L)
    # print(f"The shape of input trg data: {np.shape(input_trg_list)}")
    # print(f"The shape of output trg data: {np.shape(output_trg_list)}")

    if save_smiles:
        dataset = CustomDataset(src_list, input_trg_list, output_trg_list, trg_text_list)
    else:
        dataset = CustomDataset(src_list, input_trg_list, output_trg_list)
    if args.ddp:
        sampler = DistributedSampler(dataset, rank=args.rank, num_replicas=args.world_size)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size//args.world_size,
            shuffle=False,
            sampler=sampler,
            num_workers=args.workers
        )
    else:
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle)

    return dataloader

def pad_or_truncate(tokenized_text, seq_len):
    if len(tokenized_text) < seq_len:
        left = seq_len - len(tokenized_text)
        padding = [pad_id] * left
        tokenized_text += padding
    else:
        tokenized_text = tokenized_text[:seq_len]

    return tokenized_text

def process_src(text_list, seq_len, src_sp):
    tokenized_list = []
    for text in text_list:
        tokenized = src_sp.EncodeAsIds(text.strip())
        tokenized_list.append(pad_or_truncate(tokenized + [eos_id], seq_len))

    return tokenized_list

def process_trg(text_list, seq_len, trg_sp):
    input_tokenized_list = []
    output_tokenized_list = []
    for text in text_list:
        tokenized = trg_sp.EncodeAsIds(text.strip())
        trg_input = [sos_id] + tokenized
        trg_output = tokenized + [eos_id]
        input_tokenized_list.append(pad_or_truncate(trg_input, seq_len))
        output_tokenized_list.append(pad_or_truncate(trg_output, seq_len))

    return input_tokenized_list, output_tokenized_list

class CustomDataset(Dataset):
    def __init__(self, src_list, input_trg_list, output_trg_list, trg_text_list=None):
        super().__init__()
        self.src_data = torch.LongTensor(src_list)
        self.input_trg_data = torch.LongTensor(input_trg_list)
        self.output_trg_data = torch.LongTensor(output_trg_list)
        self.trg_text_list = trg_text_list

        assert np.shape(src_list)[0] == np.shape(input_trg_list)[0], "The shape of src_list and input_trg_list are different."
        assert np.shape(input_trg_list) == np.shape(output_trg_list), "The shape of input_trg_list and output_trg_list are different."

    def make_mask(self):
        e_mask = (self.src_data != pad_id).unsqueeze(1) # (num_samples, 1, L)
        d_mask = (self.input_trg_data != pad_id).unsqueeze(1) # (num_samples, 1, L)

        nopeak_mask = torch.ones([1, seq_len, seq_len], dtype=torch.bool) # (1, L, L)
        nopeak_mask = torch.tril(nopeak_mask) # (1, L, L) to triangular shape
        d_mask = d_mask & nopeak_mask # (num_samples, L, L) padding false

        return e_mask, d_mask

    def __getitem__(self, idx):
        if self.trg_text_list is not None:
            return self.src_data[idx], self.input_trg_data[idx], self.output_trg_data[idx], self.trg_text_list[idx]
        return self.src_data[idx], self.input_trg_data[idx], self.output_trg_data[idx]

    def __len__(self):
        return np.shape(self.src_data)[0]


# -----------------
# 4. Custom LR scheduler/optim

class CustomOptim():
    "Optim wrapper that implement cycling learning rates"
    def __init__(self, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor

    def step(self, i):
        rate = self.rate(i)
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self.optimizer.step()

    def rate(self, i):
        self._step += 1
        if (i) % 50000 == 0 and i > 0:
            self._step = self.warmup -1
        return self.factor * min(1.0, self._step / self.warmup) / max(self._step, self.warmup)

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)

    def zero_grad(self):
        self.optimizer.zero_grad()

    def state_dict(self):
        return self.optimizer.state_dict()

    def _get_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def consolidate_state_dict(self,):
        self.optimizer.consolidate_state_dict()


# ----------------
# 5. Miscellaneous

def smiles_tokenizer(smi):
    """
    Tokenize a SMILES molecule or reaction
    """
    import re
    pattern =  "(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
    regex = re.compile(pattern)
    tokens = [token for token in regex.findall(smi)]
    assert smi == ''.join(tokens)
    # return ' '.join(tokens), len(tokens)
    return tokens


def selfies_tokenizer(selfies):
    tokens = list(sf.split_selfies(selfies))
    #return ' '.join(tokens), sf.len_selfies(selfies)
    return tokens


def mol_with_atom_index(mol):
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx())
    return mol

def smiles_with_atom_idx(smiles):
    mol = mol_with_atom_index(Chem.MolFromSmiles(smiles))
    return Chem.MolToSmiles(mol)


def getSmarts(mol,atomID,radius):
    if radius>0:
        env = Chem.FindAtomEnvironmentOfRadiusN(mol,radius,atomID)
        atomsToUse=[]
        for b in env:
            atomsToUse.append(mol.GetBondWithIdx(b).GetBeginAtomIdx())
            atomsToUse.append(mol.GetBondWithIdx(b).GetEndAtomIdx())
        atomsToUse = list(set(atomsToUse))
    else:
        atomsToUse = [atomID]
        env=None
    symbols = []
    for atom in mol.GetAtoms():
        deg = atom.GetDegree()
        isInRing = atom.IsInRing()
        nHs = atom.GetTotalNumHs()
        symbol = '['+atom.GetSmarts()
        if nHs:
            symbol += 'H'
            if nHs>1:
                symbol += '%d'%nHs
        if isInRing:
            symbol += ';R'
        else:
            symbol += ';!R'
        symbol += ';D%d'%deg
        symbol += "]"
        symbols.append(symbol)
    try:
        smart = Chem.MolFragmentToSmiles(mol,atomsToUse,bondsToUse=env,atomSymbols=symbols, allBondsExplicit=True, rootedAtAtom=atomID)
    except (ValueError, RuntimeError) as ve:
        print('atom to use error or precondition bond error')
        return
    return atomID, smart


def getIdxSmarts(mol):
    info = {}
    fp = GetMorganFingerprint(mol, radius=1, bitInfo=info )

    info_temp = {}
    for bitId,atoms in info.items():
        exampleAtom,exampleRadius = atoms[0]
        description = getSmarts(mol,exampleAtom,exampleRadius)
        info_temp[bitId] = (exampleRadius,  description[-2], description[-1])

    return info_temp


def find_free_port():
    """ https://stackoverflow.com/questions/1365265/on-localhost-how-do-i-pick-a-free-port-number """
    import socket
    from contextlib import closing

    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(('', 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return str(s.getsockname()[1])


def download_checkpoints():
    import gdown
    import tarfile
    from .evaluate import test_evaluate
    from .parameters import root_dir

    # https://stackoverflow.com/questions/56857900/download-shared-google-drive-folder-with-python
    # https://stackoverflow.com/questions/25010369/wget-curl-large-file-from-google-drive/39225039#39225039
    # https://drive.google.com/file/d/1qD8JicIwjyxKKLYahKtbBzKhnUq0JBKx/view?usp=sharing
    url =  'https://drive.google.com/uc?id=1qD8JicIwjyxKKLYahKtbBzKhnUq0JBKx'
    file_id = '1qD8JicIwjyxKKLYahKtbBzKhnUq0JBKx'
    output = root_dir.joinpath('saved_models.tar.gz')

    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    gdown.download(url, output, quiet=False)
    print('The trained models are successfully downloaded.\n')

    print('*** Extracting archive file ***\n')
    cmd = 'tar -xvzf saved_models.tar.gz'
    os.system(cmd)

    print('--'*5, 'Testing checkpoints', '--'*5)
    print()
    test_evaluate(args)

