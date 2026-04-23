"""Static defaults for MolForge.

These constants describe the historical data format and tokenizer conventions
that the rest of the package is built on. Changing any value here changes
on-disk compatibility; do so with care.
"""

from __future__ import annotations

TRAIN_DATA = "train"
VALID_DATA = "test"  # historical naming: the shipped validation files were suffixed `.test`
TEST_DATA = "test"
SP_NAME = "vocab_sp"

fp_names = [
    "MACCS",
    "Avalon",
    "RDK4",
    "RDK4-L",
    "HashAP",
    "TT",
    "HashTT",
    "ECFP0",
    "ECFP2",
    "ECFP4",
    "FCFP2",
    "FCFP4",
    "AEs",
    "morgan4096",
]

fp_vocab_sizes: dict[str, int] = {
    "MACCS": 160,
    "Avalon": 516,
    "RDK4": 2052,
    "RDK4-L": 2052,
    "HashAP": 1992,
    "TT": 54973,
    "HashTT": 2052,
    "ECFP0": 98,
    "ECFP2": 2052,
    "ECFP4": 2052,
    "FCFP2": 1492,
    "FCFP4": 2052,
    "AEs": 54076,
    "morgan4096": 4100,  # 4096 on-bits + 4 reserved token ids
}

trg_seq_len = 130

fp_seq_lens: dict[str, int] = {
    "MACCS": 107,
    "Avalon": 470,
    "RDK4": 290,
    "RDK4-L": 210,
    "HashAP": 275,
    "TT": 125,
    "HashTT": 118,
    "ECFP0": 25,
    "ECFP2": 65,
    "ECFP4": 104,
    "FCFP2": 51,
    "FCFP4": 86,
    "AEs": 66,
    "morgan4096": 104,
}

trg_vocab_sizes: dict[str, int] = {
    "smiles": 101,
    "selfies": 205,
}

pad_id = 0
sos_id = 1
eos_id = 2
unk_id = 3
character_coverage = 1.0
sp_model_type = "word"

# Transformer / training hyperparameters (historic defaults)
num_heads = 8
num_layers = 6
dim_model = 512
dim_ff = 2048
dim_k = dim_model // num_heads
dropout_rate = 0.1

train_step_default = int(5e5)
beam_size_default = 10
learning_rate_default = 5e-4

# Noam-with-restarts defaults reproducing the historical CustomOptim(5, 5000)
noam_factor_default = 5.0
noam_warmup_default = 5000
noam_cycle_default = 50000
