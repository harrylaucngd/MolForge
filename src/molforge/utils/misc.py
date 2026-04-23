"""Small helpers that don't belong anywhere else."""

from __future__ import annotations

import re
import socket
from contextlib import closing


_SMILES_TOKEN_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


def smiles_tokenizer(smi: str) -> list[str]:
    """Tokenize a SMILES string (or reaction) with the historical MolForge regex.

    Raises ``AssertionError`` if the tokenization is not lossless. Callers
    that want to skip malformed molecules should wrap this in ``try``.
    """
    tokens = _SMILES_TOKEN_RE.findall(smi)
    assert smi == "".join(tokens), f"SMILES tokenizer dropped characters: {smi!r}"
    return tokens


def selfies_tokenizer(s: str) -> list[str]:
    """Tokenize a SELFIES string using the ``selfies`` library."""
    import selfies as sf  # local import: selfies is heavy / optional at runtime

    return list(sf.split_selfies(s))


def find_free_port() -> str:
    """Return a free TCP port as a string (for DDP init)."""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return str(s.getsockname()[1])
