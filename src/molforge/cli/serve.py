"""``molforge serve``: minimal Gradio demo (replaces the old web_api.py)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..config.defaults import fp_names
from ..inference import Predictor
from ..utils.paths import default_ckpt_dir, default_sp_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--fp", required=True, choices=fp_names)
    p.add_argument("--model_type", required=True, choices=["smiles", "selfies"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--sp_dir", type=str, default=None)
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.add_argument("--legacy_pe", action=argparse.BooleanOptionalAction, default=True)
    return p


def main(args: argparse.Namespace) -> int:
    import gradio as gr

    ckpt_dir = Path(args.ckpt_dir).expanduser().resolve() if args.ckpt_dir else default_ckpt_dir()
    sp_dir = Path(args.sp_dir).expanduser().resolve() if args.sp_dir else default_sp_dir()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ckpt_dir / ckpt_path

    predictor = Predictor.from_checkpoint(
        ckpt_path, fp=args.fp, model_type=args.model_type, sp_dir=sp_dir, legacy_pe=bool(args.legacy_pe)
    )

    def infer(bits: str, decode: str, beam_size: int) -> str:
        out = predictor.predict(bits.strip(), decode=decode, beam_size=beam_size)
        if isinstance(out, tuple):
            out = out[0]
        if isinstance(out, list):
            out = out[0]
        return str(out).replace(" ", "")

    with gr.Blocks(title="MolForge") as demo:
        gr.Markdown(f"# MolForge — {args.fp} → {args.model_type}")
        with gr.Row():
            with gr.Column():
                bits = gr.Textbox(label="Morgan on-bit indices (space-separated)", lines=3)
                decode = gr.Radio(["greedy", "beam"], label="Decode", value="greedy")
                beam_size = gr.Slider(1, 32, step=1, value=10, label="Beam size")
                btn = gr.Button("Run")
            out = gr.Textbox(label="Predicted molecule", lines=2)
        btn.click(infer, [bits, decode, beam_size], out)

    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


def entrypoint() -> int:
    return main(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(entrypoint())
