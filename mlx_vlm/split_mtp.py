"""Extract a model's native MTP tensors into a standalone MLX drafter.

Dispatches by base ``model_type`` through the ``MTP_SPLITTERS`` registry. With
no ``--model-type`` the base type is detected from the source config and MTP
tensors are confirmed present.
"""

import argparse
import json
from glob import escape
from pathlib import Path
from typing import Optional

from .speculative.drafters.mtp_split import (
    MTP_SPLITTERS,
    MTPSplitter,
    detect_mtp_splitter,
    get_mtp_splitter,
)
from .utils import get_model_path


def _get_split_source(
    source: str,
    splitter: Optional[MTPSplitter],
    *,
    revision: Optional[str],
    force_download: bool,
) -> Path:
    source_path = Path(source)
    if source_path.exists():
        return source_path

    source_path = get_model_path(
        source,
        revision=revision,
        force_download=force_download,
        allow_patterns=["config.json", "model.safetensors.index.json"],
    )
    config_path = source_path / "config.json"
    if not config_path.is_file():
        return source_path
    source_config = json.loads(config_path.read_text())
    splitter = splitter or get_mtp_splitter(source_config=source_config)
    if splitter is None:
        return source_path

    shards = splitter.indexed_selection(
        source_path, splitter.read_text_config(source_config)
    )
    weights = [escape(filename) for filename in shards] or ["*.safetensors"]
    return get_model_path(
        source,
        # A branch or tag can move between discovery and download.
        revision=source_path.name,
        force_download=force_download,
        allow_patterns=[*weights, *splitter.tokenizer_files],
    )


def split_mtp(
    source: str,
    output: str,
    *,
    model_type: Optional[str] = None,
    revision: Optional[str] = None,
    block_size: Optional[int] = None,
    force_download: bool = False,
    q_bits: Optional[int] = None,
    q_group_size: Optional[int] = None,
    q_mode: Optional[str] = None,
) -> Path:
    splitter = None
    if model_type is not None:
        splitter = get_mtp_splitter(model_type)
        if splitter is None:
            raise ValueError(
                f"No MTP splitter registered for model_type={model_type!r}. "
                f"Known: {sorted(MTP_SPLITTERS)}"
            )
    source_path = _get_split_source(
        source, splitter, revision=revision, force_download=force_download
    )
    if splitter is None:
        splitter = detect_mtp_splitter(source_path)
        if splitter is None:
            raise ValueError(
                f"No native MTP tensors / registered splitter for {source!r}. "
                f"Known base model types: {sorted(MTP_SPLITTERS)}. "
                f"Pass --model-type to force a specific splitter."
            )

    return splitter.split(
        str(source_path),
        output,
        block_size=block_size,
        q_bits=q_bits,
        q_group_size=q_group_size,
        q_mode=q_mode,
    )


def configure_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract native MTP tensors into a standalone MLX drafter."
    )
    parser.add_argument("--model", "--source", dest="source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--model-type",
        default=None,
        help=f"Force a splitter (default: detect). One of {sorted(MTP_SPLITTERS)}.",
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--q-bits", type=int, default=None)
    parser.add_argument("--q-group-size", type=int, default=None)
    parser.add_argument(
        "--q-mode",
        choices=["affine", "mxfp4", "nvfp4", "mxfp8"],
        default=None,
        help="MTP quantization mode; mode-specific bits/group defaults are used.",
    )
    return parser


def main():
    args = configure_parser().parse_args()
    output = split_mtp(**vars(args))
    print(f"Wrote MTP drafter to {output}")


if __name__ == "__main__":
    main()
