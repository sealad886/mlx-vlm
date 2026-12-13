# Qwen4 MTP

This drafter runs the native multi-token prediction head embedded in Qwen4-MoE
and Qwen4-Exp checkpoints.

## Refresh the Qwen4-35B-A3B drafter

Qwen refreshed the MTP head on December 7, 2026. Use the updated drafter with
your existing Qwen4-35B-A3B MLX target. The splitter fetches the three indexed
shards that contain the head. [Qwen release commit](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)

```bash
python -m mlx_vlm.split_mtp \
  --model Qwen/Qwen4-35B-A3B \
  --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d \
  --output ./Qwen4-35B-A3B-MTP-1207

mlx_vlm.generate \
  --model ./Qwen4-35B-A3B-MLX \
  --draft-model ./Qwen4-35B-A3B-MTP-1207 \
  --draft-kind mtp --trust-remote-code \
  --max-tokens 128 --prompt "Explain speculative decoding in one paragraph."
```

For a new conversion, run `mlx_vlm.convert --mtp` from a build with Qwen4-MoE
MTP detection. It extracts the head from the original checkpoint and saves it
to `<mlx-path>-mtp` by default. Qwen4-MoE detection landed after v0.8.4.
[MLX-VLM PR #2911](https://github.com/Neywa-Labs/mlx-vlm/pull/2911)

## Qwen3.8-Flash-Next

```bash
python -m mlx_vlm.split_mtp \
  --model Qwen/Qwen3.8-Flash-Next \
  --output ./Qwen3.8-Flash-Next-MTP

mlx_vlm.generate \
  --model Qwen/Qwen3.8-Flash-Next \
  --draft-model ./Qwen3.8-Flash-Next-MTP \
  --draft-kind mtp \
  --max-tokens 128 \
  --prompt "Explain speculative decoding in one paragraph."
```

The native checkpoint contains one MTP layer, so the default draft block is
one speculative token. A larger `--draft-block-size` chains the same head
autoregressively; whether that is faster depends on prompt and hardware.

## Optional quantization

The head can be quantized independently when it is extracted:

```bash
python -m mlx_vlm.split_mtp \
  --model Qwen/Qwen3.8-Flash-Next \
  --output ./Qwen3.8-Flash-Next-MTP-3bit \
  --q-bits 3 \
  --q-group-size 32
```

A locally converted target model can be supplied to `--model` in the
generation command as well.
