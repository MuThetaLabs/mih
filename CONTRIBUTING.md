# Contributing to TQT

Contributions, hardware parity reports, and bug fixes are welcome under the repository's `Apache-2.0` license.

## Before opening a pull request

1. Run the offline CPU test suite (no GPU required):
   ```bash
   TQT_FORBID_GPU=1 OMP_NUM_THREADS=1 python -B -m pytest -p no:cacheprovider -v tests/
   ```
2. Run repository hygiene and Lean code-hash verification:
   ```bash
   python -B scripts/naming_audit.py
   python -B scripts/lean_code_hash.py --check
   python -B scripts/verify_manifest.py
   ```
3. If your PR changes tracked files, refresh `MANIFEST.json`:
   ```bash
   python -B scripts/verify_manifest.py --write
   ```
4. Never commit model weights, checkpoints, `.gguf` / `.safetensors` files, private credentials, or `__pycache__` directories.

## Reporting benchmark or parity results

Include exact GPU/SoC model, power limit (if capped), CUDA/Metal toolchain version, model identifier, and whether measurements reflect active VRAM batching or warm RAM-parked hot-swap.
