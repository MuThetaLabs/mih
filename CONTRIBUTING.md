# Contributing to Mih (`MuThetaLabs/mih`)

Thank you for contributing to **Mih** (Apache-2.0). This guide covers our codec verification gates, Lean 4 proof requirements, and pull-request checklist.

## 1. Codec and Proof Verification Gates

1. **Zero-LUT invariant:** Any change to `TQT` / `MIH1` weight or KV unpackers must preserve register-only ALU decoding (zero shared-memory lookup tables) and finite IEEE-754 scale bounds.
2. **Lean 4 proof check:** Any modification to verified decode or fused-GEMV specifications must pass `lake build` in Lean `4.36.0` with `0 sorry` and standard axioms only.
3. **Bit-exact reconstruction:** Confirm `0` reconstruction mismatches against the reference encoder/decoder across all boundary values.
4. **Public benchmarks only:** Quality claims in PRs or docs must cite standardized third-party public benchmarks (with matching same-protocol reference runs when reporting `%` retention) and keep `max_tokens=131,072` for agentic/long-context checks.

## 2. Pull Request Checklist

- [ ] Unit tests and pack verifier pass cleanly.
- [ ] Lean 4 proofs build with `0 sorry` (if spec or kernel math changed).
- [ ] `Native Vision (BF16)` (`visual.*`) untouched-precision invariant preserved.
- [ ] Contributions are licensed under **Apache-2.0**.
