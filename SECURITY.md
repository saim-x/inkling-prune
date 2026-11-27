# Security Policy

## Reporting a Vulnerability

If you discover a security issue in `inkling-prune` (for example, unsafe deserialization,
credential handling bugs, or supply-chain integrity issues in released artifacts), please
report it privately rather than opening a public issue.

- **Contact:** Muhammad Saim (`x_aci@hotmail.com`)
- **Expected Response Time:** Within 72 hours.

## Artifact Integrity

All official model releases published under `https://huggingface.co/saimcodes` include:

1. `SHA256SUMS` covering all weight shards, GGUF files, vision projectors, and speculative drafters.
2. `pruning_manifest.json` recording the exact upstream commit SHA, calibration dataset hashes,
   decontamination counts, and per-layer retained expert indices.

Always verify checksums before deploying downloaded weights.

## Secret Hygiene

`inkling-prune` never stores, logs, or commits API tokens. Hugging Face operations read
credentials exclusively from the `HF_TOKEN` environment variable or the standard local
Hugging Face CLI credential store.
