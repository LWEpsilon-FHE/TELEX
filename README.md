# TELEX

- [Ciphertext CPU](TELEX_ciphertext/CPU): packed CKKS transformer algorithms.
- [Ciphertext GPU](TELEX_ciphertext/GPU): CUDA implementation and optional host-backed evaluation keys.
- [Plaintext](TELEX_plaintext): latent transfer, HP/L2C candidates and selection.

Each directory has a minimal runnable example. Model weights are distributed
separately and are not needed by the small examples. Small cryptographic test
parameters are for correctness checks, not deployment security.

Third-party license notices are retained in the corresponding directories.
