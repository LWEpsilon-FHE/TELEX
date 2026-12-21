# TELEX
**This is official implementation of You Can’t Read My Mind: Non-Interactive Secure Autoregressive LLM Inference.**

Our code is in these three folders which contain CPU and GPU implementations of TELEX ciphertext experiments and plaintext experiments.  
- [Ciphertext CPU](TELEX_ciphertext/CPU): CPU implementation of TELEX.
- [Ciphertext GPU](TELEX_ciphertext/GPU): GPU CUDA implementation of TELEX.
- [Plaintext](TELEX_plaintext): latent transfer, HP/L2C candidates and selection.

Installation and running commands are in each directory. 

## Demo 📠
We have provided demo to try latent transfering! (no slow FHE involved 🏃)

[Click Here](https://huggingface.co/spaces/EPCcc/TELEX)

## TELEX Models Weight Download

* Sim-CoT-Llama3-3B -> Llama-1B: [TELEX-3B-1B](https://huggingface.co/EPCcc/TELEX-Llama-3B-to-Llama-1B)
* Sim-CoT-Llama3-3B -> Qwen3-0.6B: [TELEX-3B-0.6B](https://huggingface.co/EPCcc/TELEX-Llama-3B-to-Qwen-0.6B)
* Sim-CoT-Qwen3-4B -> Qwen3-0.6B: [TELEX-4B-0.6B](https://huggingface.co/EPCcc/TELEX-Qwen3-4B-to-Qwen3-0.6B)
* Coconut-GPT-2 -> Pythia14M: [TELEX-124M-14M](https://huggingface.co/EPCcc/TELEX-Coconut-GPT2-Pythia14M)
