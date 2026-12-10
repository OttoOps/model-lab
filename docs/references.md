# References

Papers, whitepapers and model cards this project builds on. They are linked
here rather than copied, because their authors hold the rights to the text.

- [Recursive Language Models](https://arxiv.org/abs/2512.24601), Alex L. Zhang, Tim Kraska, Omar Khattab (MIT). The RLM paradigm this harness trains models for.
- [Recursive Language Models Meet Uncertainty: The Surprising Effectiveness of Self-Reflective Program Search for Long Context](https://arxiv.org/abs/2603.15653), Keivan Alizadeh, Parshin Shojaee, Minsik Cho, Mehrdad Farajtabar (Apple). SRLM routing, multi-trajectory generation and uncertainty-guided selection.
- [AutoMem: Automated Learning of Memory as a Cognitive Skill](https://arxiv.org/abs/2607.01224). The memory-scaffold optimization loop behind `model_lab.scaffold_loop`.
- [Fine-tuning Large Language Models for Domain Adaptation: Exploration of Training Strategies, Scaling, Model Merging and Synergistic Capabilities](https://arxiv.org/abs/2409.03444), Wei Lu, Rachel K. Luu, Markus J. Buehler (MIT LAMM). The CPT + SFT + SLERP recipe behind `model_lab.merge.slerp_merge`.
- [Bonsai 27B: full 27B-class reasoning in binary and ternary transformer weights](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/bonsai-27b-whitepaper.pdf), PrismML. Vendor whitepaper; get it from PrismML.
- [Ternary Bonsai 8B: ternary (1.58-bit) language models at 8B, 4B and 1.7B scale](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/ternary-bonsai-8b-whitepaper.pdf), PrismML. Vendor whitepaper; get it from PrismML.
- [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), Qwen team. The weights-lab survey cites a 2026-12-09 snapshot of this card (repo sha c93e56b88723044caa5fb44d752795e41f7a0cc8).
- [Qwen4-35B-A3B benchmark chart](https://huggingface.co/Qwen/Qwen4-35B-A3B), Qwen team. The score chart from the same model card.
