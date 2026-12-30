# Cracken Frontier 1.0 — connected trainer

The UI is now wired to the actual Cracken 1.0 TensorFlow.js training and inference engine. The training progress is no longer simulated. Chat generation uses the active model weights. Benchmark prompts are actually sent to the model; reported scores are explicitly heuristic keyword scores.

The original compact model architecture and the two dataset files are preserved. This build has not been runtime-tested on every browser/device; validate on the target device before treating it as a stable release.
