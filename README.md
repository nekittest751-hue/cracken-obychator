# Cracken Frontier Trainer 1.0

This is the redesigned Frontier UI connected to the existing Cracken 1.0 browser Transformer engine.

## Run
Serve the project directory over HTTP (recommended), then open `trainer/index.html`.
The page attempts to load both bundled datasets automatically from `../datasets/`.
If the browser blocks local-file fetches, use **LOAD JSONL** and select both files from `datasets/`.

TensorFlow.js 4.22.0 is loaded from jsDelivr, so an internet connection is required.

## Connected features
- Train button calls the actual TensorFlow.js training loop in `trainer/engine.js`.
- Progress, epoch, loss, parameter count and sample count come from the engine.
- Left chat calls autoregressive generation using the current trained weights.
- Benchmark sends six prompts to the current model and scores returned text with transparent keyword heuristics.
- Export/import saves and restores model weights and vocabulary.

## Important limitations
- This is a tiny character-level decoder Transformer with one causal self-attention block and a feed-forward block, not a modern production LLM.
- The supplied 15,000-row corpus is synthetic/template-based. It should not be treated as a verified factual corpus.
- The benchmark is a smoke test based on keyword presence, not a reliable measure of reasoning or correctness.
- Browser memory and speed depend on device. Start with context 16/32, embedding 16/32, 1 epoch and 100–240 sequences on mobile.
