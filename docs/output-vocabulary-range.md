# Contiguous output vocabulary

This fork supports a contiguous output projection for Llama decoder contexts.
Set `llama_context_params.output_start` and `output_count` before creating the
context. A zero count preserves the complete vocabulary and requires a zero
start. The selected interval must be nonempty and fit inside the vocabulary.

The input embedding and global token IDs are unchanged. Only the output weight
rows are viewed before multiplication. Tied embeddings remain intact. LoRA
lookup uses the original weight tensor, then views the same rows of each
adapter's B matrix. Logits allocation, transfer, indexing, and reordering use
the selected width.

`llama_n_output_tokens(ctx)` returns the logits row width and
`llama_output_token_start(ctx)` returns its first global token ID. Column `j`
therefore scores global token `output_start + j`. Consumers must use custom
sampling. Normal host/backend samplers, encoder/embedding modes, and optimizer
initialization require a full-vocabulary context. Existing full-vocabulary
contexts retain their original behavior.

The context parameter structure has changed. Rebuild callers with matching
headers and libraries. The output interval is fixed for the context lifetime,
including graph reservation and pipeline preparation.

Sparse output rows use the existing `llama_batch.logits` flags independently
of the vocabulary interval. Only rows marked for output are projected. A batch
with every flag zero updates KV without returning logits. Skipped output rows
still participate in the attention and KV computations required by later rows.

Validation in ime-core covers full versus restricted projection on CPU/Vulkan,
compact sparse rows, KV-only prefill, session isolation, independently replayed
cache corrections, and mixed BPE draft edits. Projection is compared with the
same input and row mask, avoiding changes in quantized kernel shapes. Batched
versus single-token inference is tested separately with numeric tolerances.

Implementation and validation were assisted by Codex.
