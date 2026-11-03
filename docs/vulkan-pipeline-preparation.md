# Vulkan pipeline preparation

This fork adds `llama_prepare_pipelines` for applications that prepare Vulkan
pipelines before their first decode. It requires a system ggml with
`ggml_backend_sched_graph_prepare`, such as `llavon-ime/ggml` commit
`80b8081c627deee05ebcf377f64746b58b4b82c7`. Configure with
`-DLLAMA_USE_SYSTEM_GGML=ON` and set `CMAKE_PREFIX_PATH` to its installation.
The bundled ggml does not provide this API.

The function constructs one representative single-sequence graph using the
existing graph reservation path, then asks the scheduler to prepare backend
pipelines. It does not evaluate tensors, modify KV state, or increment model
evaluation counters. The caller must serialize it with other context operations.

- `n_tokens` must fit in the microbatch and sequence context.
- `n_outputs` must be between one and `n_tokens`.
- `full_kv=true` uses the full memory extent. With the standard KV cache,
  `full_kv=false` uses a padded short extent without changing cache metadata.
- `allow_compile=false` probes pipeline availability without allowing compilation.
  `GGML_STATUS_ABORTED` means a pipeline needs compilation;
  `GGML_STATUS_FAILED` covers invalid input, unsupported probing, or other errors.
- `allow_compile=true` creates missing pipelines and reports cache hits,
  compilation requirements, and unprobed creations in `result`.

Applications choose representative shapes and save the ggml Vulkan pipeline
cache after preparation. Other runtime shapes may still need new pipelines.
Existing in-memory pipeline handles do not increment creation counters.

The build also includes the vcpkg packaging adjustments for external HTTP,
image and audio headers, CMake package discovery, and pkg-config dependencies.
The vcpkg port can consume this branch without applying source patches.
