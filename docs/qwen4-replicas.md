# Qwen4 Q8 replica serving

Stage both stock GGUF parts on each HIP worker. Verify the [shard digests](../deploy/examples/qwen4-q8.sha256) from the model directory. Run this command on each worker with its own cache and an available loopback port.

```sh
dubu --backend hip -s server.max_concurrent_requests=8 -s ssd.offload=auto \
  serve "$MODEL_DIR/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
  --model-id qwen4-35b-a3b --ctx 1048576 --kv-dtype q8 \
  --host 127.0.0.1 --port 18971
```

The worker counts the rendered chat and reserves integral KV pages for the prompt and requested output. Full-context chat returns HTTP 400 for a request exceeding the fitted window and HTTP 503 with Retry-After when concurrent requests have reserved the remaining capacity. Model discovery reports the loaded window. During prefill, unavailable KV statistics appear as null.

On the ingress host, forward loopback ports 18972 and 18973 to the respective workers using authenticated SSH with pinned host keys. Use the [HAProxy configuration](../deploy/examples/qwen4-replicas.cfg). Set QWEN_TLS_PEM to the private PEM bundle and QWEN_AUTH_DIGESTS to a private file with the hexadecimal SHA-256 digest of each complete Authorization value, including its Bearer prefix. The proxy buffers up to 16 MiB per request and can retry a pre-admission 503 on the other worker. It exposes model discovery and chat. It strips the credential before forwarding traffic. Large bodies use the worker with the fewest active large requests. Ordinary requests prefer the other healthy worker during a long prefill.

Set QWEN_BIND to 127.0.0.1:18000 for acceptance. Verify both workers through TLS with short, above-512-Ki and near-1-Mi-token prompts. Include distant facts, read the actual prompt count and check generated answers. Compare concurrent configurations on identical traffic, then set QWEN_BIND to 0.0.0.0:8000 for the accepted profile. Remove the dedicated ingress and tunnel units and the two worker containers to roll back.

For reproducible mixed traffic, run the replay from an ingress client. Its JSON output includes actual prompt and output tokens, the retrieval answer, short completions during prefill, and throughput measured across the full run.

```sh
python3 benchmarks/external/probes/qwen4-replica-replay.py --url https://ingress.example:8000 \
  --ca "$TLS_CERT" --token-file "$TOKEN_FILE" --clients 8
```
