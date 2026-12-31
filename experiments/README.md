# Experiments

Studies of vLLM itself, run on Modal. They are separate from the final project: nothing here is part of the gateway, and the gateway does not depend on anything here.

| Folder | Question |
| --- | --- |
| [`kv-cache/`](kv-cache/README.md) | Does vLLM's real cache size and concurrency match the math from each model's config, and what does a smaller cache buy in decode speed? |
