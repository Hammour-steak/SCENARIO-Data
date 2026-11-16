# Collision proxies

The runtime archive supplies the collision meshes of objects, supports and
rooms, and this directory keeps their index in Git.
[catalog.json](catalog.json) summarizes the 131 assets the pipeline samples, and
[objects/records.jsonl](objects/records.jsonl) stores one record per asset with
its ID, source file, role and collision proxy.

Install the meshes from the repository root.

```bash
python3 pipeline/generate.py --setup-only
```

The [setup section](../../pipeline/README.md#setup) of the generation guide
describes the downloads, and
[THIRD_PARTY_ASSETS.json](../THIRD_PARTY_ASSETS.json) lists the source models
and their licenses.
