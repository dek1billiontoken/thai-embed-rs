# MTEB leaderboard submission: thai-embed-static-512

The files here are for submitting the model to the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard).

| File | Goes to |
|---|---|
| `thai_embed_models.py` | `mteb/models/model_implementations/` in [embeddings-benchmark/mteb](https://github.com/embeddings-benchmark/mteb) |
| `results/JonusNattapong__thai-embed-static-512/<revision>/` | `results/` in [embeddings-benchmark/results](https://github.com/embeddings-benchmark/results) |

`<revision>` is the model's Hugging Face commit, `d5f5729e5c667fc535d9ca36967307f0d46bef62`.

## Reproduce

The results were produced on CPU with mteb 2.x and sentence-transformers 6.3. To reproduce them:

```bash
pip install mteb sentence-transformers
python evaluate.py ./cache .    # loads the model from Hugging Face at the pinned revision
```

The mean over the 15 tasks of `MTEB(tha, v1)` is 52.92. `ModelMeta.zero_shot_percentage` gives 40%.

## Training data disclosure

`training_datasets` declares the following:

- F2LLM-v2's own training data, because the student is distilled from F2LLM-v2-330M;
- the train splits of MIRACL, Mr. TyDi, MLDR and WebFAQ, which were used for the contrastive pairs.

No test or dev split was used. Every evaluation text of `MTEB(tha, v1)` was filtered out of the training data, by exact match and by character 16-gram overlap.
