import sys, mteb
sys.path.insert(0, sys.argv[2])
from thai_embed_models import thai_embed_static_512 as meta
cache = sys.argv[1]
tasks = mteb.get_benchmark("MTEB(tha, v1)").tasks
print("zero-shot %:", meta.zero_shot_percentage(tasks) if hasattr(meta, "zero_shot_percentage") else "n/a", flush=True)
model = meta.load_model(device="cpu")
res = mteb.evaluate(model, tasks, cache=mteb.cache.ResultCache(cache))
sc = []
for r in res.task_results:
    s = r.get_score() * 100; sc.append(s); print(f"{r.task_name}\t{s:.2f}", flush=True)
print(f"MEAN\t{sum(sc)/len(sc):.2f}  ({len(sc)} tasks)")
