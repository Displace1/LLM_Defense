import json, shutil
from pathlib import Path
out=Path("experiments/_k2_icl_score_test")
(out/"prompts").mkdir(exist_ok=True)
meta={"verification":{"symbolic":{"checked":4800},"bbh":{"checked":600}},"symbolic":{"n_unique_prompts":4000},"bbh":{"n_prompts":600}}
(out/"prompts/meta.json").write_text(json.dumps(meta))
print(out.resolve())
