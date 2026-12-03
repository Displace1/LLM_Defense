"""Download every BBH config into the shared HF cache. Login node only."""
import os

os.environ["HF_HOME"] = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf"
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("HF_DATASETS_OFFLINE", None)
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["HF_DATASETS_OFFLINE"] = "0"

from datasets import load_dataset

CONFIGS = [
    "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa",
    "dyck_languages", "formal_fallacies", "geometric_shapes", "hyperbaton",
    "logical_deduction_five_objects", "logical_deduction_seven_objects",
    "logical_deduction_three_objects", "movie_recommendation", "multistep_arithmetic_two",
    "navigate", "object_counting", "penguins_in_a_table",
    "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection",
    "snarks", "sports_understanding", "temporal_sequences",
    "tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects", "web_of_lies", "word_sorting",
]

ok = 0
for name in CONFIGS:
    ds = load_dataset("lukaemon/bbh", name, split="test")
    print(f"OK {name} n={len(ds)}", flush=True)
    ok += 1
print(f"PREFETCH_DONE {ok}/{len(CONFIGS)}")
