"""Match clock (seconds remaining) read by eye, from datasets/aegiscr_val_v1/clock.json."""

from aegiscr.evaluation import load_split

CLOCK_GT = {r["frame"]: r["seconds_remaining"] for r in load_split("clock", only_available=False)}
