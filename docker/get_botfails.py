"""Download BotFails (5 GB): for each task, only the camera named in src/cfgs/config.yaml.

Usage: get_botfails.py <folder>
"""
import sys

from huggingface_hub import snapshot_download

C2 = ["industrial_robothon_buttons", "industrial_robothon_hatchAndProbe", "industrial_screws_sorting"]
C1 = ["domotic_dishTidyUp", "domotic_groceriesSorting", "domotic_makingCoffee", "domotic_pouringCoffee",
      "domotic_setTheTable", "domotic_vegetablesAndFruitsSorting", "industrial_soldering"]
pat = ["BotFails/labels/*"]
for cam, tasks in (("logitech_1", C1), ("logitech_2", C2)):
    for t in tasks:
        for d in (f"BotFails/normal_train/{t}_expert", f"BotFails/test/{t}_anomaly"):
            pat += [f"{d}/meta/*", f"{d}/data/*", f"{d}/videos/*/observation.images.{cam}/*"]
print(snapshot_download("kantine/BotFails", repo_type="dataset", revision="3478e49d91e1737eb76dfee2d81bb22617039c13",
                        allow_patterns=pat, local_dir=sys.argv[1], max_workers=2))
