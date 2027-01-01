import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


@pytest.fixture(scope="session")
def tiny_cache(tmp_path_factory):
    """Six small synthetic bench images cached like a real cohort (4 train, 2 val)."""
    from make_targets import targets_fields
    from tangentnet.data import save_record
    from tangentnet.synth import make_bench_image

    d = tmp_path_factory.mktemp("cache")
    index = []
    for i in range(6):
        b = make_bench_image(100 + i, size=256, fov_diameter=240)
        rec = dict(
            rgb=b["rgb"],
            fov=b["fov"],
            gt=b["gt"],
            les_HE=b["les_HE"],
            les_MA=b["les_MA"],
            junctions_gt_json=np.array(json.dumps(b["junctions_exact"])),
        )
        rec.update(targets_fields(b["gt"], b["fov"]))
        rid = f"img{i}"
        save_record(str(d), rid, rec)
        index.append(dict(id=rid, split="train" if i < 4 else "val", cls="synthetic", has_gt=True))
    json.dump(index, open(d / "index.json", "w"))
    return str(d)
