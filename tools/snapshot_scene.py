"""Export a saved scene to a portable, version-controlled baseline.

Run from the repository: python tools/snapshot_scene.py <saved.json> <baseline.json>
The source is never changed. Model references inside this repository become
relative to the destination JSON; external source/provenance metadata is kept.
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from skin_tracker.config import load_config, save_config


def snapshot(source, destination):
    destination = Path(destination).resolve()
    data = load_config(source)
    settings = data.get("system_calibration")
    if settings is not None:
        bundled = ROOT/"vendor/robot_calibration"
        if bundled.is_dir():settings["source_root"] = str(bundled)
        # Reports are runtime artifacts, not part of a scene's reproducible inputs.
        settings["last_result"] = ""
    def portable(value):
        if isinstance(value,dict):return {k:portable(v) for k,v in value.items()}
        if isinstance(value,list):return [portable(v) for v in value]
        if isinstance(value,str):
            path = Path(value)
            if path.is_absolute() and path.is_relative_to(ROOT):
                return Path(os.path.relpath(path,destination.parent)).as_posix()
        return value
    save_config(portable(copy.deepcopy(data)),destination)
    load_config(destination)  # Fail here if any runtime model reference broke.
    return destination


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    print(snapshot(args.source,args.destination))
