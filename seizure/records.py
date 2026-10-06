"""Which recordings to use, and where the doctors marked the seizures.

The CHB-MIT Scalp EEG Database (Shoeb, 2009) holds long scalp EEG recordings
of children with epilepsy at Boston Children's Hospital. Each patient folder
has a summary file listing every recording and the start and end, in seconds,
of each seizure an expert marked. Data licence: Open Data Commons Attribution
v1.0. Cite: Goldberger et al., PhysioBank, PhysioToolkit and PhysioNet,
Circulation 101(23), 2000.
"""

import json
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PATIENTS = ["chb01", "chb03", "chb05", "chb08", "chb10"]
SEIZURE_FREE_PER_PATIENT = 4
SEED = 2026

MIRRORS = [
    "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0",  # PhysioNet's open data copy on AWS
    "https://physionet.org/files/chbmit/1.0.0",
]
RAW = Path("data") / "raw"
INDEX = Path("data") / "records.json"


def parse_summary(text):
    """Recordings in a patient's summary file, with their seizures in seconds."""
    records = []
    for block in re.split(r"\n(?=File Name:)", text):
        name = re.search(r"File Name:\s*(\S+\.edf)", block)
        if not name:
            continue
        starts = [int(s) for s in re.findall(r"Seizure(?: \d+)? Start Time:\s*(\d+)", block)]
        ends = [int(s) for s in re.findall(r"Seizure(?: \d+)? End Time:\s*(\d+)", block)]
        if len(starts) != len(ends):
            raise ValueError(f"unpaired seizure times in {name.group(1)}")
        records.append({"file": name.group(1), "seizures": [list(p) for p in zip(starts, ends)]})
    return records


def _fetch(path, target, attempts=4):
    """Download one file, trying each mirror and retrying brief network
    failures, without leaving partial files behind."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    last_error = None
    for attempt in range(attempts):
        if attempt:
            time.sleep(5 * 2**attempt)
        for base in MIRRORS:
            try:
                with urllib.request.urlopen(f"{base}/{path}", timeout=120) as response, open(part, "wb") as out:
                    expected = int(response.headers.get("Content-Length", 0))
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                if expected and part.stat().st_size != expected:
                    raise IOError(f"{path}: got {part.stat().st_size} of {expected} bytes")
                part.replace(target)
                return target
            except Exception as error:  # try the next mirror, then wait and retry
                last_error = error
    raise RuntimeError(f"could not download {path}: {last_error}")


def choose_records():
    """All recordings with a seizure, plus a fixed random sample of seizure-free ones."""
    rng = random.Random(SEED)
    chosen = {}
    for patient in PATIENTS:
        summary = RAW / patient / f"{patient}-summary.txt"
        if not summary.exists():
            _fetch(f"{patient}/{patient}-summary.txt", summary)
        records = parse_summary(summary.read_text(encoding="latin-1"))
        with_seizures = [r for r in records if r["seizures"]]
        without = [r for r in records if not r["seizures"]]
        chosen[patient] = with_seizures + rng.sample(without, SEIZURE_FREE_PER_PATIENT)
        chosen[patient].sort(key=lambda r: r["file"])
    INDEX.parent.mkdir(exist_ok=True)
    INDEX.write_text(json.dumps(chosen, indent=1))
    return chosen


def download(workers=8):
    """Fetch every chosen recording that is not already on disk."""
    chosen = choose_records()
    jobs = [(f"{p}/{r['file']}", RAW / p / r["file"]) for p, recs in chosen.items() for r in recs]
    todo = [(path, target) for path, target in jobs if not target.exists()]
    print(f"{len(jobs)} recordings chosen, {len(todo)} to download")
    with ThreadPoolExecutor(workers) as pool:
        for done, target in enumerate(pool.map(lambda job: _fetch(*job), todo), 1):
            print(f"  {done}/{len(todo)} {target.name}", flush=True)
    return chosen


def load_index():
    return json.loads(INDEX.read_text())


if __name__ == "__main__":
    download()
