"""Load discharge observations for the two NASA Ames demo cells."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import loadmat

# Mirror of the NASA Ames PCoE Battery Data Set by Saha and Goebel.
MIRROR_REPO = "Tianyou-Bai/NASA_PCoE_Battery-Aging-Prediction-"
MIRROR_REF = "560c2927a2d069b79911d78d7bead2d64ee6233c"
MIRROR_PATH = "Battery_Project/NASAdataset"
CHECKSUMS = {
    "B0005": "0eae4585baf3f200c09fe24c5ab884f1889679fc75206ca1aa19da704104f0b0",
    "B0048": "341219d38d8531e0a89ecaa18736b79e1547d22edea4a1d45357bb5bfeb7757d",
}
DATA_DIR = Path("data/nasa")


@dataclass(frozen=True)
class Protocol:
    batch: str
    ambient_c: int
    discharge_a: float
    cutoff_v: float


PROTOCOLS = {
    "B0005": Protocol("BatteryAgingARC-FY08Q4", 24, 2.0, 2.7),
    "B0048": Protocol("BatteryAgingARC_45_46_47_48", 4, 1.0, 2.7),
}


@dataclass(frozen=True)
class CellSeries:
    cell: str
    protocol: Protocol
    cycle: np.ndarray
    soh: np.ndarray
    skipped: int


def mirror_requests(path: str) -> tuple[tuple[Request, int], ...]:
    raw = f"https://raw.githubusercontent.com/{MIRROR_REPO}/{MIRROR_REF}/{path}"
    api = f"https://api.github.com/repos/{MIRROR_REPO}/contents/{path}?ref={MIRROR_REF}"
    return (
        (Request(raw), 5),
        (Request(api, headers={"Accept": "application/vnd.github.raw+json"}), 25),
    )


def fetch_cell(destination: Path, path: str, expected: str) -> None:
    failures = []
    for request, timeout in mirror_requests(path):
        try:
            with urlopen(request, timeout=timeout) as response:
                data = response.read()
        except (URLError, OSError, HTTPException) as error:
            failures.append(f"{request.host}: {error}")
            continue
        if sha256(data).hexdigest() != expected:
            failures.append(f"{request.host}: SHA-256 mismatch")
            continue
        with NamedTemporaryFile(dir=destination.parent, delete=False) as pending:
            temp = Path(pending.name)
            try:
                pending.write(data)
                pending.flush()
                temp.replace(destination)
            finally:
                temp.unlink(missing_ok=True)
        return
    raise RuntimeError(f"Unable to download {destination.name}. " + " | ".join(failures))


def download_cells(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for cell, protocol in PROTOCOLS.items():
        name = f"{cell}.mat"
        destination = directory / name
        expected = CHECKSUMS[cell]
        if destination.is_file() and sha256(destination.read_bytes()).hexdigest() == expected:
            continue
        fetch_cell(destination, f"{MIRROR_PATH}/{protocol.batch}/{name}", expected)


def load_cell(path: Path) -> CellSeries:
    cell = path.stem
    protocol = PROTOCOLS[cell]
    records = loadmat(path, simplify_cells=True)[cell]["cycle"]
    cycles, capacity = [], []
    discharge_count = 0
    for record in records:
        if record["type"] != "discharge":
            continue
        discharge_count += 1
        value = float(record["data"]["Capacity"])
        if not np.isfinite(value) or value <= 0:
            continue
        if float(record["ambient_temperature"]) != protocol.ambient_c:
            raise ValueError(
                f"{cell}: unexpected ambient temperature at discharge {discharge_count}"
            )
        cycles.append(discharge_count)
        capacity.append(value)
    if len(capacity) < 10:
        raise ValueError(f"{cell}: fewer than ten valid discharges")
    return CellSeries(
        cell,
        protocol,
        np.asarray(cycles, dtype=float),
        np.asarray(capacity) / capacity[0],
        discharge_count - len(capacity),
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    try:
        download_cells(args.data_dir)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    for cell in PROTOCOLS:
        series = load_cell(args.data_dir / f"{cell}.mat")
        print(f"{cell}: {len(series.soh)} discharges, {series.skipped} skipped")


if __name__ == "__main__":
    main()
