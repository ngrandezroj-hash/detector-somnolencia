#!/usr/bin/env python3
"""Download the MediaPipe FaceLandmarker model used by the detector.

The model is not stored in Git. Run once after installing the project:

    python scripts/download_model.py

The download is verified against a pinned SHA-256 checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "face_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
EXPECTED_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(output: Path, *, force: bool = False) -> Path:
    if output.is_file() and not force:
        checksum = _sha256(output)
        if checksum == EXPECTED_SHA256:
            print(f"El modelo ya existe y es válido: {output}")
            return output
        print("El modelo existente no coincide con el checksum; se descargará de nuevo.")

    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, output)
    except (urllib.error.URLError, OSError) as exc:
        output.unlink(missing_ok=True)
        raise SystemExit(f"Error de descarga: {exc}") from exc

    checksum = _sha256(output)
    if checksum != EXPECTED_SHA256:
        output.unlink(missing_ok=True)
        raise SystemExit(
            "El checksum no coincide; el archivo se eliminó. "
            f"Esperado {EXPECTED_SHA256}, obtenido {checksum}."
        )

    print(f"Modelo descargado y verificado: {output}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Descargar aunque ya exista.")
    args = parser.parse_args(argv)
    download(args.output, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
