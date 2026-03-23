from __future__ import annotations

import argparse
import hashlib
import tarfile
import tempfile
import urllib.request
from pathlib import Path

MODEL_ARCHIVE_URL_TEMPLATE = "https://media.xiph.org/rnnoise/models/rnnoise_data-{model_hash}.tar.gz"
REQUIRED_ARCHIVE_MEMBER_NAMES = {
    "src/rnnoise_data.c",
    "src/rnnoise_data.h",
}


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as file_object:
        for chunk in iter(lambda: file_object.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_required_members(archive_path: Path, destination_directory: Path) -> None:
    with tarfile.open(archive_path, "r:gz") as archive_file:
        archive_members = {member.name: member for member in archive_file.getmembers()}
        missing_member_names = sorted(REQUIRED_ARCHIVE_MEMBER_NAMES - archive_members.keys())
        if missing_member_names:
            missing_member_text = ", ".join(missing_member_names)
            raise RuntimeError(f"Required RNNoise archive members are missing: {missing_member_text}")

        for member_name in sorted(REQUIRED_ARCHIVE_MEMBER_NAMES):
            member = archive_members[member_name]
            extracted_file_object = archive_file.extractfile(member)
            if extracted_file_object is None:
                raise RuntimeError(f"Failed to extract RNNoise archive member: {member_name}")

            destination_file_path = destination_directory / member_name
            destination_file_path.parent.mkdir(parents=True, exist_ok=True)
            destination_file_path.write_bytes(extracted_file_object.read())


def prepare_rnnoise_source_tree(repository_root: Path, force_download: bool) -> None:
    rnnoise_root_directory = repository_root / "third_party" / "rnnoise"
    rnnoise_source_directory = rnnoise_root_directory / "src"
    model_version_file_path = rnnoise_root_directory / "model_version"
    required_output_file_paths = [
        rnnoise_source_directory / "rnnoise_data.c",
        rnnoise_source_directory / "rnnoise_data.h",
    ]

    if not rnnoise_root_directory.exists():
        raise RuntimeError("third_party/rnnoise does not exist. Initialize the submodule first.")
    if not model_version_file_path.exists():
        raise RuntimeError("third_party/rnnoise/model_version does not exist.")

    if not force_download and all(file_path.exists() for file_path in required_output_file_paths):
        return

    model_hash = model_version_file_path.read_text(encoding="utf-8").strip()
    model_archive_url = MODEL_ARCHIVE_URL_TEMPLATE.format(model_hash=model_hash)

    with tempfile.TemporaryDirectory(prefix="rnnoise-model-") as temporary_directory:
        temporary_archive_path = Path(temporary_directory) / f"rnnoise_data-{model_hash}.tar.gz"
        urllib.request.urlretrieve(model_archive_url, temporary_archive_path)

        downloaded_archive_hash = compute_sha256(temporary_archive_path)
        if downloaded_archive_hash != model_hash:
            raise RuntimeError(
                "RNNoise model archive checksum mismatch: "
                f"expected {model_hash}, got {downloaded_archive_hash}"
            )

        extract_required_members(temporary_archive_path, rnnoise_root_directory)


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download and extract the RNNoise model source files even if they already exist.",
    )
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    repository_root = Path(__file__).resolve().parent.parent
    prepare_rnnoise_source_tree(repository_root, force_download=arguments.force_download)


if __name__ == "__main__":
    main()
