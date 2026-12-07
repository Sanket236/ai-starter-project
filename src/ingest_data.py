from datetime import datetime
from pathlib import Path
import urllib.request

DEFAULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
RAW_DIR = Path("data/raw")
LOG_FILE = Path("logs/ingestion.log")


def download_if_missing(url: str, destination: Path) -> bool:
    """Download the dataset to destination only if it does not already exist."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return False
    urllib.request.urlretrieve(url, destination)
    return True


def log_metadata(file_path: Path, downloaded: bool, log_path: Path) -> None:
    """Append timestamp, file size in bytes, and cache status to the log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    size_bytes = file_path.stat().st_size if file_path.exists() else 0
    status = "downloaded" if downloaded else "cached"
    entry = f"{timestamp} | file={file_path} | status={status} | size_bytes={size_bytes}\n"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(entry)


def main() -> None:
    """Run dataset ingestion, caching, and metadata logging."""
    output_file = RAW_DIR / "winequality-red.csv"
    was_downloaded = download_if_missing(DEFAULT_URL, output_file)
    log_metadata(output_file, was_downloaded, LOG_FILE)
    print(f"Done: {output_file} ({'downloaded' if was_downloaded else 'from cache'})")


if __name__ == "__main__":
    main()
