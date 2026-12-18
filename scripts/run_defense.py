"""Run the three public walkthroughs in fresh kernels; no private data is required."""
import argparse
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
BOOKS = ("01_waveform_to_command", "02_held_out_results", "03_streaming_events")


def run(write=False):
    for stem in BOOKS:
        path = ROOT / "notebooks" / f"{stem}.ipynb"
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        client = NotebookClient(book, kernel_name="python3", timeout=180, record_timing=False,
                                resources={"metadata": {"path": str(path.parent)}})
        client.execute()
        for cell in book.cells:
            if cell.cell_type == "code":
                for output in cell.outputs:
                    if output.output_type == "error":
                        raise RuntimeError(f"Unexpected error output in {stem}")
        if write:
            nbformat.write(book, path)
        print(f"PASS {path.name}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Replace the walkthroughs' saved outputs.")
    run(p.parse_args().write)
