#!/usr/bin/env python3
"""Git clean filter that strips Jupyter notebook outputs before staging.

Reads notebook JSON from stdin and writes the cleared notebook to stdout,
leaving executed outputs intact on disk in the local working tree.
"""
import json
import sys


def strip_notebook(nb):
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            cell.get("metadata", {}).pop("execution", None)
        cell.pop("attachments", None)
    nb.get("metadata", {}).pop("widgets", None)
    return nb


def main():
    raw = sys.stdin.read()
    if not raw.strip():
        return
    nb = json.loads(raw)
    strip_notebook(nb)
    json.dump(nb, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
