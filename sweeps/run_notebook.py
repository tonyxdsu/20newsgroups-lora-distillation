"""Runs a notebook with some of its settings replaced, without changing the notebook file. The cells' printed output
goes to --log as it appears, so a long training cell can be watched with `tail -f`.

    ~/venvs/cs423/bin/python run_notebook.py "../lora/QLoRA Qwen3-Embedding-8B.ipynb" --set SEED=1 \
        --log sweep_logs/qwen8b_qlora_lr1e-4_seed1.log

--set NAME=VALUE replaces the line "NAME = ..." in the notebook's settings cell (the code cell that starts with
"## Settings for this run"). VALUE is Python source, so a string needs its quotes: --set 'NAME="x"'.
--replace OLD NEW replaces text in the code cells, --after MARKER CODE inserts a code cell after the first code cell
containing MARKER, and --append CODE adds a code cell at the end.
--save-executed PATH also writes the executed notebook, outputs included; give the notebook's own path to run it in
place. It's only written if every cell ran.
"""
import argparse
import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

p = argparse.ArgumentParser()
p.add_argument("notebook")
p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
p.add_argument("--replace", nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
p.add_argument("--after", nargs=2, action="append", default=[], metavar=("MARKER", "CODE"))
p.add_argument("--append", action="append", default=[], metavar="CODE")
p.add_argument("--log", required=True)
p.add_argument("--save-executed")
p.add_argument("--kernel", default="cs423")
args = p.parse_args()

notebook = Path(args.notebook).resolve()
nb = nbformat.read(notebook, as_version=4)
code_cells = [c for c in nb.cells if c.cell_type == "code"]

if args.set:
    settings = next(c for c in code_cells if c.source.startswith("## Settings for this run"))
    for item in args.set:
        name, value = item.split("=", 1)
        ## The whole line "NAME = ...", comment included; it must be there exactly once
        settings.source, n = re.subn(rf"^{re.escape(name)}\s*=.*$", lambda m: f"{name} = {value}", settings.source, flags=re.M)
        assert n == 1, f"{name}: found {n} lines to replace in the settings cell"
    print(settings.source)

for old, new in args.replace:
    n = sum(c.source.count(old) for c in code_cells)
    assert n > 0, f"not found in any code cell: {old}"
    for c in code_cells:
        c.source = c.source.replace(old, new)

for marker, code in args.after:
    i = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and marker in c.source)
    nb.cells.insert(i + 1, nbformat.v4.new_code_cell(code))
for code in args.append:
    nb.cells.append(nbformat.v4.new_code_cell(code))

ANSI = re.compile(r"\x1b\[[0-9;]*m")   ## the color codes in a traceback


class LoggingClient(NotebookClient):
    """Writes each piece of printed output (and any error) to the log file as it arrives."""
    def output(self, outs, msg, display_id, cell_index):
        content = msg["content"]
        if msg["msg_type"] == "stream":
            log.write(content["text"])
        elif msg["msg_type"] == "error":
            log.write(ANSI.sub("", "\n".join(content["traceback"])) + "\n")
        log.flush()
        return super().output(outs, msg, display_id, cell_index)


with open(args.log, "w") as log:
    client = LoggingClient(nb, kernel_name=args.kernel, timeout=None,
                           resources={"metadata": {"path": str(notebook.parent)}})   ## run from the notebook's folder
    client.execute()   ## raises CellExecutionError if a cell fails, after the traceback has been logged

if args.save_executed:
    nbformat.write(nb, args.save_executed)
    print("saved the executed notebook to", args.save_executed)
