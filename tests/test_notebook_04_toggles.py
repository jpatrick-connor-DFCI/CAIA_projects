"""Notebook 04's RUN switches: any selection has every variable it uses, and a skipped section writes nothing."""
import ast
import builtins
import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "COMPASS/notebooks/manuscript/04_federated_transfer.ipynb"
CODE = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"
        and c.get("id")}
# The call that writes each section's files.
WRITES = {
    "figure_5a": "write_outputs(fig5_res", "transfer_scores": "reviewer_scores.to_csv(",
    "s7_metastatic": "mt.export(", "s7_alternative": "mt.export_union(", "s8_nepc_tiers": "nts.export(",
    "table_1": "t1.export_dfci(", "figure_5_km": "km.to_csv(", "s9_clinical": "cb.export(",
    "s9_alternative": "cb.export_detail(", "s10_score_drivers": "sd.export(", "adjustment_terms": "adj.export(",
}


def switches(selected):
    env = {}
    exec(CODE["run-toggles"], env)
    assert set(env["RUN"]) == set(WRITES)
    source = CODE["run-toggles"].replace("\n}\n", "\n}\nRUN = {name: name in SELECTED for name in RUN}\n", 1)
    env = {"SELECTED": selected}
    exec(source, env)
    return env


def active(statements, env):
    """The top-level statements that run, with the RUN / NEED_* branches resolved."""
    for node in statements:
        names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)} if isinstance(node, ast.If) else set()
        if names and all(n == "RUN" or n.startswith("NEED_") for n in names):
            on = eval(compile(ast.Expression(node.test), "test", "eval"), env)
            yield from active(node.body if on else node.orelse, env)
        else:
            yield node


def bound(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            yield n.id
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            yield from ((a.asname or a.name).split(".")[0] for a in n.names)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            yield n.name
        elif isinstance(n, ast.arg):
            yield n.arg


@pytest.mark.parametrize("selected", [(), *((name,) for name in WRITES), ("s7_alternative", "s9_alternative"),
                                      tuple(WRITES)], ids=lambda s: "+".join(s) if len(s) < 3 else "all")
def test_selection_is_complete_and_writes_only_its_own_files(selected):
    env = switches(selected)
    known, ran = {*dir(builtins), "display"}, []
    for cell, source in CODE.items():
        for node in active(ast.parse(source).body, env):
            known |= set(bound(node))
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            assert used <= known, (cell, node.lineno, sorted(used - known))
            ran.append(ast.unparse(node))
    ran = "\n".join(ran)
    assert {name for name, call in WRITES.items() if call in ran} == set(selected)
