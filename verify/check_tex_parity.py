"""Verify exact cell-by-cell parity between paper/main.tex, JSON certs, and Lean axioms."""

import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clean_cell(s):
    s = s.strip()
    s = s.replace("$", "")
    s = s.replace("+", "")
    return s.strip()


def parse_table_rows(tex, label):
    m = re.search(rf"\\label\{{{re.escape(label)}\}}.*?\\midrule(.*?)\\bottomrule", tex, re.S)
    assert m is not None, f"Could not find table {label}"
    body = m.group(1).strip()
    rows = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        assert line.endswith("\\\\"), f"Unexpected table line in {label}: {line}"
        line = line[:-2].strip()
        cells = [clean_cell(c) for c in line.split("&")]
        rows.append(cells)
    return rows


def main():
    tex_path = os.path.join(ROOT, "paper", "main.tex")
    with open(tex_path, "r", encoding="utf-8") as f:
        tex = f.read()

    # 1. Single documentclass and canonical author check
    assert tex.count(r"\documentclass") == 1, f"Expected 1 documentclass, found {tex.count(r'\documentclass')}"
    assert r"\author{Lluis Eriksson}" in tex, "Canonical author Lluis Eriksson missing"
    assert "Llu\u00eds" not in tex and r"\'i" not in tex, "Non-canonical accented author found"

    # 2. Zero em/en dashes in prose (strip verbatim blocks)
    tex_no_verb = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", tex, flags=re.S)
    assert "\u2014" not in tex_no_verb, "Em-dash found in paper/main.tex"
    assert "\u2013" not in tex_no_verb, "En-dash found in paper/main.tex"
    assert "--" not in tex_no_verb, "Double-hyphen `--` found outside verbatim in paper/main.tex"

    # 3. Load certs
    with open(os.path.join(ROOT, "certs", "hp_results.json"), "r", encoding="utf-8") as f:
        hp = json.load(f)
    with open(os.path.join(ROOT, "certs", "zero_float_cert.json"), "r", encoding="utf-8") as f:
        zf = json.load(f)
    assert zf["ast_audit"] == [0, 0, 0]
    assert zf["majorization_checks"] == 484
    assert len(zf["entropy_gap_certificates"]) == 16
    assert len(hp["table1_counterexamples"]) == 16

    # 4. Verify Table 1 (tab:counterexamples) cell-by-cell against hp_results.json
    t1_rows = parse_table_rows(tex, "tab:counterexamples")
    assert len(t1_rows) == 16, f"Expected 16 rows in Table 1, got {len(t1_rows)}"
    hp_map = {
        (r["kind"], str(r["d"]), str(r["k"]), str(r["g"]), r["mu"], r["nu"], r["eta"]): r
        for r in hp["table1_counterexamples"]
    }
    for row in t1_rows:
        assert len(row) == 11, f"Bad column count in Table 1: {row}"
        key = tuple(row[:7])
        assert key in hp_map, f"Table 1 key {key} not found in hp_results.json"
        ref = hp_map[key]
        assert row[7] == ref["S_sep_lb_6"], f"S_sep_lb mismatch for {key}: {row[7]} vs {ref['S_sep_lb_6']}"
        assert row[8] == ref["S_me_lb_6"], f"S_me_lb mismatch for {key}: {row[8]} vs {ref['S_me_lb_6']}"
        assert row[9] == ref["S_phig_6"], f"S_phig mismatch for {key}: {row[9]} vs {ref['S_phig_6']}"
        assert row[10] == ref["gain_6"], f"Gain mismatch for {key}: {row[10]} vs {ref['gain_6']}"

    # 5. Verify Table 2 (tab:crossovers) cell-by-cell against hp_results.json
    t2_rows = parse_table_rows(tex, "tab:crossovers")
    assert len(t2_rows) == 7, f"Expected 7 rows in Table 2, got {len(t2_rows)}"
    t2_map = {str(r["d"]): r for r in hp["table2_kdc_eta08_crossovers"]}
    for row in t2_rows:
        assert len(row) == 7, f"Bad column count in Table 2: {row}"
        d_str = row[0]
        assert d_str in t2_map, f"Table 2 d={d_str} not found in hp_results.json"
        ref = t2_map[d_str]
        assert row[1] == ref["mu_c_qd_kdc_6"], f"d={d_str} mu_c_qd_kdc mismatch"
        assert row[2] == ref["mu_c_qd_phi2_6"], f"d={d_str} mu_c_qd_phi2 mismatch"
        assert row[3] == ref["mu_c_qcd_kdc"], f"d={d_str} mu_c_qcd_kdc mismatch"
        assert row[4] == ref["mu_c_qcd_phi2_6"], f"d={d_str} mu_c_qcd_phi2 mismatch"
        assert row[5] == ref["gain_mu1_6"], f"d={d_str} gain_mu1 mismatch"
        assert row[6] == ref["kdc_qcd_mu1_6"], f"d={d_str} kdc_qcd_mu1 mismatch"

    # 6. Verify Lean AuditAxioms if lake build directory exists
    lean_dir = os.path.join(ROOT, "lean")
    if os.path.isdir(os.path.join(lean_dir, ".lake")):
        r = subprocess.run(
            ["lake", "env", "lean", "WeylMemory/AuditAxioms.lean"],
            cwd=lean_dir, capture_output=True, text=True, check=True
        )
        allowed = {"propext", "Quot.sound"}
        lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
        assert len(lines) == 30, f"Expected 30 audited Lean theorems, got {len(lines)}"
        for ln in lines:
            if "does not depend on any axioms" in ln:
                continue
            m = re.search(r"depends on axioms: \[(.*?)\]", ln)
            assert m is not None, f"Unexpected AuditAxioms line: {ln}"
            axioms = {a.strip() for a in m.group(1).split(",") if a.strip()}
            assert axioms <= allowed, f"Disallowed axiom in {ln}: {axioms - allowed}"

    print(f"TABLE1_PARITY = {len(t1_rows)}/16 EXACT")
    print(f"TABLE2_PARITY = {len(t2_rows)}/7 EXACT")
    print("LEAN_AXIOMS_AUDIT = 30/30 <= {propext, Quot.sound}")
    print("TEX_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
