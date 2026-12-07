"""Static LaTeX integrity, citation/label parity, file resolution, and number-grounding audit for v2_2/paper."""
import os
import re
import json
import hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS_ROOT = os.path.dirname(ROOT)
V2_ROOT = os.path.join(WS_ROOT, "v2")
PAPER_DIR = os.path.join(ROOT, "paper")
TEX_PATH = os.path.join(PAPER_DIR, "main.tex")
SUPP_PATH = os.path.join(PAPER_DIR, "supplementary.tex")
BIB_PATH = os.path.join(PAPER_DIR, "references.bib")


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def check_braces_and_envs(tex):
    cleaned_lines = []
    for line in tex.splitlines():
        idx = line.find("%")
        while idx > 0 and line[idx - 1] == "\\":
            idx = line.find("%", idx + 1)
        cleaned_lines.append(line[:idx] if idx >= 0 else line)
    cleaned = "\n".join(cleaned_lines)

    depth = 0
    for i, ch in enumerate(cleaned):
        if ch == "{" and (i == 0 or cleaned[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or cleaned[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                raise AssertionError(f"Unmatched closing brace near char {i}")
    assert depth == 0, f"Unclosed braces remaining: depth={depth}"

    begins = re.findall(r"\\begin\{([^\}]+)\}", cleaned)
    ends = re.findall(r"\\end\{([^\}]+)\}", cleaned)
    assert len(begins) == len(ends), f"Env count mismatch: {len(begins)} vs {len(ends)}"
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^\}]+)\}", cleaned):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, f"Nesting error at \\end{{{env}}}, stack={stack}"
            stack.pop()
    assert not stack, f"Unclosed environments: {stack}"
    return cleaned


def check_citations(cleaned, bib_text):
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_text))
    cited_groups = re.findall(r"\\cite\{([^\}]+)\}", cleaned)
    cited = {k.strip() for grp in cited_groups for k in grp.split(",")}
    missing_bib = sorted(cited - bib_keys)
    assert not missing_bib, f"Missing BibTeX keys: {missing_bib}"

    entries = re.split(r"\n(?=@)", bib_text)
    verified_entries = 0
    for ent in entries:
        m = re.match(r"@\w+\{([^,]+),", ent.strip())
        if not m:
            continue
        k = m.group(1).strip()
        if k in cited:
            assert re.search(r"\b(doi|url|isbn)\s*=", ent, re.IGNORECASE), f"BibTeX {k} lacks DOI/URL/ISBN"
            verified_entries += 1
    assert "[CITE:" not in cleaned and "TODO" not in cleaned
    for bad in ("xi_{\\mathrm{dyn}}", "xi_{\\rm dyn}", "xi_dyn"):
        assert bad not in cleaned, f"Legacy symbol {bad} found"
    assert "xi_{\\mathrm{stat}}" in cleaned
    return sorted(cited), verified_entries


def check_paths_and_labels(cleaned):
    inputs = re.findall(r"\\input\{([^\}]+)\}", cleaned)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^\}]+)\}", cleaned)
    all_text = cleaned
    for rel in inputs:
        p = os.path.normpath(os.path.join(PAPER_DIR, rel))
        assert os.path.isfile(p), f"Missing input file: {p}"
        t = read_text(p)
        for bad in ("xi_{\\mathrm{dyn}}", "xi_{\\rm dyn}", "xi_dyn"):
            assert bad not in t, f"Legacy symbol {bad} found in {p}"
        all_text += "\n" + t

    resolved_figs = []
    for fig in figs:
        candidates = [
            os.path.normpath(os.path.join(ROOT, "outputs", "figures", fig)),
            os.path.normpath(os.path.join(V2_ROOT, "outputs", "figures", fig)),
            os.path.normpath(os.path.join(PAPER_DIR, fig)),
        ]
        found = [c for c in candidates if os.path.isfile(c)]
        assert found, f"Missing figure file: {fig}"
        resolved_figs.append(found[0])

    labels = set(re.findall(r"\\label\{([^\}]+)\}", all_text))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^\}]+)\}", all_text))
    missing_refs = sorted(refs - labels)
    assert not missing_refs, f"Unresolved labels: {missing_refs}"
    return inputs, resolved_figs, sorted(refs), all_text


def check_deengineering_and_abstract(cleaned, all_text):
    body_no_meta = re.sub(
        r"\\(?:label|ref|eqref|input|graphicspath|includegraphics)\{[^\}]*\}",
        "",
        all_text,
    )
    banned_terms = [
        "v1.2", "v2.1", "v2.2", "v2 mechanism", "v2.1-aligned",
        "exiting with code", "kgw__paraphrase", "fft__composite", "cnn__composite",
        "Adaptive_Xi", "TwoPhase_Hajek", "Empirical_Bayes_Shrink", "Fixed_Shrink",
        "ledger match", "numerical certificates", "xi_{\\mathrm{dyn}}", "xi_{\\rm dyn}", "xi_dyn",
        "C0/E1", "T1/E2", "T3/H4", "H5", "E2", "E4", "witness", "re-verified",
        "Model R-Truth", "Model R-Signal", "actionable prescriptions",
        "prototype ledger", "t2_theory.py", "04_module3",
    ]
    leaks = {}
    for term in banned_terms:
        count = body_no_meta.count(term)
        if count > 0:
            leaks[term] = count
    assert not leaks, f"Leaked banned engineering/AI terms in manuscript/tables: {leaks}"

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", cleaned, re.S)
    assert m_abs, "Missing abstract environment"
    abs_txt = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", m_abs.group(1))
    abs_txt = re.sub(r"[{}~$^_]", " ", abs_txt)
    abs_words = len([w for w in abs_txt.split() if re.search(r"[A-Za-z0-9]", w)])
    assert 180 <= abs_words <= 260, f"Abstract word count out of range [180, 260]: {abs_words}"
    return abs_words, 0


def check_numbers_and_freeze(all_text):
    must_exist = [
        # v2.1 baseline anchors
        "40{,}992", "0.3258", "0.6190", "12.99", "4.5176", "7.2518",
        "0.4857", "0.6808", "5.0200", "0.3462", "4{,}889", "0.4087",
        "0.4422", "0.4780", "16{,}990", "17{,}021", "12{,}132",
        "-0.05798", "0.12035", "650{,}000", "810{,}000", "102{,}400",
        # v2.2 T2 deepening & Module 3 anchors
        "0.026071", "-0.007678", "0.046581", "0.046434", "3.4493",
        "0.033923", "0.130752", "0.171717", "7.1470", "52.5787",
        "9.9713", "9.9782", "11.6493", "0.536421", "0.432650", "0.429745",
        "0.450379", "0.364539", "0.362091", "0.787234", "1.045717", "1.422221",
        "2.013176", "168.395", "180.173", "204.533", "1{,}614",
        "-0.217903", "-0.897098", "-0.021573", "-0.057278",
        "+4.649579", "+3.322271", "-0.304902", "255{,}000",
    ]
    missing_nums = [s for s in must_exist if s not in all_text]
    assert not missing_nums, f"Missing verified numbers across manuscript and tables: {missing_nums}"

    # Verify v2.1 frozen 52 files intact
    m_path = os.path.join(V2_ROOT, "FREEZE_v2_1_MANIFEST.json")
    manifest = json.loads(read_text(m_path))
    assert manifest["total_files"] == 52
    for item in manifest["files"]:
        fp = os.path.join(V2_ROOT, item["path"])
        data = open(fp, "rb").read()
        assert len(data) == item["bytes"], f"v2 frozen size mismatch: {fp}"
        assert hashlib.sha256(data).hexdigest() == item["sha256"], f"v2 frozen sha256 mismatch: {fp}"

    for vf in (os.path.join(WS_ROOT, "SPEC.md"),
               os.path.join(WS_ROOT, "paper", "main.tex"),
               os.path.join(WS_ROOT, "paper", "references.bib")):
        assert os.path.isfile(vf), f"Missing v1.2 baseline: {vf}"
    return must_exist


def main():
    tex = read_text(TEX_PATH)
    supp = read_text(SUPP_PATH)
    bib = read_text(BIB_PATH)
    cleaned_main = check_braces_and_envs(tex)
    cleaned_supp = check_braces_and_envs(supp)
    cited_main, n_bib_main = check_citations(cleaned_main, bib)
    cited_supp, _ = check_citations(cleaned_supp, bib)
    all_cited = sorted(set(cited_main) | set(cited_supp))
    assert len(all_cited) == n_bib_main == 59, f"Expected all 59 BibTeX entries cited, got {len(all_cited)}/{n_bib_main}"
    inputs_m, figs_m, refs_m, all_text_m = check_paths_and_labels(cleaned_main)
    inputs_s, figs_s, refs_s, all_text_s = check_paths_and_labels(cleaned_supp)
    abs_words, banned_m = check_deengineering_and_abstract(cleaned_main, all_text_m)
    # Check supplementary.tex + its tables for banned terms (without requiring abstract)
    _, banned_s = check_deengineering_and_abstract(cleaned_main, all_text_s)
    nums = check_numbers_and_freeze(all_text_m + "\n" + all_text_s)

    report = {
        "status": "PASS",
        "tex_lines": len(tex.splitlines()),
        "tex_bytes": len(tex.encode("utf-8")),
        "supp_lines": len(supp.splitlines()),
        "abstract_words": abs_words,
        "banned_tokens_found": banned_m + banned_s,
        "citations_used_main": len(cited_main),
        "citations_used_total": len(all_cited),
        "citations_verified_ids": n_bib_main,
        "tables_resolved": len(inputs_m) + len(inputs_s),
        "figures_resolved": len(figs_m) + len(figs_s),
        "crossrefs_resolved": len(refs_m) + len(refs_s),
        "key_numbers_verified": len(nums),
        "v2_frozen_files_intact": 52,
    }
    out_path = os.path.join(ROOT, "outputs", "manuscript_v2_2_audit_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
