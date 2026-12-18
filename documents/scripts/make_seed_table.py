"""Table: paired seed-by-seed comparisons between scenarios (Run 2), for test accuracy and macro F1.

For each pair, the difference is taken within each seed (scenario minus baseline, same seed), then
averaged: mean ± std of the difference, how many seeds the scenario won, and a paired t-test p-value.

    python documents/scripts/make_seed_table.py   ->  documents/tables/seed_table.csv, .md and .tex (all comparisons)
                                          and seed_table_main.md, .tex (main-text subset)

The LaTeX table needs \\usepackage{booktabs}.
"""
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
runs = pd.read_csv(ROOT / "results_archive/run2_vm/final/summary.csv")

# (question, scenario, baseline, what changes)
PAIRS = [
    ("Does adding synthetic images help?", "2", "1", "mixed in, final layer"),
    ("Does adding synthetic images help?", "3", "1", "helper, final layer"),
    ("Does adding synthetic images help?", "5", "4", "mixed in, fine-tuning"),
    ("Does adding synthetic images help?", "8", "4", "helper, fine-tuning"),
    ("Does adding synthetic images help?", "7", "6", "added to the zero-shot helper"),
    ("Helper vs mixing", "3", "2", "synthetic, final layer"),
    ("Helper vs mixing", "8", "5", "synthetic, fine-tuning"),
    ("Helper vs mixing", "3C", "2A", "augmented, final layer"),
    ("Helper vs mixing", "8C", "5A", "augmented, fine-tuning"),
    ("Helper vs mixing", "3CS", "2AS", "augmented + synthetic, final layer"),
    ("Helper vs mixing", "8CS", "5AS", "augmented + synthetic, fine-tuning"),
    ("Augmentation vs synthetic", "2A", "2", "mixed in, final layer"),
    ("Augmentation vs synthetic", "5A", "5", "mixed in, fine-tuning"),
    ("Augmentation vs synthetic", "3C", "3", "helper, final layer"),
    ("Augmentation vs synthetic", "8C", "8", "helper, fine-tuning"),
    ("Augmentation vs synthetic", "7A", "7", "zero-shot helper"),
    ("Synthetic on top of augmentation", "2AS", "2A", "mixed in, final layer"),
    ("Synthetic on top of augmentation", "5AS", "5A", "mixed in, fine-tuning"),
    ("Synthetic on top of augmentation", "3AS", "2A", "augmented mixed, synthetic helper, final layer"),
    ("Synthetic on top of augmentation", "3CS", "3C", "added to the augmented helper, final layer"),
    ("Synthetic on top of augmentation", "8CS", "8C", "added to the augmented helper, fine-tuning"),
]
METRICS = {"test_accuracy": "accuracy", "test_macro_f1": "F1"}

rows = []
for question, a, b, what in PAIRS:
    if not {a, b} <= set(runs["label"]):
        print(f"skipped {a} vs {b}: no results for one of them")
        continue
    row = {"question": question, "comparison": f"{a} − {b}", "what": what}
    for col, short in METRICS.items():
        wide = runs[runs["label"].isin([a, b])].pivot_table(index="seed", columns="label", values=col) * 100
        wide = wide.dropna()
        d = wide[a] - wide[b]
        p = stats.ttest_rel(wide[a], wide[b]).pvalue if d.std() > 0 else float("nan")
        row.update({f"{short}_diff": d.mean(), f"{short}_std": d.std(), f"{short}_wins": int((d > 0).sum()),
                    f"{short}_ties": int((d == 0).sum()), "seeds": len(d), f"{short}_p": p})
    rows.append(row)

table = pd.DataFrame(rows)
table.to_csv(ROOT / "documents/tables/seed_table.csv", index=False, float_format="%.4f")


def cell(r, m):
    ties = f", {r[f'{m}_ties']} tied" if r[f"{m}_ties"] else ""
    p = r[f"{m}_p"]
    p = "—" if pd.isna(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")
    return f"{r[f'{m}_diff']:+.2f} ± {r[f'{m}_std']:.2f} | {r[f'{m}_wins']}/{r['seeds']}{ties} | {p}"


def write_md(tbl, path):
    lines = ["Paired seed-by-seed differences (scenario − baseline, same seed), in points. "
             "Wins = seeds where the scenario scored higher. p = paired t-test.", ""]
    for question, group in tbl.groupby("question", sort=False):
        lines += [f"**{question}**", "",
                  "| Comparison | What changes | Accuracy diff | Wins | p | F1 diff | Wins | p |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['comparison']} | {r['what']} | {cell(r, 'accuracy')} | {cell(r, 'F1')} |"
                  for _, r in group.iterrows()]
        lines.append("")
    path.write_text("\n".join(lines))
    print("\n".join(lines))


write_md(table, ROOT / "documents/tables/seed_table.md")


# ---- LaTeX (booktabs); p < 0.05 in bold
def tex_cell(r, m):
    wins = f"{r[f'{m}_wins']}/{r['seeds']}"
    if r[f"{m}_ties"]:
        wins += f" ({r[f'{m}_ties']} tied)"
    p = r[f"{m}_p"]
    if pd.isna(p):
        ptxt = "--"
    else:
        ptxt = "$<$0.001" if p < 0.001 else f"{p:.3f}"
        if p < 0.05:
            ptxt = f"\\textbf{{{ptxt}}}"
    diff = f"{r[f'{m}_diff']:+.2f}".replace("-", "$-$")
    return f"{diff} $\\pm$ {r[f'{m}_std']:.2f} & {wins} & {ptxt}"


def write_tex(tbl, path, caption, label):
    tex = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{llrcrrcr}", r"\toprule",
           r" & & \multicolumn{3}{c}{Accuracy (points)} & \multicolumn{3}{c}{Macro F1 ($\times$100)} \\",
           r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
           r"Comparison & What changes & Difference & Wins & $p$ & Difference & Wins & $p$ \\", r"\midrule"]
    for i, (question, group) in enumerate(tbl.groupby("question", sort=False)):
        if i:
            tex.append(r"\addlinespace")
        tex.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{question}}}}} \\")
        for _, r in group.iterrows():
            comp = r["comparison"].replace("−", "$-$")
            if r["accuracy_ties"] == r["seeds"] and r["F1_ties"] == r["seeds"]:  # 3AS: helper weight 0 every seed
                tex.append(f"{comp} & {r['what']} & \\multicolumn{{6}}{{c}}{{\\textit{{identical in every seed "
                           f"(helper weight chosen as 0)}}}} \\\\")
                continue
            tex.append(f"{comp} & {r['what']} & {tex_cell(r, 'accuracy')} & {tex_cell(r, 'F1')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}", r"\end{table*}", ""]
    path.write_text("\n".join(tex))
    print(f"wrote {path.relative_to(ROOT)}")


CAPTION = (r"Paired seed-by-seed comparisons: the scenario minus its baseline within each seed, "
           r"mean $\pm$ standard deviation over seeds (5 for linear-probe and zero-shot scenarios, 10 for full "
           r"fine-tuning). Wins: seeds in which the scenario scored higher. $p$: paired $t$-test, uncorrected; "
           r"bold if $p < 0.05$.")
write_tex(table, ROOT / "documents/tables/seed_table.tex", CAPTION, "tab:seed-comparisons")

# ---- Main-text table: the central question and its augmentation control; the rest go in the appendix
MAIN = ["2 − 1", "3 − 1", "5 − 4", "8 − 4", "3 − 2", "8 − 5", "2A − 2", "5A − 5"]
main = table[table["comparison"].isin(MAIN)].copy()
main["question"] = main["question"].replace({"Augmentation vs synthetic": "Synthetic vs augmented real images"})
write_md(main, ROOT / "documents/tables/seed_table_main.md")
write_tex(main, ROOT / "documents/tables/seed_table_main.tex",
          CAPTION + r" All comparisons are in Appendix Table~\ref{tab:seed-comparisons}.", "tab:seed-main")

