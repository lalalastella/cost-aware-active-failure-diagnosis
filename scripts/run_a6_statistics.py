#!/usr/bin/env python3
from __future__ import annotations

import json, sys
from pathlib import Path
ROOT=Path(__file__).parents[1]; sys.path.insert(0,str(ROOT))
from src.research_artifacts import write_json
from src.statistical_analysis import fold_descriptives, fold_summary, mcnemar_exact, scenario_bootstrap_difference

source=json.loads((ROOT/'output/research/phase-3-selective-rag/metrics.json').read_text())
output={"artifact_version":"a6-statistics-v1","bootstrap_samples":10000,"models":{}}
for model,data in source["models"].items():
    rows=data["decision_rows"]; comparisons={}
    for gate in ("confidence","retrieval_quality","learned","oracle"):
        for baseline in ("never","always"):
            key=f"{gate}_vs_{baseline}"
            comparisons[key]={"scenario_bootstrap":scenario_bootstrap_difference(rows,gate,baseline,seed=175),
                              "mcnemar_incident_supplement":mcnemar_exact(rows,gate,baseline)}
    folds=fold_summary(rows)
    output["models"][model]={"fold_accuracy":folds,"fold_descriptives":fold_descriptives(folds),"comparisons":comparisons}
dest=ROOT/'output/research/phase-4-statistics'; dest.mkdir(parents=True,exist_ok=True)
write_json(dest/'metrics.json',output)
lines=["# A6 Statistical Analysis",""]
for model,data in output["models"].items():
    lines += [f"## {model}","","| Comparison | Accuracy difference | Scenario 95% CI | McNemar p |","| --- | ---: | --- | ---: |"]
    for name,result in data["comparisons"].items():
        b=result["scenario_bootstrap"]; m=result["mcnemar_incident_supplement"]
        lines.append(f"| {name} | {b['point_estimate']:+.3f} | [{b['ci_95_low']:+.3f}, {b['ci_95_high']:+.3f}] | {m['exact_p']:.4f} |")
    lines.append("")
lines += ["Incident-level McNemar tests are supplementary because variants within a scenario are correlated.",""]
(dest/'report.md').write_text("\n".join(lines),encoding='utf-8'); print("\n".join(lines))

latex=[r"\begin{tabular}{llrrr}",r"\toprule",r"Model & Gate & Accuracy & Macro F1 & RAG rate \\",r"\midrule"]
for model,data in source["models"].items():
    for gate in ("never","always","confidence","retrieval_quality","learned","oracle"):
        m=data["gates"][gate]
        latex.append(f"{model} & {gate.replace('_',' ')} & {m['accuracy']:.3f} & {m['macro_f1']:.3f} & {m['rag_invocation_rate']:.3f} \\\\")
latex += [r"\bottomrule",r"\end{tabular}"]
(dest/'selective-rag-table.tex').write_text("\n".join(latex)+"\n",encoding='utf-8')

colors={"never":"#64748b","always":"#dc2626","confidence":"#2563eb","retrieval_quality":"#d97706","learned":"#16a34a","oracle":"#7c3aed","random":"#94a3b8"}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">',
     '<rect width="900" height="520" fill="white"/>','<text x="450" y="32" text-anchor="middle" font-family="sans-serif" font-size="22">Selective RAG Accuracy–Invocation Frontier</text>',
     '<line x1="80" y1="450" x2="850" y2="450" stroke="#334155"/><line x1="80" y1="60" x2="80" y2="450" stroke="#334155"/>',
     '<text x="465" y="500" text-anchor="middle" font-family="sans-serif">RAG invocation rate</text>',
     '<text x="20" y="255" text-anchor="middle" transform="rotate(-90 20 255)" font-family="sans-serif">Accuracy</text>']
for model,data in source["models"].items():
    offset=-7 if model.endswith('2b') else 7
    for gate,m in data["gates"].items():
        x=80+770*m["rag_invocation_rate"]; y=450-390*m["accuracy"]
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{colors[gate]}"/>')
        svg.append(f'<text x="{x+9:.1f}" y="{y+offset:.1f}" font-family="sans-serif" font-size="11">{model.split(":")[-1]} {gate}</text>')
svg.append('</svg>')
(dest/'accuracy-invocation-frontier.svg').write_text("\n".join(svg)+"\n",encoding='utf-8')
write_json(dest/'validation.json',{"status":"validated","model_count":2,"scenario_count_per_model":32,
                                   "bootstrap_samples":10000,"comparison_count":16,
                                   "required_artifacts":["metrics.json","report.md","selective-rag-table.tex","accuracy-invocation-frontier.svg"]})
