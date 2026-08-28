from src.statistical_analysis import fold_descriptives, mcnemar_exact, scenario_bootstrap_difference

ROWS=[]
for gate, vals in {"never":[False,True],"learned":[True,True]}.items():
    for i,value in enumerate(vals):
        ROWS.append({"gate":gate,"incident_id":f"i{i}","base_scenario_id":f"s{i}","correct":value})

def test_bootstrap_point_estimate():
    assert scenario_bootstrap_difference(ROWS,"learned","never",samples=100,seed=1)["point_estimate"] == .5

def test_mcnemar_counts():
    result=mcnemar_exact(ROWS,"learned","never")
    assert result["improved"] == 1 and result["worsened"] == 0

def test_fold_descriptives():
    result=fold_descriptives({"gate":{"0":.5,"1":.7,"2":.5,"3":.7}})["gate"]
    assert result["mean"] == .6 and result["std"] > 0
