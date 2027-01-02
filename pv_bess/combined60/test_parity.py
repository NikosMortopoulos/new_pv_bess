"""Static source parity and pure-numerical smoke tests; no native rollout."""
import ast
import os
from pathlib import Path
import unittest
import numpy as np
from .forecasting import signal
from .safety import SyntheticPolicy, fit_training_spreads

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
MIRROR=os.environ.get("COMBINED60_SOURCE_FIXTURES")
E5="experiment5_regime_aware/"
E14="experiment14_hierarchical_value/"
SOURCES={
    "day_ahead":[("pv_bess_gym/agents/day_ahead_baselines.py",None)],
    "safety":[(E5+f+".py",None) for f in ("rt_tracking","synthetic_settlement","imbalance_downside")],
    "forecast_features":[(E5+f+".py",None) for f in ("features","features_stage1","features_stage2")],
    "forecasting":[(E5+f+".py",None) for f in ("run_stage3_skill","run_mpc_horizons","run_exp8_joint")]
        +[(E14+f+".py",None) for f in ("run_20_continuation","run_22_strategic_rl")],
    "mpc":[(E5+f+".py",None) for f in ("run_native_mpc","run_exp6_native")],
    "benchmark":[(E14+"run_14a.py",{"file_hash","native_rollout"}),
        (E14+"run_seasonal_values.py",{"read","write"}),
        (E5+"run_exp9_neutral.py",{"settlement_terms","MeteredEpisode"}),
        (E14+"run_21_iteration.py",{"blocks"})],
}
def definitions(path):
    tree=ast.parse(path.read_text(encoding="utf-8-sig"))
    return {n.name:n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}

class ParityTests(unittest.TestCase):
    def test_extracted_definitions(self):
        count=0
        for mod,files in SOURCES.items():
            old={}
            for path,only in files:
                f=Path(MIRROR)/Path(path).name if MIRROR else ROOT/path
                old.update({k:v for k,v in definitions(f).items() if only is None or k in only})
            for name,new in definitions(HERE/(mod+".py")).items():
                if name not in old:continue
                original=old[name]
                if name=="native_rollout":
                    original.body=[n for n in original.body if not (isinstance(n,ast.ImportFrom) and n.module=="run_exp9_neutral")]
                if name=="fit_training_spreads":
                    # Equivalent local import replaces the two legacy runner imports.
                    original.body=[n for n in original.body if not (isinstance(n,ast.ImportFrom) and n.module in {"run_mpc_horizons","run_stage3_skill"})]
                    new.body=[n for n in new.body if not (isinstance(n,ast.ImportFrom) and n.module=="forecasting" and n.level==1)]
                with self.subTest(module=mod,name=name):
                    self.assertEqual(ast.dump(new,include_attributes=False),ast.dump(original,include_attributes=False))
                count+=1
        self.assertGreaterEqual(count,40)
        print(f"Matched {count} original function/class definitions")
    def test_training_spreads(self):
        class Features:
            L=6
            feat_names=["dam_t"]
            SI=np.arange(6,dtype=float)
            imb=np.array([10.,20.,30.,40.,50.,60.])
            def block_features(self,s,g,end):
                ix=np.arange(s+g,s+end)
                return np.full((len(ix),1),5.),ix
        samples=fit_training_spreads(Features(),[0],lambda day: day)
        for actual,expected in zip(samples,([5.,15.],[25.,35.],[45.,55.])):
            np.testing.assert_array_equal(actual,expected)
    def test_signal(self):
        np.testing.assert_allclose(signal([100,50],[20,-10],"D",True),[115,42.5])
    def test_adverse_settlement(self):
        p=SyntheticPolicy(([-30.],[0.],[30.]),epsilon=5.,alpha=.10,beta=.025,confidence=.95)
        _,premium,_=p.evaluate([100],[100],[[.3,.4,.3]])
        np.testing.assert_allclose(premium,[[6.65,6.65]])
        self.assertTrue((premium>=5).all())

if __name__=="__main__":unittest.main()
