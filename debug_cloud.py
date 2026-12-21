import traceback
from services import cloud_engine

try:
    drugs = [cloud_engine.normalize_drug(n) for n in ["Advil", "Coumadine"]]
    print("DRUGS:", drugs)
    res = cloud_engine.check_interactions(drugs, [])
    print("RESULT:", res)
except Exception:
    traceback.print_exc()