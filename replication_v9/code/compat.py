"""pandas 3 hands out read-only arrays, and the scripts that were frozen with the plan write into theirs. Import this module before them; with pandas 2 it does nothing."""
import pandas as pd

if int(pd.__version__.split(".")[0]) >= 3:
    for c in (pd.Series, pd.DataFrame):
        def to_numpy(self, *a, _f=c.to_numpy, **k): x = _f(self, *a, **k); return x if x.flags.writeable else x.copy()
        c.to_numpy = to_numpy
