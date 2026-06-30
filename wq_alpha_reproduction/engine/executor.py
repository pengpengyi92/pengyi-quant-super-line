"""
Alpha expression executor.

Takes a WQ Brain expression string and a dict of data matrices,
evaluates it, and returns the resulting alpha matrix.

Usage:
    from engine.executor import AlphaExecutor
    from data.preprocessor import load_matrices

    matrices = load_matrices("matrix_data/ashares_hs300_20200101_20241231")
    executor = AlphaExecutor(matrices)

    alpha = executor.run("rank(ts_sum(adv20, 5) / close) * rank(-1 * delta(close, 7))")
    # alpha: DataFrame shape (dates, stocks)
"""

import traceback
import pandas as pd
import numpy as np
from typing import Optional

from engine.operators import OPERATOR_NAMESPACE


class AlphaExecutor:
    """
    Evaluates WQ Brain expression strings against a set of data matrices.

    The eval namespace contains:
      - All operator functions from operators.py
      - All data field matrices passed in at construction time
      - Safe numpy constants (nan, inf)
    """

    def __init__(self, matrices: dict[str, pd.DataFrame]):
        self.matrices = matrices
        self._namespace = {**OPERATOR_NAMESPACE, **matrices}

    def run(self, expression: str,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
        """
        Evaluate a single WQ expression string.

        Returns DataFrame (dates × stocks), or None if evaluation failed.
        Date range filtering applied after evaluation to avoid look-forward
        in rolling windows.
        """
        try:
            result = eval(expression, {"__builtins__": {}}, self._namespace)
        except Exception as e:
            print(f"[executor] ERROR evaluating: {expression!r}")
            print(f"  {type(e).__name__}: {e}")
            return None

        if not isinstance(result, pd.DataFrame):
            print(f"[executor] WARNING: result is {type(result)}, expected DataFrame")
            return None

        # Clip to requested date window
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result.loc[result.index <= pd.Timestamp(end_date)]

        return result

    def run_batch(self, alpha_dict: dict[str, str],
                  start_date: Optional[str] = None,
                  end_date: Optional[str] = None,
                  verbose: bool = True) -> dict[str, pd.DataFrame]:
        """
        Evaluate a dict of {alpha_name: expression} in sequence.
        Returns dict of {alpha_name: DataFrame}, skipping failures.
        """
        results = {}
        n = len(alpha_dict)
        for i, (name, expr) in enumerate(alpha_dict.items(), 1):
            if verbose:
                print(f"[{i}/{n}] {name} ...", end=" ")
            alpha = self.run(expr, start_date=start_date, end_date=end_date)
            if alpha is not None:
                results[name] = alpha
                if verbose:
                    print("OK")
            else:
                if verbose:
                    print("FAILED")
        return results
