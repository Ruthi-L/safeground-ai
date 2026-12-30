"""Baseline: error bound from HDOP alone."""
import numpy as np
from sklearn.linear_model import LinearRegression

from m4_model.common import conformal_q


def baseline_bound(cal, test, level):
    valid = cal["hdop"] > 0
    k = conformal_q((cal.loc[valid, "herr_d"] / cal.loc[valid, "hdop"]).to_numpy(), level)
    return k * test["hdop"].to_numpy()


def baseline_point(train, test):
    m = LinearRegression().fit(train[["hdop"]], train["herr_d"])
    return m.predict(test[["hdop"]])