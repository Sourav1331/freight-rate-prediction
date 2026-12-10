"""Models for estimating the total posted price of a freight load."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer


MODEL_NAMES = {
    "baseline": "Equipment median x miles",
    "trees": "Gradient-boosted trees",
    "spline": "Robust spline",
    "lane": "Robust spline + route history",
    "seasonal_lane": "Route spline + seasonal terms",
}


class LoadFeatures:
    """Learn imputations from one training window and apply them to new loads."""

    def fit(self, loads):
        dates = pd.to_datetime(loads["date"])
        self.first_date_ = dates.min()
        ''' A negative payload is physically impossible. Its magnitude is in the
         same range as the positive observations in the assessment data.'''
        weight = loads["weight"].abs()
        self.weight_by_equipment_ = weight.groupby(loads["equipment"]).median()
        self.weight_median_ = weight.median()
        market = loads["market_index"]
        self.market_by_date_ = market.groupby(dates).median()
        recent = dates > (dates.max() - pd.Timedelta(days=28))
        self.market_by_weekday_ = market[recent].groupby(dates[recent].dt.dayofweek).median()
        self.market_median_ = market.median()
        cities = pd.concat(
            [
                loads[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
                for end in ("pickup", "delivery")
            ],
            ignore_index=True,
        )
        self.city_coords_ = cities.groupby("city")[["lat", "lon"]].median()
        return self

    def transform(self, loads):
        dates = pd.to_datetime(loads["date"])
        empty = pd.Series(np.nan, index=loads.index)
        weekday = dates.dt.dayofweek
        weight = loads["weight"].abs().fillna(loads["equipment"].map(self.weight_by_equipment_))
        market = loads.get("market_index", empty).fillna(dates.map(self.market_by_date_))
        market = market.fillna(weekday.map(self.market_by_weekday_)).fillna(self.market_median_)
        distance = loads["distance"]
        if not (np.isfinite(distance) & (distance > 0)).all():
            raise ValueError("Distances must be finite and positive")
        quarter_end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
        days_left = (quarter_end - dates).dt.days
        features = pd.DataFrame(
            {
                "log_miles": np.log(distance),
                "weight": weight.fillna(self.weight_median_) / 10_000,
                "market": market - 1,
                "years": (dates - self.first_date_).dt.days / 365.25,
                "quarters": 4 * (dates.dt.year - self.first_date_.year)
                + dates.dt.quarter
                - self.first_date_.quarter,
                "quarter_close": (1 - days_left / 30).clip(lower=0),
                "month_progress": (dates.dt.day - 1) / (dates.dt.days_in_month - 1),
                "weekday": weekday,
                "reefer": loads["equipment"].eq("Reefer").astype(float),
                "flatbed": loads["equipment"].eq("Flatbed").astype(float),
            },
            index=loads.index,
        )
        for end in ("pickup", "delivery"):
            for axis in ("lat", "lon"):
                name = f"{end}_{axis}"
                coords = loads.get(name, empty).fillna(loads[end].map(self.city_coords_[axis]))
                if coords.isna().any():
                    raise ValueError(f"A city without training coordinates requires an explicit {name}")
                features[name] = coords
        for axis in ("lat", "lon"):
            features[f"mid_{axis}"] = (features[f"delivery_{axis}"] + features[f"pickup_{axis}"]) / 2
            features[f"delta_{axis}"] = features[f"delivery_{axis}"] - features[f"pickup_{axis}"]
        return features


class RateBasis:
    """Smooth distance, payload and geographic effects for a per-mile regression."""

    def __init__(self, seasonal):
        self.seasonal = seasonal

    def fit(self, x):
        self.curves_ = SplineTransformer(n_knots=8, knots="quantile", include_bias=False)
        self.curves_.fit(x[["log_miles", "weight"]])
        coords = np.vstack([x[["pickup_lat", "pickup_lon"]], x[["delivery_lat", "delivery_lon"]]])
        self.geography_ = SplineTransformer(n_knots=5, include_bias=True)
        self.geography_.fit(coords)
        return self

    def _surface(self, coords):
        lat, lon = np.split(self.geography_.transform(coords), 2, axis=1)
        return (lat[:, :, None] * lon[:, None, :]).reshape(len(coords), -1)

    def transform(self, x):
        curves = self.curves_.transform(x[["log_miles", "weight"]])
        market = x["market"].to_numpy()
        quarter = x["quarter_close"].to_numpy()
        time = x["years"].to_numpy()
        quarters = x["quarters"].to_numpy()
        log_distance = x["log_miles"].to_numpy() - 7
        weekdays = np.eye(7)[x["weekday"].to_numpy()][:, 1:]
        calendar = [
            market,
            time,
            x["month_progress"],
            quarter,
            quarter**2,
            weekdays,
            quarters,
            quarters * quarter,
            market**2,
            market * log_distance,
            market * (x["weight"] - 3),
            time * log_distance,
            quarter * log_distance,
        ]
        if self.seasonal:
            angle = 4 * np.pi * time
            calendar.extend([np.sin(angle), np.cos(angle)])
        equipment = x[["reefer", "flatbed"]].to_numpy()
        adjustments = np.column_stack([curves, market, time, quarter, quarter**2, quarters])
        interactions = (equipment[:, :, None] * adjustments[:, None, :]).reshape(len(x), -1)
        origin = self._surface(x[["pickup_lat", "pickup_lon"]].to_numpy())
        destination = self._surface(x[["delivery_lat", "delivery_lon"]].to_numpy())
        midpoint = self._surface(x[["mid_lat", "mid_lon"]].to_numpy())
        return np.column_stack(
            [
                curves,
                *calendar,
                equipment,
                interactions,
                (origin + destination) / 2,
                midpoint,
                x["delta_lat"] / 10,
                x["delta_lon"] / 20,
            ]
        )


class RobustRateRegressor:
    """Ridge-regularized spline regression with Huber weights on log-rate errors."""

    # A 0.017 change on the log scale is approximately a 1.7% price difference.
    HUBER_DELTA = 0.017

    def __init__(self, seasonal):
        self.basis_ = RateBasis(seasonal)

    def fit(self, x, y):
        self.basis_.fit(x)
        design = self.basis_.transform(x)
        self.regression_ = Ridge(alpha=0.08, solver="cholesky")
        weights = np.ones(len(x))
        for _ in range(7):
            self.regression_.fit(design, y, sample_weight=weights)
            error = np.abs(y - self.regression_.predict(design))
            weights = self.HUBER_DELTA / np.maximum(error, self.HUBER_DELTA)
        return self

    def predict(self, x):
        return self.regression_.predict(self.basis_.transform(x))


def boosted_trees():
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.09,
        max_iter=240,
        max_leaf_nodes=31,
        min_samples_leaf=35,
        l2_regularization=1,
        early_stopping=False,
        random_state=42,
    )


class FreightModel:
    """Fit on labeled loads, then predict a total dollar rate for each new row."""

    def __init__(self, kind):
        if kind not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {kind}")
        self.kind = kind

    def fit(self, loads):
        rates_and_miles = loads[["posted_rate", "distance"]].to_numpy()
        if not (np.isfinite(rates_and_miles) & (rates_and_miles > 0)).all():
            raise ValueError("Fitting requires finite, positive posted rates and distances")
        rate_per_mile = (loads["posted_rate"] / loads["distance"]).to_numpy()
        if self.kind == "baseline":
            self.by_equipment_ = loads.assign(rpm=rate_per_mile).groupby("equipment")["rpm"].median()
            self.global_rate_ = float(np.median(rate_per_mile))
            return self
        self.features_ = LoadFeatures().fit(loads)
        x = self.features_.transform(loads)
        if self.kind == "trees":
            self.estimator_ = boosted_trees().fit(x, rate_per_mile)
            return self
        log_rate = np.log(rate_per_mile)
        self.estimator_ = RobustRateRegressor(seasonal=self.kind == "seasonal_lane").fit(x, log_rate)
        if self.kind in ("lane", "seasonal_lane"):
            ''' Pool sparse routes towards the geographic estimate. Capping each
             observation's vote limits the effect of a single extreme price.'''
            bound = 2 * self.estimator_.HUBER_DELTA
            errors = np.clip(log_rate - self.estimator_.predict(x), -bound, bound)
            routes = (
                loads.assign(error=errors).groupby(["pickup", "delivery"])["error"].agg(["sum", "size"])
            )
            self.route_offset_ = routes["sum"] / (routes["size"] + 1.5)
        return self

    def predict(self, loads):
        if self.kind == "baseline":
            rpm = loads["equipment"].map(self.by_equipment_).fillna(self.global_rate_).to_numpy()
        else:
            x = self.features_.transform(loads)
            estimate = self.estimator_.predict(x)
            if self.kind in ("lane", "seasonal_lane"):
                routes = pd.MultiIndex.from_frame(loads[["pickup", "delivery"]])
                estimate += self.route_offset_.reindex(routes, fill_value=0).to_numpy()
            rpm = estimate if self.kind == "trees" else np.exp(estimate)
        return np.maximum(0.01, rpm * loads["distance"].to_numpy())
