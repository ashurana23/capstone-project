import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42                                                                   
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]                 
CONTACT_COST, SAVE_RATE, CUSTOMER_VALUE = 500, 0.35, 4800
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0) 
    df["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    return df


def encode(df, columns):
    return pd.get_dummies(df[columns], columns=CATEGORICAL, drop_first=True).astype(float)


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def leakage_scan(df):
    rows = []
    for column in NUMERIC + LEAKS:
        x = df[column].fillna(df[column].median())
        a = roc_auc_score(df["churned"], x)
        auc = max(a, 1 - a)
        rows.append((column, round(auc, 4), auc >= 0.90))                  
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_models(df, y, train_idx, test_idx):
    rows = []
    for variant, columns in [("clean", NUMERIC + CATEGORICAL), ("with_leaks", NUMERIC + CATEGORICAL + LEAKS)]:
        X = encode(df, columns)
        model = pipeline(lr()).fit(X.loc[train_idx], y.loc[train_idx])
        auc = roc_auc_score(y.loc[test_idx], model.predict_proba(X.loc[test_idx])[:, 1])
        coef = pd.Series(np.abs(model[-1].coef_[0]), index=X.columns)
        top = coef.max()
        others = coef.drop(coef.idxmax()).median()
        rows.append((variant, round(auc, 4), round(top, 4), round(others, 4)))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"])


def models():
    found = {"lr": lr()}
    for k in [3, 5, 7, 9, 11]:
        found[f"knn_k{k}"] = KNeighborsClassifier(n_neighbors=k)
    found["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    found["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    found["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    found["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)  
    for n in [10, 20, 50, 100]:
        found[f"rf_{n}"] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for rate in [0.1, 0.5]:
        found[f"gb_lr{rate}"] = GradientBoostingClassifier(learning_rate=rate, max_depth=3,
                                                           n_estimators=100, random_state=SEED)
    return found


def compare_models(X_train, y_train):
    rows = []
    for name, model in models().items():
        s = cross_validate(pipeline(model), X_train, y_train, cv=CV, return_train_score=True,
                           scoring=["f1", "roc_auc", "accuracy"])
        auc_mean, auc_std = s["test_roc_auc"].mean(), s["test_roc_auc"].std(ddof=1)
        rows.append((name, s["test_f1"].mean(), s["test_f1"].std(ddof=1), auc_mean, auc_std,
                     auc_mean - 2 * auc_std, auc_mean + 2 * auc_std, s["test_accuracy"].mean(),
                     s["train_accuracy"].mean(), s["fit_time"].mean()))
    return pd.DataFrame(rows, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
                                       "cv_auc_low", "cv_auc_high", "cv_accuracy_mean",
                                       "train_accuracy_mean", "fit_seconds_mean"]).round(4)


def scores(y_true, proba, cut=0.5):
    pred = (proba >= cut).astype(int)
    return (accuracy_score(y_true, pred), precision_score(y_true, pred, zero_division=0),
            recall_score(y_true, pred), f1_score(y_true, pred), roc_auc_score(y_true, proba))


def imbalance(X_train, y_train, X_test, y_test):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    train, test = prep.transform(X_train), prep.transform(X_test)
    smote_X, smote_y = SMOTE(random_state=SEED).fit_resample(train, y_train) 
    rows = []
    for strategy, model, X, y in [
            ("none", lr(), train, y_train),
            ("class_weight_balanced",
             LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"), train, y_train), 
            ("smote", lr(), smote_X, smote_y)]:
        model.fit(X, y)
        rows.append((strategy, *scores(y_test, model.predict_proba(test)[:, 1])))
    table = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4)
    return table, len(smote_y), int(smote_y.sum())


def net_value(tp, fp, cost=CONTACT_COST):
   
    return tp * SAVE_RATE * CUSTOMER_VALUE - (tp + fp) * cost             


def threshold_table(y_test, proba):
    rows = []
    for t in THRESHOLDS:
        pred = (proba >= t).astype(int)
        tp = int(((pred == 1) & (y_test == 1)).sum())
        fp = int(((pred == 1) & (y_test == 0)).sum())
        fn = int(((pred == 0) & (y_test == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append((t, tp, fp, fn, round(precision, 4), round(recall, 4), round(f1, 4), net_value(tp, fp)))
    return pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])


if __name__ == "__main__":
    df = load()
    y = df["churned"]
    X = encode(df, NUMERIC + CATEGORICAL)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

   
    lazy = np.zeros(len(y_test))
    split = {"train_rows": len(X_train), "test_rows": len(X_test),
             "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
             "lazy_accuracy": round(accuracy_score(y_test, lazy), 4),
             "lazy_recall": recall_score(y_test, lazy, zero_division=0)}

   
    leakage_scan(df).to_csv("outputs/leakage_scan.csv", index=False)
    leakage_models(df, y, X_train.index, X_test.index).to_csv("outputs/leakage_model_comparison.csv", index=False)

   
    compare_models(X_train, y_train).to_csv("outputs/model_comparison.csv", index=False)

   
    table, smote_rows, smote_churners = imbalance(X_train, y_train, X_test, y_test)
    table.to_csv("outputs/imbalance_comparison.csv", index=False)
    split["smote_train_rows"], split["smote_train_churners"] = smote_rows, smote_churners
    with open("outputs/split_and_baseline.json", "w") as f:
        json.dump(split, f, indent=2)

    
    model = pipeline(lr()).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    thresholds = threshold_table(y_test.to_numpy(), proba)
    thresholds.to_csv("outputs/threshold_table.csv", index=False)
    best = thresholds.loc[thresholds["net_value_inr"].idxmax()]
    best_f1 = thresholds.loc[thresholds["f1"].idxmax()]
    T = float(best["threshold"])
    with open("outputs/chosen_threshold.json", "w") as f:
        json.dump({"threshold": T, "net_value_inr": float(best["net_value_inr"]),
                   "f1_optimal_threshold": float(best_f1["threshold"]),
                   "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"])}, f, indent=2)

    
    double = thresholds[["threshold", "tp", "fp"]].copy()
    double["net_value_inr"] = net_value(double["tp"], double["fp"], cost=2 * CONTACT_COST)
    double.to_csv("outputs/threshold_double_cost.csv", index=False)

    
    pd.DataFrame({"feature": X.columns, "coefficient": model[-1].coef_[0].round(4)}).to_csv(
        "outputs/lr_coefficients.csv", index=False)
    oof = cross_val_predict(pipeline(lr()), X, y, cv=CV, method="predict_proba")[:, 1].round(4)
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))  
    churn_scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band})
    churn_scores.to_csv("outputs/churn_scores.csv", index=False)
    summary = {"oof_roc_auc": round(roc_auc_score(y, oof), 4), "threshold": T,
               "rows_per_band": churn_scores["risk_band"].value_counts().to_dict(),
               "churn_rate_per_band": y.groupby(band).mean().round(4).to_dict()}
    with open("outputs/churn_scores_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))