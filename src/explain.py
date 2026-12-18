import numpy as np

NAMES = {
    "number_inpatient": "prior inpatient stays in the past year",
    "number_emergency": "prior emergency visits in the past year",
    "number_outpatient": "prior outpatient visits in the past year",
    "total_prior_visits": "total prior hospital visits",
    "time_in_hospital": "days spent in hospital",
    "num_medications": "number of medications",
    "num_lab_procedures": "number of lab tests",
    "num_procedures": "number of procedures",
    "number_diagnoses": "number of diagnoses",
    "n_meds_taken": "number of diabetes medications taken",
    "n_meds_changed": "number of medication changes",
    "meds_per_day": "medications per hospital day",
    "labs_per_day": "lab tests per hospital day",
}
PREFIXES = ["diag_1_group", "diag_2_group", "diag_3_group", "discharge_disposition_id",
            "admission_source_id", "admission_type_id", "age", "race", "gender",
            "insulin", "change", "diabetesMed", "A1Cresult", "max_glu_serum"]


def _split(feature):
    for pre in PREFIXES:
        if feature.startswith(pre + "_"):
            return pre, feature[len(pre) + 1:].replace("_", " ").strip()
    return None, None


def pretty(feature, value):
    if feature in NAMES:
        return f"{NAMES[feature]} ({value:g})"
    pre, level = _split(feature)
    if pre:
        return f"{pre.replace('_', ' ').replace(' id', '')}: {level}"
    return feature.replace("_", " ")


def top_factors(shap_row, x_row, columns, k=5):
    out = []
    for j in np.argsort(-np.abs(shap_row)):
        col = columns[j]
        pre, _ = _split(col)
        if pre and x_row[j] == 0:
            continue
        out.append({"feature": col, "value": float(x_row[j]),
                    "effect": "raises risk" if shap_row[j] > 0 else "lowers risk"})
        if len(out) == k:
            break
    return out


def explain_rules(risk, factors, base_rate=0.09):
    up = [pretty(f["feature"], f["value"]) for f in factors if f["effect"] == "raises risk"]
    down = [pretty(f["feature"], f["value"]) for f in factors if f["effect"] == "lowers risk"]
    level = "well above" if risk >= 2 * base_rate else "above" if risk > base_rate else "below"
    s1 = (f"The model estimates a {risk:.0%} chance of readmission within 30 days, "
          f"which is {level} the average of about {base_rate:.0%}.")
    s2 = ("Factors associated with higher predicted risk: " + "; ".join(up) + "."
          if up else "No single factor strongly raised the predicted risk.")
    if down:
        s2 += " Factors associated with lower risk: " + "; ".join(down) + "."
    s3 = "This is a statistical estimate, not a diagnosis, and it needs human judgment."
    return " ".join([s1, s2, s3])
