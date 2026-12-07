import torch.nn as nn

FEATURES = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
            "num_medications", "number_outpatient", "number_emergency",
            "number_inpatient", "number_diagnoses", "gender_male",
            "med_changed", "on_diabetes_med"]

def build_model(n_features):
    return nn.Sequential(
        nn.Linear(n_features, 32), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(32, 16), nn.ReLU(),
        nn.Linear(16, 1),
    )
