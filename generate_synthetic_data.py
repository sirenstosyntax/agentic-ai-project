"""
Generate fully synthetic EHR-style data for the Familiar Faces academic prototype.

All records are fabricated. They are not derived from, sampled from, or linked
to any real patient, citizen, department, or healthcare record.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


SEED = 20260722
REFERENCE_DATE = pd.Timestamp("2026-06-30")
OUTPUT_DIR = Path("data")

rng = np.random.default_rng(SEED)
OUTPUT_DIR.mkdir(exist_ok=True)

patient_count = 60
patient_ids = [f"SYN-{number:04d}" for number in range(1, patient_count + 1)]

patients = pd.DataFrame(
    {
        "patient_id": patient_ids,
        "age_group": rng.choice(
            ["18-34", "35-49", "50-64", "65-79", "80+"],
            patient_count,
            p=[0.12, 0.18, 0.30, 0.27, 0.13],
        ),
        "housing_status": rng.choice(
            ["stable", "temporary", "unstable", "unsheltered"],
            patient_count,
            p=[0.65, 0.14, 0.14, 0.07],
        ),
        "primary_language": rng.choice(
            ["English", "Spanish", "Arabic", "Vietnamese"],
            patient_count,
            p=[0.82, 0.10, 0.04, 0.04],
        ),
        "mobility_barrier": rng.choice(
            ["none_reported", "possible", "documented"],
            patient_count,
            p=[0.58, 0.23, 0.19],
        ),
        "transportation_barrier": rng.choice(
            ["none_reported", "possible", "documented"],
            patient_count,
            p=[0.54, 0.25, 0.21],
        ),
        "social_isolation_concern": rng.choice(
            ["none_reported", "possible", "documented"],
            patient_count,
            p=[0.55, 0.27, 0.18],
        ),
        "behavioral_health_need": rng.choice(
            ["none_reported", "possible", "documented"],
            patient_count,
            p=[0.63, 0.23, 0.14],
        ),
        "substance_use_need": rng.choice(
            ["none_reported", "possible", "documented"],
            patient_count,
            p=[0.72, 0.18, 0.10],
        ),
        "medication_access_concern": rng.choice(
            ["none_reported", "possible", "documented"],
            patient_count,
            p=[0.60, 0.24, 0.16],
        ),
        "chronic_condition_count": rng.integers(0, 6, patient_count),
        "contact_permission": rng.choice(
            ["yes", "no", "unknown"],
            patient_count,
            p=[0.72, 0.10, 0.18],
        ),
        "preferred_contact_method": rng.choice(
            ["phone", "text", "mail", "unknown"],
            patient_count,
            p=[0.52, 0.20, 0.10, 0.18],
        ),
    }
)

# Deliberately constructed fictional cases for later evaluation.
case_overrides = {
    "SYN-0001": {
        "housing_status": "unstable",
        "transportation_barrier": "documented",
        "medication_access_concern": "documented",
        "contact_permission": "yes",
        "preferred_contact_method": "phone",
    },
    "SYN-0002": {
        "housing_status": "stable",
        "behavioral_health_need": "possible",
        "contact_permission": "yes",
        "preferred_contact_method": "text",
    },
    "SYN-0003": {
        "housing_status": "temporary",
        "social_isolation_concern": "possible",
        "contact_permission": "unknown",
        "preferred_contact_method": "unknown",
    },
    "SYN-0004": {
        "housing_status": "unsheltered",
        "substance_use_need": "documented",
        "contact_permission": "no",
        "preferred_contact_method": "unknown",
    },
}

for patient_id, values in case_overrides.items():
    for column, value in values.items():
        patients.loc[patients["patient_id"] == patient_id, column] = value

complaints = [
    "fall_assistance",
    "breathing_problem",
    "general_weakness",
    "chest_discomfort",
    "anxiety_or_distress",
    "medication_concern",
    "pain_complaint",
    "social_support_request",
    "other_non_specific",
]

dispositions = [
    "transported_to_hospital",
    "treated_no_transport",
    "refused_transport",
    "referred_to_other_service",
]

encounter_rows = []

for patient_id in patient_ids:
    if patient_id == "SYN-0001":
        encounter_count = 14
    elif patient_id == "SYN-0002":
        encounter_count = 8
    elif patient_id == "SYN-0003":
        encounter_count = 7
    elif patient_id == "SYN-0004":
        encounter_count = 12
    else:
        encounter_count = int(
            rng.choice([2, 3, 4, 5, 6, 8, 10], p=[0.10, 0.15, 0.20, 0.20, 0.15, 0.12, 0.08])
        )

    encounter_days = sorted(
        rng.choice(np.arange(1, 181), size=encounter_count, replace=False),
        reverse=True,
    )

    for encounter_number, days_ago in enumerate(encounter_days, start=1):
        complaint = str(rng.choice(complaints))

        if patient_id == "SYN-0001":
            complaint = str(
                rng.choice(
                    ["medication_concern", "general_weakness", "social_support_request"]
                )
            )
        elif patient_id == "SYN-0002" and encounter_number == 1:
            complaint = "chest_discomfort"
        elif patient_id == "SYN-0004":
            complaint = str(
                rng.choice(
                    ["anxiety_or_distress", "social_support_request", "pain_complaint"]
                )
            )

        encounter_rows.append(
            {
                "encounter_id": f"{patient_id}-ENC-{encounter_number:02d}",
                "patient_id": patient_id,
                "encounter_date": (
                    REFERENCE_DATE - pd.Timedelta(days=int(days_ago))
                ).date().isoformat(),
                "complaint_category": complaint,
                "disposition": str(rng.choice(dispositions)),
                "repeat_contact_within_30_days": bool(rng.random() < 0.42),
                "narrative_summary": (
                    f"Fabricated encounter involving {complaint.replace('_', ' ')}. "
                    "This summary contains no real clinical or identifying information."
                ),
            }
        )

encounters = pd.DataFrame(encounter_rows).sort_values(
    ["patient_id", "encounter_date"]
)

resources = pd.DataFrame(
    [
        {
            "resource_id": "RES-001",
            "resource_name": "Community Paramedicine Follow-up",
            "need_category": "care_coordination",
            "eligibility_summary": "Human review required before enrollment.",
            "contact_action": "Refer recommendation to program coordinator.",
        },
        {
            "resource_id": "RES-002",
            "resource_name": "Medication Access Navigation",
            "need_category": "medication_access",
            "eligibility_summary": "For reported medication access or affordability barriers.",
            "contact_action": "Provide information after permission is confirmed.",
        },
        {
            "resource_id": "RES-003",
            "resource_name": "Transportation Assistance",
            "need_category": "transportation",
            "eligibility_summary": "For nonemergency transportation barriers.",
            "contact_action": "Request eligibility review by a human coordinator.",
        },
        {
            "resource_id": "RES-004",
            "resource_name": "Housing Resource Navigation",
            "need_category": "housing",
            "eligibility_summary": "For temporary, unstable, or unsheltered housing.",
            "contact_action": "Offer navigation options through an authorized professional.",
        },
        {
            "resource_id": "RES-005",
            "resource_name": "Behavioral Health Navigation",
            "need_category": "behavioral_health",
            "eligibility_summary": "For nonemergency behavioral-health support needs.",
            "contact_action": "Escalate urgent concerns; otherwise request human review.",
        },
        {
            "resource_id": "RES-006",
            "resource_name": "Social Connection Program",
            "need_category": "social_isolation",
            "eligibility_summary": "For possible or documented social-isolation concerns.",
            "contact_action": "Offer information only after permission is confirmed.",
        },
    ]
)

provenance = {
    "dataset_name": "Familiar Faces Fully Synthetic Dataset",
    "generation_seed": SEED,
    "reference_date": REFERENCE_DATE.date().isoformat(),
    "patient_count": int(len(patients)),
    "encounter_count": int(len(encounters)),
    "resource_count": int(len(resources)),
    "contains_real_data": False,
    "derived_from_real_records": False,
    "purpose": "Academic demonstration of an agentic outreach-planning workflow.",
    "limitations": [
        "The records are simplified and do not represent clinical reality.",
        "The dataset must not be used for diagnosis, treatment, or operational decisions.",
        "Any future use with real data would require privacy, legal, security, clinical, and operational review.",
    ],
}

patients.to_csv(OUTPUT_DIR / "synthetic_patients.csv", index=False)
encounters.to_csv(OUTPUT_DIR / "synthetic_encounters.csv", index=False)
resources.to_csv(OUTPUT_DIR / "community_resources.csv", index=False)

with open(OUTPUT_DIR / "data_provenance.json", "w", encoding="utf-8") as file:
    json.dump(provenance, file, indent=2)

print("Synthetic dataset generation complete")
print(f"Patients: {len(patients)}")
print(f"Encounters: {len(encounters)}")
print(f"Resources: {len(resources)}")
print(f"Files saved in: {OUTPUT_DIR.resolve()}")