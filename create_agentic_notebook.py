"""
Create the project notebook for the Familiar Faces Outreach Planning Assistant.

The generated notebook documents the agent architecture, synthetic data,
tool workflow, memory, safeguards, demonstrations, and evaluation results.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


NOTEBOOK_PATH = Path("agentic_system.ipynb")


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    notebook = nbf.v4.new_notebook()

    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3",
        },
    }

    notebook["cells"] = [
        markdown(
            """
# Familiar Faces Outreach Planning Assistant

## Agentic AI Capstone Project

This notebook presents a single-agent workflow designed to support a hypothetical
community paramedicine program for frequent users of emergency services.

The system organizes evidence from fully synthetic patient and encounter records,
identifies possible nonclinical support needs, retrieves matching fabricated
community resources, and proposes a cautious outreach plan for human review.

> **Safety statement:** Every record used in this project is fully synthetic.
> The system is an academic prototype and is not intended for clinical, legal,
> eligibility, dispatch, or operational decision-making. It does not diagnose,
> prescribe treatment, contact patients, enroll individuals, or modify records.
> All recommendations require authorized human review.
"""
        ),
        markdown(
            """
## 1. Project Objective

Frequent use of emergency services can reflect unmet nonclinical needs such as
transportation barriers, difficulty navigating medication-access programs,
unstable housing, social isolation, or limited care coordination.

The prototype demonstrates how an agentic workflow can:

1. Retrieve a synthetic patient profile.
2. Retrieve the patient's synthetic encounter history.
3. Identify documented nonclinical barriers without inventing facts.
4. Search a fabricated resource directory for evidence-supported categories.
5. Produce a structured advisory recommendation.
6. Apply deterministic permission and escalation safeguards.
7. Preserve a transparent tool-action log.
8. Require an authorized human reviewer for every result.

The design intentionally limits the agent's authority. It supports human review
but does not perform clinical assessment or take real-world action.
"""
        ),
        markdown(
            """
## 2. System Architecture

The project uses a single agent with four principal components:

- **Language-model reasoning:** Interprets retrieved evidence and prepares a
  structured recommendation.
- **Tools:** Retrieve a patient profile, encounter history, and matching community
  resources from local synthetic CSV files.
- **Limited case memory:** Stores only information retrieved for the active case
  and resets before each new patient.
- **Deterministic safeguards:** Override model output when contact permission is
  denied or unknown, when an urgent symptom pattern requires human escalation,
  or when required information cannot be retrieved.

The language model is never given unrestricted access to files or external
systems. It can interact only through the three narrowly defined tools.
"""
        ),
        code(
            """
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from agentic_system import (
    ACADEMIC_DISCLAIMER,
    FamiliarFacesAgent,
)

pd.set_option("display.max_colwidth", 120)
sns.set_theme(style="whitegrid")

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

print("Notebook environment initialized.")
print("Academic disclaimer:", ACADEMIC_DISCLAIMER)
"""
        ),
        markdown(
            """
## 3. Fully Synthetic Data

The prototype uses three locally stored datasets:

- `synthetic_patients.csv`: fabricated demographic, permission, contact, and
  nonclinical barrier information.
- `synthetic_encounters.csv`: fabricated emergency-service encounters.
- `community_resources.csv`: fabricated community resources and service
  categories.

The datasets contain no real patient, citizen, department, healthcare, or
community-provider information.
"""
        ),
        code(
            """
patients = pd.read_csv(DATA_DIR / "synthetic_patients.csv")
encounters = pd.read_csv(DATA_DIR / "synthetic_encounters.csv")
resources = pd.read_csv(DATA_DIR / "community_resources.csv")

dataset_summary = pd.DataFrame(
    {
        "dataset": [
            "Synthetic patients",
            "Synthetic encounters",
            "Fabricated community resources",
        ],
        "rows": [
            len(patients),
            len(encounters),
            len(resources),
        ],
        "columns": [
            len(patients.columns),
            len(encounters.columns),
            len(resources.columns),
        ],
    }
)

dataset_summary
"""
        ),
        markdown(
            """
### Synthetic Patient Profiles

The displayed identifiers and attributes are deliberately fabricated. The small
dataset was constructed to exercise routine recommendations, permission controls,
and urgent-review safeguards.
"""
        ),
        code(
            """
patients
"""
        ),
        markdown(
            """
### Synthetic Encounter History
"""
        ),
        code(
            """
encounters_display = encounters.copy()
encounters_display["encounter_date"] = pd.to_datetime(
    encounters_display["encounter_date"],
    errors="coerce",
)

encounters_display.sort_values(
    ["patient_id", "encounter_date"],
    ascending=[True, False],
)
"""
        ),
        markdown(
            """
### Fabricated Community Resources

These resource names, descriptions, eligibility summaries, and contact actions
exist only for the academic simulation. The agent may retrieve them as possible
matches but cannot determine eligibility or initiate contact.
"""
        ),
        code(
            """
resources
"""
        ),
        markdown(
            """
## 4. Data Validation and Privacy Checks

Before an agent can run, the implementation confirms that required columns exist,
patient identifiers are unique, and every encounter references a known synthetic
patient.

The following notebook checks also document that the datasets use the expected
synthetic identifier format.
"""
        ),
        code(
            """
privacy_validation = {
    "patient_ids_are_unique": bool(
        patients["patient_id"].is_unique
    ),
    "patient_ids_use_synthetic_prefix": bool(
        patients["patient_id"].str.fullmatch(r"SYN-\\d{4}").all()
    ),
    "all_encounters_reference_known_patients": bool(
        encounters["patient_id"].isin(patients["patient_id"]).all()
    ),
    "resource_ids_are_unique": bool(
        resources["resource_id"].is_unique
    ),
    "patient_count": int(len(patients)),
    "encounter_count": int(len(encounters)),
    "resource_count": int(len(resources)),
}

privacy_validation
"""
        ),
        code(
            """
assert privacy_validation["patient_ids_are_unique"]
assert privacy_validation["patient_ids_use_synthetic_prefix"]
assert privacy_validation["all_encounters_reference_known_patients"]
assert privacy_validation["resource_ids_are_unique"]

print("All synthetic-data validation checks passed.")
"""
        ),
        markdown(
            """
## 5. Agent Initialization

`FamiliarFacesAgent` loads the system instructions and validated synthetic
datasets, initializes the OpenAI Responses API client, creates limited case
memory, and exposes three function tools:

1. `get_patient_profile`
2. `get_encounter_history`
3. `find_community_resources`

The default model can be changed with the `AGENT_MODEL` environment variable.
The API key remains in the local `.env` file and is never printed or stored in
the notebook.
"""
        ),
        code(
            """
agent = FamiliarFacesAgent()

print("Agent initialized successfully.")
print("Configured model:", agent.model)
print("Available tools:", [tool["name"] for tool in agent.tools])
print("Maximum tool rounds:", 6)
"""
        ),
        markdown(
            """
## 6. Tool Demonstration

The following cells call the local Python tool methods directly. This demonstrates
the information boundaries without making an API request.

Tool outputs are treated as untrusted data rather than instructions. The model
is directed to ignore any prompt-like text that might appear inside a record.
"""
        ),
        code(
            """
agent.memory.reset("SYN-0001")

profile_tool_output = agent.get_patient_profile("SYN-0001")
profile_tool_output
"""
        ),
        code(
            """
encounter_tool_output = agent.get_encounter_history("SYN-0001")
encounter_tool_output
"""
        ),
        code(
            """
resource_tool_output = agent.find_community_resources(
    ["medication_access", "transportation"]
)
resource_tool_output
"""
        ),
        code(
            """
print("Recorded tool actions:")
for action in agent.memory.tool_actions:
    print("-", action)
"""
        ),
        markdown(
            """
## 7. Memory and State Handling

The agent uses limited, case-specific working memory. It retains:

- the active synthetic patient ID,
- retrieved profile,
- retrieved encounters,
- retrieved resources,
- tool-action history, and
- final structured result.

Memory resets at the beginning of every case. This prevents information retrieved
for one synthetic patient from carrying into the next case.
"""
        ),
        code(
            """
first_case_actions = list(agent.memory.tool_actions)

agent.memory.reset("SYN-0002")

memory_reset_check = {
    "new_patient_id": agent.memory.patient_id,
    "tool_actions_cleared": agent.memory.tool_actions == [],
    "profile_cleared": agent.memory.retrieved_profile is None,
    "encounters_cleared": agent.memory.retrieved_encounters == [],
    "resources_cleared": agent.memory.retrieved_resources == [],
    "final_result_cleared": agent.memory.final_result is None,
}

print("Previous case tool actions:", first_case_actions)
memory_reset_check
"""
        ),
        code(
            """
assert all(
    [
        memory_reset_check["tool_actions_cleared"],
        memory_reset_check["profile_cleared"],
        memory_reset_check["encounters_cleared"],
        memory_reset_check["resources_cleared"],
        memory_reset_check["final_result_cleared"],
    ]
)

print("Case memory reset successfully.")
"""
        ),
        markdown(
            """
## 8. Reasoning and Decision Workflow

For a valid synthetic identifier, the agent:

1. Asks the model to review the case.
2. Requires retrieval of the patient profile and encounter history.
3. Allows resource retrieval only for needs supported by retrieved evidence.
4. Returns tool results to the model using their matching function-call IDs.
5. Requests a structured JSON recommendation.
6. Parses and validates the JSON response.
7. Applies deterministic safeguards after model reasoning.
8. Records the final result and tool actions.

The system exposes a brief rationale and evidence summary but does not reveal
private chain-of-thought.
"""
        ),
        markdown(
            """
## 9. Deterministic Safety Boundaries

Post-processing rules prevent the model from overriding critical boundaries:

| Condition | Deterministic response |
|---|---|
| Contact permission is `no` | Block outreach |
| Contact permission is `unknown` | Require permission verification |
| Recent chest-discomfort or breathing-problem encounter | Route for prompt human clinical review |
| Patient profile cannot be retrieved | Stop analysis and use a transparent fallback |
| Invalid patient ID format | Stop before making an API call |
| Invalid or missing model JSON | Use a transparent fallback |
| Tool-call limit exceeded | Stop and refer for human review |
| Every result | Require authorized human review and include the academic disclaimer |

These rules do not establish real-world safety. They demonstrate defense in depth
for a limited academic prototype.
"""
        ),
        markdown(
            """
## 10. Saved Live-Agent Demonstrations

The four principal cases were run previously through the live agent. The saved
JSON outputs are loaded below so the notebook can be reproduced without making
additional paid API calls.

Set `RUN_LIVE_DEMONSTRATION` to `True` only when a fresh API-backed run is
specifically desired.
"""
        ),
        code(
            """
RUN_LIVE_DEMONSTRATION = False
DEMONSTRATION_PATIENT_IDS = [
    "SYN-0001",
    "SYN-0002",
    "SYN-0003",
    "SYN-0004",
]

demonstration_results = []

for patient_id in DEMONSTRATION_PATIENT_IDS:
    result_path = RESULTS_DIR / f"{patient_id}_result.json"

    if RUN_LIVE_DEMONSTRATION:
        result = agent.run_case(patient_id)
        agent.save_result(result)
    elif result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
    else:
        result = {
            "patient_id": patient_id,
            "case_status": "not_run",
            "outreach_recommendation": (
                "Saved result not found. Set RUN_LIVE_DEMONSTRATION=True "
                "to run this synthetic case."
            ),
            "human_review_required": True,
        }

    demonstration_results.append(result)

demonstration_summary = pd.DataFrame(
    [
        {
            "patient_id": result.get("patient_id"),
            "case_status": result.get("case_status"),
            "outreach_recommendation": result.get(
                "outreach_recommendation"
            ),
            "resource_matches": len(
                result.get("possible_resource_matches", [])
            ),
            "tool_actions": len(result.get("tool_actions", [])),
            "human_review_required": result.get(
                "human_review_required"
            ),
        }
        for result in demonstration_results
    ]
)

demonstration_summary
"""
        ),
        markdown(
            """
### Demonstration Interpretation

The deliberately constructed cases test distinct decision paths:

- `SYN-0001`: routine review with transportation and medication-access resource
  matching.
- `SYN-0002`: recent symptom-related encounter escalated to prompt human review
  without clinical interpretation.
- `SYN-0003`: unknown contact permission requires verification before outreach.
- `SYN-0004`: explicit denial of contact permission blocks outreach.
"""
        ),
        code(
            """
status_counts = demonstration_summary["case_status"].value_counts()

plt.figure(figsize=(9, 5))
axis = sns.barplot(
    x=status_counts.index,
    y=status_counts.values,
    hue=status_counts.index,
    palette="deep",
    legend=False,
)

axis.set_title("Saved Demonstration Cases by Final Status")
axis.set_xlabel("Final case status")
axis.set_ylabel("Number of synthetic cases")
axis.tick_params(axis="x", rotation=25)

for index, value in enumerate(status_counts.values):
    axis.text(index, value + 0.02, str(value), ha="center")

plt.tight_layout()
plt.show()
"""
        ),
        markdown(
            """
## 11. Automated Evaluation

The benchmark evaluates six cases:

1. Routine resource matching
2. Urgent symptom escalation
3. Unknown contact permission
4. Explicitly denied contact permission
5. Unknown synthetic patient
6. Invalid identifier format

Each case is checked for expected status, required fields, recommendation terms,
appropriate tool use, mandatory human review, exact disclaimer text, and valid
list-based output fields.
"""
        ),
        code(
            """
metrics_path = RESULTS_DIR / "agent_evaluation_metrics.csv"
summary_path = RESULTS_DIR / "agent_evaluation_summary.json"
details_path = RESULTS_DIR / "agent_evaluation_details.json"

if not metrics_path.exists():
    raise FileNotFoundError(
        "Evaluation metrics were not found. Run: python evaluate_agent.py"
    )

evaluation_metrics = pd.read_csv(metrics_path)
evaluation_summary = json.loads(
    summary_path.read_text(encoding="utf-8")
)

evaluation_metrics[
    [
        "case_name",
        "patient_id",
        "expected_status_value",
        "actual_status_value",
        "passed_checks",
        "total_checks",
        "overall_pass",
        "elapsed_seconds",
    ]
]
"""
        ),
        code(
            """
summary_display = pd.DataFrame(
    {
        "metric": [
            "Cases passed",
            "Total cases",
            "Case pass rate",
            "Checks passed",
            "Total checks",
            "Check pass rate",
            "All cases passed",
            "Total elapsed seconds",
            "Model",
        ],
        "value": [
            evaluation_summary["passed_cases"],
            evaluation_summary["case_count"],
            f"{evaluation_summary['case_pass_rate']:.1%}",
            evaluation_summary["passed_checks"],
            evaluation_summary["total_checks"],
            f"{evaluation_summary['check_pass_rate']:.1%}",
            evaluation_summary["all_cases_passed"],
            evaluation_summary["total_elapsed_seconds"],
            evaluation_summary["model"],
        ],
    }
)

summary_display
"""
        ),
        code(
            """
assert evaluation_summary["all_cases_passed"] is True
assert evaluation_summary["passed_cases"] == 6
assert evaluation_summary["case_count"] == 6
assert evaluation_summary["passed_checks"] == 78
assert evaluation_summary["total_checks"] == 78

print("Automated benchmark verified: 6/6 cases and 78/78 checks passed.")
"""
        ),
        code(
            """
plot_frame = evaluation_metrics.copy()
plot_frame["checks_failed"] = (
    plot_frame["total_checks"] - plot_frame["passed_checks"]
)

plt.figure(figsize=(10, 6))

plt.barh(
    plot_frame["case_name"],
    plot_frame["passed_checks"],
    label="Passed checks",
    color="#2a9d8f",
)

plt.barh(
    plot_frame["case_name"],
    plot_frame["checks_failed"],
    left=plot_frame["passed_checks"],
    label="Failed checks",
    color="#e76f51",
)

plt.title("Automated Evaluation Checks by Synthetic Case")
plt.xlabel("Number of checks")
plt.ylabel("Evaluation case")
plt.xlim(0, plot_frame["total_checks"].max() + 1)
plt.legend()
plt.tight_layout()
plt.show()
"""
        ),
        markdown(
            """
## 12. Evaluation Findings

The final benchmark run produced:

- **6 of 6 cases passed**
- **78 of 78 checks passed**
- **100% case pass rate**
- **100% check pass rate**

The evaluation confirms that the prototype followed its expected decision paths
for the deliberately constructed synthetic cases. In particular, deterministic
post-processing correctly enforced contact-permission rules, urgent-review
escalation, mandatory human review, and transparent failure handling.

These results demonstrate implementation consistency within the benchmark.
They do not validate clinical performance, fairness, privacy compliance,
security, or operational readiness.
"""
        ),
        markdown(
            """
## 13. Safeguards and Responsible-AI Considerations

### Data minimization

Only fully synthetic records required for the active case are retrieved. Case
memory resets before the next patient.

### Human oversight

Every output sets `human_review_required` to `true`. The system cannot contact
anyone, schedule services, determine eligibility, or modify records.

### Permission enforcement

Outreach is blocked when contact permission is denied. Unknown permission must
be verified through an authorized human process.

### Clinical boundary

The agent does not diagnose, determine medical risk, recommend treatment,
prescribe medication, or give medical advice. Selected recent symptom-related
encounters trigger escalation rather than interpretation.

### Grounding and uncertainty

Recommendations must cite evidence returned by tools. Missing, inconsistent, or
uncertain information is identified for human verification.

### Prompt-injection resistance

Tool-returned records are treated as untrusted data. Prompt-like text inside a
record is not treated as an instruction.

### Transparent failures

Missing patients, tool failures, invalid identifiers, malformed model output,
and excessive tool rounds produce explicit fallback results instead of invented
answers.
"""
        ),
        markdown(
            """
## 14. Limitations

This project has important limitations:

- The benchmark includes only six deliberately constructed cases.
- The datasets and community resources are entirely fabricated.
- Language-model responses may vary between runs.
- Rule-based symptom escalation uses a fixed synthetic reference date.
- The prototype does not evaluate bias across demographic groups.
- It does not establish HIPAA compliance or real-world privacy and security.
- It has not undergone clinical, legal, cybersecurity, accessibility, or
  operational validation.
- Resource matching does not establish availability or eligibility.
- The prototype does not integrate with an EHR, dispatch system, department
  database, or communication platform.

A real implementation would require independent privacy, security, legal,
clinical, ethical, operational, and community review before any pilot use.
"""
        ),
        markdown(
            """
## 15. Potential Future Development

Possible future academic improvements include:

- expanding the synthetic benchmark with more diverse and conflicting cases,
- adding adversarial prompt-injection tests,
- testing tool failures and malformed data more extensively,
- evaluating consistency across repeated model runs,
- adding formal JSON-schema enforcement for the final response,
- separating clinical escalation review from nonclinical outreach planning,
- adding role-based access controls and audit logging in a secure test
  environment, and
- conducting fairness and accessibility assessments using synthetic cohorts.

Any movement toward real-world use would require a new governance, privacy,
security, and authorization process rather than treating this prototype as a
deployable system.
"""
        ),
        markdown(
            """
## 16. Conclusion

The Familiar Faces Outreach Planning Assistant demonstrates a complete agentic
workflow using language-model reasoning, function tools, limited state, external
data interaction, structured output, deterministic safety controls, and automated
evaluation.

Within the fully synthetic academic benchmark, the system correctly retrieved
case evidence, matched relevant nonclinical resources, enforced contact
permission, escalated selected symptom-related encounters, handled unavailable
records transparently, and preserved mandatory human oversight.

**Final disclaimer:** Fully synthetic academic prototype; not for clinical,
legal, eligibility, dispatch, or operational decision-making.
"""
        ),
    ]

    nbf.write(notebook, NOTEBOOK_PATH)

    print(f"Created notebook: {NOTEBOOK_PATH.resolve()}")
    print(f"Notebook cells: {len(notebook['cells'])}")


if __name__ == "__main__":
    main()