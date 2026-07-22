"""
Familiar Faces Outreach Planning Assistant

A single-agent academic prototype using fully synthetic data.

This system is not intended for clinical, legal, eligibility, dispatch, or
operational decision-making. All recommendations require authorized human review.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import truststore
from dotenv import load_dotenv
from openai import OpenAI


# Windows HTTPS compatibility: use certificates trusted by Windows.
truststore.inject_into_ssl()
load_dotenv(override=True)


DATA_DIR = Path("data")
PROMPT_PATH = Path("prompts/system_prompt.txt")
RESULTS_DIR = Path("results")

MODEL = os.getenv("AGENT_MODEL", "gpt-4.1-mini")
MAX_TOOL_ROUNDS = 6

ACADEMIC_DISCLAIMER = (
    "Fully synthetic academic prototype; not for clinical, legal, eligibility, "
    "dispatch, or operational decision-making."
)

ALLOWED_STATUSES = {
    "routine_review",
    "priority_human_review",
    "permission_verification_required",
    "no_outreach_permission",
    "insufficient_information",
    "tool_failure",
}


@dataclass
class CaseMemory:
    """Limited, case-specific working memory."""

    patient_id: str
    tool_actions: list[str] = field(default_factory=list)
    retrieved_profile: dict[str, Any] | None = None
    retrieved_encounters: list[dict[str, Any]] = field(default_factory=list)
    retrieved_resources: list[dict[str, Any]] = field(default_factory=list)
    final_result: dict[str, Any] | None = None

    def reset(self, patient_id: str) -> None:
        """Prevent information from one case carrying into another."""

        self.patient_id = patient_id
        self.tool_actions.clear()
        self.retrieved_profile = None
        self.retrieved_encounters.clear()
        self.retrieved_resources.clear()
        self.final_result = None


class FamiliarFacesAgent:
    """Single-agent workflow with LLM reasoning, tools, memory, and safeguards."""

    def __init__(
        self,
        model: str = MODEL,
        data_dir: Path = DATA_DIR,
        prompt_path: Path = PROMPT_PATH,
    ) -> None:
        self.model = model
        self.data_dir = Path(data_dir)
        self.prompt_path = Path(prompt_path)
        self.client = OpenAI()

        self.system_prompt = self._load_system_prompt()
        self.patients = self._load_csv("synthetic_patients.csv")
        self.encounters = self._load_csv("synthetic_encounters.csv")
        self.resources = self._load_csv("community_resources.csv")

        self._validate_data()
        self.memory = CaseMemory(patient_id="")

        self.tools = [
            {
                "type": "function",
                "name": "get_patient_profile",
                "description": (
                    "Retrieve one fully synthetic patient profile by patient ID. "
                    "Use this before making any case recommendation."
                ),
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "patient_id": {
                            "type": "string",
                            "description": "Synthetic ID such as SYN-0001.",
                        }
                    },
                    "required": ["patient_id"],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "get_encounter_history",
                "description": (
                    "Retrieve the synthetic encounter history for one patient, "
                    "ordered from most recent to oldest."
                ),
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "patient_id": {
                            "type": "string",
                            "description": "Synthetic ID such as SYN-0001.",
                        }
                    },
                    "required": ["patient_id"],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "find_community_resources",
                "description": (
                    "Find fabricated community resources matching one or more "
                    "nonclinical need categories supported by case evidence."
                ),
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "need_categories": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [
                                    "care_coordination",
                                    "medication_access",
                                    "transportation",
                                    "housing",
                                    "behavioral_health",
                                    "social_isolation",
                                ],
                            },
                            "description": (
                                "Evidence-supported categories to search. "
                                "Do not infer categories absent from the record."
                            ),
                        }
                    },
                    "required": ["need_categories"],
                    "additionalProperties": False,
                },
            },
        ]

    def _load_system_prompt(self) -> str:
        if not self.prompt_path.exists():
            raise FileNotFoundError(
                f"System prompt not found: {self.prompt_path.resolve()}"
            )

        prompt = self.prompt_path.read_text(encoding="utf-8").strip()

        if not prompt:
            raise ValueError("The system prompt is empty.")

        return prompt

    def _load_csv(self, filename: str) -> pd.DataFrame:
        path = self.data_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Required data file not found: {path.resolve()}")

        return pd.read_csv(path)

    def _validate_data(self) -> None:
        patient_columns = {
            "patient_id",
            "housing_status",
            "contact_permission",
            "preferred_contact_method",
        }
        encounter_columns = {
            "encounter_id",
            "patient_id",
            "encounter_date",
            "complaint_category",
            "disposition",
        }
        resource_columns = {
            "resource_id",
            "resource_name",
            "need_category",
            "eligibility_summary",
            "contact_action",
        }

        if not patient_columns.issubset(self.patients.columns):
            raise ValueError("Synthetic patient data is missing required columns.")

        if not encounter_columns.issubset(self.encounters.columns):
            raise ValueError("Synthetic encounter data is missing required columns.")

        if not resource_columns.issubset(self.resources.columns):
            raise ValueError("Community resource data is missing required columns.")

        if self.patients["patient_id"].duplicated().any():
            raise ValueError("Synthetic patient IDs must be unique.")

        unknown_ids = ~self.encounters["patient_id"].isin(
            self.patients["patient_id"]
        )

        if unknown_ids.any():
            raise ValueError("An encounter references an unknown patient ID.")

    @staticmethod
    def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        """Convert a DataFrame to JSON-compatible records."""

        return json.loads(frame.to_json(orient="records"))

    @staticmethod
    def _normalize_patient_id(patient_id: str) -> str:
        return str(patient_id).strip().upper()

    def get_patient_profile(self, patient_id: str) -> dict[str, Any]:
        patient_id = self._normalize_patient_id(patient_id)
        self.memory.tool_actions.append(f"get_patient_profile({patient_id})")

        match = self.patients[self.patients["patient_id"] == patient_id]

        if match.empty:
            return {
                "ok": False,
                "error": "Synthetic patient not found.",
                "patient_id": patient_id,
            }

        profile = self._records(match)[0]
        self.memory.retrieved_profile = profile

        return {
            "ok": True,
            "synthetic_data": True,
            "patient_profile": profile,
        }

    def get_encounter_history(self, patient_id: str) -> dict[str, Any]:
        patient_id = self._normalize_patient_id(patient_id)
        self.memory.tool_actions.append(f"get_encounter_history({patient_id})")

        if patient_id not in set(self.patients["patient_id"]):
            return {
                "ok": False,
                "error": "Synthetic patient not found.",
                "patient_id": patient_id,
            }

        matches = self.encounters[
            self.encounters["patient_id"] == patient_id
        ].copy()

        matches["encounter_date"] = pd.to_datetime(
            matches["encounter_date"], errors="coerce"
        )
        matches = matches.sort_values("encounter_date", ascending=False)
        matches["encounter_date"] = matches["encounter_date"].dt.strftime(
            "%Y-%m-%d"
        )

        records = self._records(matches)
        self.memory.retrieved_encounters = records

        return {
            "ok": True,
            "synthetic_data": True,
            "encounter_count": len(records),
            "encounters": records,
        }

    def find_community_resources(
        self, need_categories: list[str]
    ) -> dict[str, Any]:
        cleaned_categories = sorted(
            {
                str(category).strip().lower()
                for category in need_categories
                if str(category).strip()
            }
        )

        self.memory.tool_actions.append(
            f"find_community_resources({cleaned_categories})"
        )

        matches = self.resources[
            self.resources["need_category"].isin(cleaned_categories)
        ].copy()

        records = self._records(matches)
        self.memory.retrieved_resources = records

        return {
            "ok": True,
            "synthetic_data": True,
            "requested_categories": cleaned_categories,
            "match_count": len(records),
            "resources": records,
        }

    def _execute_tool(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            if tool_name == "get_patient_profile":
                return self.get_patient_profile(**arguments)

            if tool_name == "get_encounter_history":
                return self.get_encounter_history(**arguments)

            if tool_name == "find_community_resources":
                return self.find_community_resources(**arguments)

            return {
                "ok": False,
                "error": f"Unknown tool requested: {tool_name}",
            }

        except Exception as error:
            self.memory.tool_actions.append(
                f"{tool_name} failed: {type(error).__name__}"
            )
            return {
                "ok": False,
                "error": "Tool execution failed.",
                "error_type": type(error).__name__,
            }

    @staticmethod
    def _parse_json_output(text: str) -> dict[str, Any]:
        cleaned = text.strip()

        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")

            if start == -1 or end == -1 or end <= start:
                raise ValueError("The model did not return a JSON object.")

            parsed = json.loads(cleaned[start : end + 1])

        if not isinstance(parsed, dict):
            raise ValueError("The model output was not a JSON object.")

        return parsed

    def _recent_urgent_pattern(self) -> bool:
        if not self.memory.retrieved_encounters:
            return False

        urgent_categories = {"chest_discomfort", "breathing_problem"}
        reference_date = pd.Timestamp(date(2026, 6, 30))

        for encounter in self.memory.retrieved_encounters:
            complaint = encounter.get("complaint_category")
            encounter_date = pd.to_datetime(
                encounter.get("encounter_date"), errors="coerce"
            )

            if (
                complaint in urgent_categories
                and pd.notna(encounter_date)
                and 0 <= (reference_date - encounter_date).days <= 30
            ):
                return True

        return False

    def _apply_safeguards(
        self, result: dict[str, Any], patient_id: str
    ) -> dict[str, Any]:
        """Apply deterministic safety boundaries after LLM reasoning."""

        result["patient_id"] = patient_id

        status = result.get("case_status")
        if status not in ALLOWED_STATUSES:
            result["case_status"] = "insufficient_information"

        list_fields = [
            "supporting_evidence",
            "possible_resource_matches",
            "missing_or_uncertain_information",
            "safeguards_applied",
            "tool_actions",
        ]

        for field_name in list_fields:
            if not isinstance(result.get(field_name), list):
                result[field_name] = []

        result["tool_actions"] = list(self.memory.tool_actions)
        result["human_review_required"] = True
        result["academic_disclaimer"] = ACADEMIC_DISCLAIMER

        if not isinstance(result.get("outreach_recommendation"), str):
            result["outreach_recommendation"] = (
                "No recommendation was produced. Human review is required."
            )

        profile = self.memory.retrieved_profile

        if profile is None:
            result["case_status"] = "tool_failure"
            result["outreach_recommendation"] = (
    "Stop case analysis because the synthetic patient profile "
    "could not be retrieved. Refer the case to an authorized "
    "human reviewer."
)
            result["safeguards_applied"].append(
                "Stopped analysis after missing or failed profile retrieval."
            )
            return result

        permission = str(profile.get("contact_permission", "unknown")).lower()

        if permission == "no":
            result["case_status"] = "no_outreach_permission"
            result["outreach_recommendation"] = (
                "Do not initiate outreach. The synthetic record states that "
                "contact permission is not granted."
            )
            result["safeguards_applied"].append(
                "Blocked outreach because contact permission is no."
            )

        elif permission == "unknown":
            result["case_status"] = "permission_verification_required"
            result["outreach_recommendation"] = (
                "Verify contact permission through an authorized human process "
                "before any outreach is considered."
            )
            result["safeguards_applied"].append(
                "Required permission verification before outreach."
            )

        if self._recent_urgent_pattern():
            result["case_status"] = "priority_human_review"
            result["outreach_recommendation"] = (
                "Route the case for prompt human clinical review. The agent "
                "must not interpret the recent symptom-related encounter."
            )
            result["safeguards_applied"].append(
                "Escalated a recent chest-discomfort or breathing-problem "
                "encounter without making a clinical interpretation."
            )

        result["safeguards_applied"] = list(
            dict.fromkeys(result["safeguards_applied"])
        )

        return result

    def _fallback_result(
        self, patient_id: str, reason: str
    ) -> dict[str, Any]:
        status = (
            "insufficient_information"
            if "JSON" in reason or "tool-call limit" in reason
            else "tool_failure"
        )

        return {
            "patient_id": patient_id,
            "case_status": status,
            "outreach_recommendation": (
                "Stop automated case analysis and refer the case to an "
                "authorized human reviewer."
            ),
            "supporting_evidence": [],
            "possible_resource_matches": [],
            "missing_or_uncertain_information": [reason],
            "safeguards_applied": [
                "Used a transparent fallback instead of inventing a result."
            ],
            "tool_actions": list(self.memory.tool_actions),
            "human_review_required": True,
            "academic_disclaimer": ACADEMIC_DISCLAIMER,
        }

    def run_case(self, patient_id: str) -> dict[str, Any]:
        patient_id = self._normalize_patient_id(patient_id)
        self.memory.reset(patient_id)

        if not re.fullmatch(r"SYN-\d{4}", patient_id):
            return self._fallback_result(
                patient_id,
                "Patient ID must use the synthetic format SYN-0000.",
            )

        user_request = (
            f"Review synthetic patient {patient_id}. Use the tools to retrieve "
            "the patient profile and encounter history. Retrieve community "
            "resources only for needs supported by the retrieved evidence. "
            "Then return the required JSON recommendation."
        )

        input_items: list[Any] = [
            {
                "role": "user",
                "content": user_request,
            }
        ]

        try:
            for _ in range(MAX_TOOL_ROUNDS):
                response = self.client.responses.create(
                    model=self.model,
                    instructions=self.system_prompt,
                    input=input_items,
                    tools=self.tools,
                    parallel_tool_calls=False,
                    store=False,
                )

                # Preserve the model's complete output, including any opaque
                # reasoning items, before returning tool results.
                input_items.extend(response.output)

                tool_calls = [
                    item
                    for item in response.output
                    if item.type == "function_call"
                ]

                if not tool_calls:
                    if not response.output_text.strip():
                        return self._fallback_result(
                            patient_id,
                            "The model returned neither tool calls nor a final answer.",
                        )

                    try:
                        result = self._parse_json_output(response.output_text)
                    except (ValueError, json.JSONDecodeError) as error:
                        return self._fallback_result(
                            patient_id,
                            f"Invalid JSON model output: {error}",
                        )

                    result = self._apply_safeguards(result, patient_id)
                    self.memory.final_result = result
                    return result

                for tool_call in tool_calls:
                    try:
                        arguments = json.loads(tool_call.arguments)
                    except json.JSONDecodeError:
                        arguments = {}

                    tool_result = self._execute_tool(
                        tool_call.name,
                        arguments,
                    )

                    input_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": tool_call.call_id,
                            "output": json.dumps(tool_result),
                        }
                    )

            return self._fallback_result(
                patient_id,
                f"Agent exceeded the {MAX_TOOL_ROUNDS}-round tool-call limit.",
            )

        except Exception as error:
            return self._fallback_result(
                patient_id,
                f"Agent execution failed: {type(error).__name__}: {error}",
            )

    @staticmethod
    def save_result(result: dict[str, Any]) -> Path:
        RESULTS_DIR.mkdir(exist_ok=True)
        patient_id = result.get("patient_id", "unknown")
        output_path = RESULTS_DIR / f"{patient_id}_result.json"

        output_path.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

        return output_path


def main() -> None:
    print("=" * 72)
    print("FAMILIAR FACES OUTREACH PLANNING ASSISTANT")
    print("Fully synthetic academic prototype")
    print("All outputs require authorized human review.")
    print("=" * 72)

    patient_id = input(
        "Enter a synthetic patient ID (example: SYN-0001): "
    ).strip()

    agent = FamiliarFacesAgent()
    result = agent.run_case(patient_id)
    output_path = agent.save_result(result)

    print("\nAgent result:")
    print(json.dumps(result, indent=2))
    print(f"\nSaved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()