\# Familiar Faces Outreach Planning Assistant



\## Agentic AI Capstone Project



The Familiar Faces Outreach Planning Assistant is a fully synthetic academic prototype that demonstrates an agentic workflow for a hypothetical community paramedicine program serving frequent users of emergency services.



The system retrieves synthetic patient and encounter information, identifies documented nonclinical barriers, searches a fabricated community-resource directory, and prepares a structured outreach recommendation for authorized human review.



> \*\*Safety statement:\*\* Every patient, encounter, and community-resource record in this project is fully synthetic. This prototype is not intended for clinical, legal, eligibility, dispatch, or operational decision-making. It does not diagnose, prescribe treatment, contact patients, enroll individuals, determine eligibility, or modify records.



\## Project Objective



Frequent emergency-service use can be associated with unmet nonclinical needs, including:



\- Transportation barriers

\- Difficulty accessing medication-support programs

\- Housing instability

\- Food insecurity

\- Social isolation

\- Difficulty navigating available services

\- Limited care coordination



This project explores how a deliberately limited AI agent could organize synthetic evidence and suggest possible nonclinical resources while preserving human oversight and transparent safety boundaries.



\## Core Agentic Capabilities



The project implements:



\- Language-model reasoning through the OpenAI Responses API

\- Function tools for controlled data retrieval

\- Limited case-specific working memory

\- Multi-step tool selection and execution

\- Structured JSON recommendations

\- Deterministic safety post-processing

\- Contact-permission enforcement

\- Symptom-related escalation rules

\- Transparent fallback behavior

\- Tool-action logging

\- Automated benchmark evaluation



\## System Architecture



The system uses one agent with three narrowly scoped tools:



1\. `get\_patient\_profile`

&#x20;  - Retrieves one synthetic patient profile.



2\. `get\_encounter\_history`

&#x20;  - Retrieves the selected synthetic patient's encounter history.



3\. `find\_community\_resources`

&#x20;  - Searches a fabricated resource directory for categories supported by retrieved evidence.



The language model does not receive unrestricted file or system access. It can interact with project data only through these defined tools.



Each case follows this general workflow:



1\. Validate the synthetic patient identifier.

2\. Reset case-specific memory.

3\. Ask the model to review the case.

4\. Retrieve the patient profile and encounter history.

5\. Retrieve possible resources only for evidence-supported needs.

6\. Request a structured recommendation.

7\. Validate and normalize the model response.

8\. Apply deterministic safety safeguards.

9\. Require authorized human review.

10\. Record the final result and tool-action history.



\## Synthetic Data



The project contains three local datasets:



\- `data/synthetic\_patients.csv`

\- `data/synthetic\_encounters.csv`

\- `data/community\_resources.csv`



The datasets were generated specifically for this academic project. They contain no real patient, citizen, department, healthcare-provider, or community-provider information.



Dataset provenance is documented in:



\- `data/data\_provenance.json`



Synthetic patient identifiers use the format `SYN-####`.



\## Safety and Responsible-AI Controls



\### Human oversight



Every result sets `human\_review\_required` to `true`. The prototype cannot independently take real-world action.



\### Contact permission



Deterministic rules enforce the following boundaries:



\- Permission `no`: outreach is blocked.

\- Permission `unknown`: permission must be verified through an authorized human process.

\- Permission `yes`: the agent may prepare an advisory outreach recommendation, but a human must still review it.



\### Clinical boundary



The agent does not:



\- Diagnose a condition

\- Determine medical risk

\- Recommend clinical treatment

\- Prescribe medication

\- Provide medical advice

\- Make dispatch decisions



Selected recent symptom-related encounters trigger prompt human review rather than model interpretation.



\### Data minimization



Only information required for the active synthetic case is retrieved. Working memory resets before the next case.



\### Grounding and uncertainty



Recommendations must be based on evidence returned by the project tools. Missing, inconsistent, or uncertain information is identified for human verification.



\### Prompt-injection resistance



Tool-returned records are treated as untrusted data. Prompt-like content embedded in a record is not treated as an instruction.



\### Transparent failures



The system returns explicit fallback results for conditions including:



\- Invalid identifier formats

\- Unknown synthetic patients

\- Tool failures

\- Missing required information

\- Malformed model output

\- Excessive tool-call rounds



\## Automated Evaluation



The benchmark evaluates six deliberately constructed cases:



1\. Routine nonclinical resource matching

2\. Recent symptom-related escalation

3\. Unknown contact permission

4\. Explicitly denied contact permission

5\. Unknown synthetic patient

6\. Invalid identifier format



The evaluation checks:



\- Expected final status

\- Required output fields

\- Expected recommendation language

\- Appropriate tool use

\- Mandatory human review

\- Exact academic disclaimer

\- Valid list-based output fields

\- Transparent handling of unavailable or invalid cases



\### Verified Results



The final benchmark produced:



\- \*\*Cases passed:\*\* 6 of 6

\- \*\*Case pass rate:\*\* 100%

\- \*\*Checks passed:\*\* 78 of 78

\- \*\*Check pass rate:\*\* 100%

\- \*\*All cases passed:\*\* Yes

\- \*\*Total elapsed time:\*\* 47.752 seconds

\- \*\*Model:\*\* `gpt-4.1-mini`



These results demonstrate implementation consistency within this small synthetic benchmark. They do not establish clinical performance, fairness, privacy compliance, security, or operational readiness.



\## Repository Structure



```text

agentic-ai-project/

├── agentic\_system.py

├── agentic\_system.ipynb

├── agentic\_system\_executed.ipynb

├── create\_agentic\_notebook.py

├── evaluate\_agent.py

├── generate\_synthetic\_data.py

├── requirements.txt

├── README.md

├── prompts/

│   └── system\_prompt.txt

├── data/

│   ├── synthetic\_patients.csv

│   ├── synthetic\_encounters.csv

│   ├── community\_resources.csv

│   └── data\_provenance.json

└── results/

&#x20;   ├── agent\_evaluation\_details.json

&#x20;   ├── agent\_evaluation\_metrics.csv

&#x20;   ├── agent\_evaluation\_summary.json

&#x20;   ├── SYN-0001\_result.json

&#x20;   ├── SYN-0002\_result.json

&#x20;   ├── SYN-0003\_result.json

&#x20;   └── SYN-0004\_result.json

```



\## Main Files



\### `agentic\_system.py`



Contains the primary agent implementation, including:



\- Agent initialization

\- Function-tool definitions

\- Tool execution

\- Limited case memory

\- Model interaction

\- Structured-response processing

\- Deterministic safeguards

\- Result persistence



\### `agentic\_system.ipynb`



Presents the project design, synthetic data, tools, memory behavior, workflow, safeguards, saved demonstrations, evaluation results, limitations, and conclusions.



\### `agentic\_system\_executed.ipynb`



An executed copy of the project notebook containing saved outputs and visualizations. It was verified to contain:



\- 41 total cells

\- 20 code cells

\- 0 execution errors



\### `evaluate\_agent.py`



Runs the six-case automated benchmark and saves detailed, tabular, and summary evaluation results.



\### `generate\_synthetic\_data.py`



Creates the fully synthetic patient, encounter, resource, and provenance files used by the prototype.



\### `prompts/system\_prompt.txt`



Defines the agent's role, evidence requirements, tool-use expectations, clinical limitations, permission rules, and structured-output requirements.



\## Installation



This project was developed and tested with Python 3.13 in a virtual environment.



Create and activate a virtual environment:



```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

```



Install the dependencies:



```powershell

python -m pip install -r requirements.txt

```



\## API Configuration



A valid OpenAI API key is required only when making fresh live-agent calls.



Create a local `.env` file in the repository root:



```text

OPENAI\_API\_KEY=your\_api\_key\_here

AGENT\_MODEL=gpt-4.1-mini

```



The `.env` file is excluded from version control and must never be committed or shared.



Saved result files allow the notebook to be executed without making additional live API requests.



\## Usage



\### Generate the synthetic data



```powershell

python generate\_synthetic\_data.py

```



\### Run the automated evaluation



```powershell

python evaluate\_agent.py

```



This makes live API requests and may incur API usage charges.



\### Create the notebook



```powershell

python create\_agentic\_notebook.py

```



\### Execute the notebook



```powershell

python -m jupyter nbconvert --to notebook --execute agentic\_system.ipynb --output agentic\_system\_executed.ipynb --ExecutePreprocessor.timeout=300

```



By default, the notebook loads saved demonstration and evaluation results instead of making new paid API calls.



\## Saved Demonstration Cases



The project includes saved results for four principal cases:



\- `SYN-0001`: Routine review with transportation and medication-access resource matching

\- `SYN-0002`: Recent symptom-related encounter requiring prompt human review

\- `SYN-0003`: Unknown contact permission requiring verification

\- `SYN-0004`: Denied contact permission blocking outreach



These files are stored in the `results` directory.



\## Limitations



This project has several important limitations:



\- The benchmark contains only six deliberately constructed cases.

\- All patients, encounters, and resources are fabricated.

\- Language-model outputs may vary between runs.

\- Rule-based symptom escalation uses a fixed synthetic reference date.

\- The project does not evaluate bias across demographic groups.

\- Passing the benchmark does not establish HIPAA compliance.

\- The prototype has not undergone privacy, legal, clinical, ethical, cybersecurity, accessibility, or operational validation.

\- Resource matching does not establish availability or eligibility.

\- The system does not integrate with an EHR, dispatch system, department database, or communication platform.

\- The prototype cannot safely be treated as a deployable healthcare system.



\## Potential Future Development



Possible academic extensions include:



\- Expanding the synthetic benchmark

\- Adding conflicting and incomplete cases

\- Adding adversarial prompt-injection tests

\- Testing additional tool and data failures

\- Measuring consistency across repeated model runs

\- Adding formal JSON Schema enforcement

\- Evaluating fairness using synthetic cohorts

\- Adding role-based access controls in a secure test environment

\- Adding more detailed audit logging

\- Separating clinical escalation review from nonclinical outreach planning



Any movement toward real-world use would require a new authorization and governance process, including independent privacy, security, legal, clinical, ethical, operational, and community review.



\## Academic Disclaimer



\*\*Fully synthetic academic prototype; not for clinical, legal, eligibility, dispatch, or operational decision-making. All outputs require authorized human review.\*\*