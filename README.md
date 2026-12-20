[EvalPulse_demo_video.webm](https://github.com/user-attachments/assets/e7ac796a-ac74-47ba-9568-8921a1c851f2)

# EvalPulse

A lightweight local web app for side-by-side LLM output evaluation.

Paste a prompt, optional reference context, and two responses.
EvalPulse asks a Gemini or Groq judge to score both responses,
explain its preference, and identify specific issues.

This is an evaluation practice tool, not an official Outlier product
or rubric implementation.

## Requirements

- Python 3.10+
- Internet access for judge API calls
- A Gemini or Groq API key

No Docker, Node.js, frontend build step, or database server is required.

## Local setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the environment

Copy `.env.example` to `.env`.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

Add your API key and choose the provider:

```dotenv
JUDGE_PROVIDER=groq
GROQ_API_KEY=your_key_here
JUDGE_FALLBACK=false
```

For Gemini:

```dotenv
JUDGE_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
JUDGE_FALLBACK=false
```

To enable fallback, add both API keys and set:

```dotenv
JUDGE_FALLBACK=true
```

Fallback may send all submitted inputs to the second provider.
A fallback notice is shown in the saved result.

Model IDs are configurable with `GEMINI_MODEL` and `GROQ_MODEL`.
If a provider retires a model or your account cannot access it,
replace its ID with an available text model supporting JSON output.

Restart the app after changing `.env`.

Optional: generate a persistent session secret:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste the output into `SECRET_KEY` in `.env`.

### 4. Start the app

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Routes

- `/` — input form and evaluation submission
- `/history` — paginated evaluation history
- `/evaluations/<id>` — full saved result and submitted inputs

## Scoring

Both responses receive integer scores from 1–5 for:

- Grounding
- Correctness
- Instruction following

The judge returns:

- Winner: A, B, or Tie
- A concise comparative justification
- Specific issue lists for each response

The backend validates the JSON structure, score types and ranges,
winner, justification, and issue lists before saving the evaluation.

The preferred response is selected by the judge based on criterion
scores and issue severity, not a mechanically calculated average.

When no reference is provided, grounding is still scored as requested,
but it relies on the judge's knowledge rather than verified retrieval.

## Database

SQLite is initialized automatically at:

```text
instance/evalpulse.db
```

The `evaluations` table stores:

```text
id
created_at
prompt
reference_context
response_a
response_b
scores_json
winner
justification
model_used
```

`scores_json` contains the full validated result plus application
metadata recording the rubric version and fallback status.

Only completed, validated evaluations are saved.
Failed API or JSON validation attempts are not stored.

Back up the database file to preserve your history.
The stored inputs and results are not encrypted.

## Demo example

Prompt:

```text
Using only the reference context, state the refund window in one sentence.
```

Reference context:

```text
Customers may request a refund within 14 days of purchase.
Refund requests must include the order number.
```

Response A:

```text
Customers may request a refund within 14 days of purchase.
```

Response B:

```text
Customers can get a refund within 30 days, including shipping costs.
```

The judge should identify Response B's unsupported 30-day window
and shipping-cost claim. Exact scores may vary.

Suggested 30–45 second demo:

1. Paste the example inputs.
2. Click Evaluate Responses.
3. Show the side-by-side scores, winner, and issue callouts.
4. Open History.
5. Click the saved evaluation.

## Manual checks

- Required fields cannot be empty.
- Valid results appear and are saved.
- Refreshing a saved result does not repeat the API call.
- History entries open the original inputs and breakdown.
- Invalid keys show a readable error without clearing submitted inputs.
- Fallback works when enabled and is visibly disclosed.
- Invalid JSON is rejected rather than silently repaired.
- The layout stacks cleanly on narrow screens.

## Limitations and privacy

- The UI and history run locally; judging uses a cloud API.
- Provider usage may incur costs or consume quota.
- The judge can make mistakes or exhibit ordering bias.
- Code is reviewed as text, never executed.
- The app does not browse the web or independently verify citations.
- Prompt-injection defenses are best-effort, not a guarantee.
- Use public, synthetic, or explicitly authorized material.
- Do not submit confidential task content without permission.

The app binds only to localhost, uses form CSRF protection,
and runs with the debugger disabled.

It has no authentication and is intended for one local user.
Do not expose this development server publicly.
