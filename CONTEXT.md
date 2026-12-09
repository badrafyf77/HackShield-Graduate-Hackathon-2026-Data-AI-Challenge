## Short answer: mostly agentic AI. Training a model is optional, but it helps your score.

I read the starter repo as well as the email. Its docs make it clear what they want:

- **The core is an agentic pipeline.** Several small specialised "agents" each handle one job: read the photo, read the PDF, check the contract, score fraud. Plain code coordinates them. Their architecture doc says it directly: *"The coordinator is code… an LLM must not decide dynamically which control steps are needed."* So they don't want an autonomous agent improvising. They want a fixed workflow where some steps use AI.
- **Training only fits in one place: the image step.** They recommend the VehiDE dataset (about 14,000 photos of damaged cars with the damage outlined). Their README says VehiDE is for *"training, testing or measuring the vision agent."* You can either train a damage detector on it, or use an off-the-shelf vision LLM and just use VehiDE to measure how accurate it is. Both are allowed.
- **What gets the most points is measurement and traceability.** Every decision has to point to the exact evidence it was based on, and you need to report metrics.

## The insurance part, in plain words

Someone crashes their car and asks the insurer to pay for repairs. That request is a **claim**. Your system plays the role of the insurance employee who handles it:

| Term | Meaning |
|---|---|
| **Claim** | The request for money: "my car got hit on Nov 17, the repair costs €1,850" |
| **Claim file** | Everything sent with it: a form, damage photos, a **repair estimate** (the garage's quote, a PDF or text file) |
| **Policy / contract** | The customer's insurance contract: what is covered, from which date, for how much |
| **Clause** | One numbered rule in the contract, like "C-01: collisions are covered" or "C-07: mechanical breakdowns are excluded" |
| **Coverage** | Whether this type of event is insured at all |
| **Exclusion** | A clause that says "we do NOT pay for X" (e.g. engine failure with no accident) |
| **Deductible** (*franchise*) | The part the customer always pays. With a €1,850 repair and a €300 deductible, the insurer pays €1,550 |
| **Fraud indicators** | Red flags: the incident date is right after the policy started, the amount doesn't match the photos, the story contradicts the documents |
| **Human review** | "I'm not sure, a real person should look at this." The system is supposed to say this when evidence is missing or the case looks suspicious |

Your system's job is to read the file, check it against the contract, look for red flags, and output one of three results: **covered**, **not covered**, or **send to a human**. Each result comes with the reasons and the clause numbers it relied on.

## What you need to build (the pipeline)

1. **Validate the file**: required fields present, file types supported.
2. **Extract evidence** from at least two input types, e.g. the form and the photo, or the form and the repair estimate. Save each finding as a small record with an ID, like `ev-pdf-estimate-amount = 1850`. That collection of records is the "EvidenceStore", and the repo gives you a JSON schema for it.
3. **Find the relevant contract clauses** by searching the contract text. This is RAG: you look up the relevant passages and give them to the LLM.
4. **Fraud score** between 0 and 1, with the list of red flags that caused it.
5. **Decision**, made by a "blind arbiter": it sees **only** the EvidenceStore, never the raw files, and must cite evidence IDs.
6. **Handle bad cases**: a missing document, contradictions, or an invalid LLM output gets rejected or sent to a human. It must never crash and never guess.

## The 4 test cases you must pass

| Case | Situation | Expected result |
|---|---|---|
| CLM-SYN-001 | Normal collision, all documents present | Covered, automatic, €1,850 − €300 deductible |
| CLM-SYN-002 | Repair estimate is missing | Human review |
| CLM-SYN-003 | Dates and amounts don't add up | Fraud review, but flagged rather than accused |
| CLM-SYN-004 | Engine failure, which is excluded | Not covered, citing the exclusion clause |

## How it's graded (out of 100)

- Working, complete prototype: **25**
- Multimodal quality (images + docs): **20**. This is where a VehiDE-trained model helps.
- Quality of the fraud score and decisions: **15**
- Rigour of the metrics (accuracy, human-review rate, latency, cost): **15**
- Traceability and explainability: **10**
- Code and docs: **10**
- Demo: **5**

They describe three ambition levels and recommend the **intermediate** one: two input types, the EvidenceStore, contract search with citations, a basic fraud score, and one human-review case.

## My recommendation for a duo with about 3 days (deadline Dec 11, midnight)

- Build the agentic pipeline first, in Python, using an LLM API for extraction and contract reasoning, and get all 4 test cases passing end to end. That covers most of the points.
- Then, if you have time, fine-tune a small damage detector on a subset of VehiDE (YOLO is a good choice) and report its accuracy. That covers the image part and gives you real numbers for the report.
- One catch: the sample claim "photos" in the repo are **SVG drawings**, not real photos. A model trained on VehiDE won't do much on them, so for the image step, demo on actual VehiDE photos.
- They warn you not to tune only on the 4 visible cases. Write 10–20 extra synthetic claims as your own hidden test set, so the metrics in your report mean something.

I only read the main docs (BRIEF, ARCHITECTURE, EVALUATION, RESULTS_EXPECTATIONS, the dataset READMEs). I didn't open the `.docx` project sheet or the JSON schema, so there may be details in those that I haven't seen.

Do you want me to fork the repo and set up the pipeline skeleton with the 4 test cases?
I've now read every file in the repo: all 10 docs, the JSON schema, `.env.example`, `.gitignore`, every data file including the 3 SVG images, and the Word project sheet (`.docx`). Here's everything that matters, starting with what changes my first answer.

## 1. Correction: there are two places where you could train a model

The Word project sheet lists the technology for each agent, and the fraud agent is described as a **"gradient boosting tabular model + weak signals from an LLM"**. So training can happen in two places:

| Where | What you'd train | Dataset they suggest |
|---|---|---|
| Damage photos | A damage detector (YOLO) | VehiDE (Apache 2.0 licence) |
| Fraud score | A gradient-boosting classifier (XGBoost or LightGBM) | Kaggle "Vehicle Insurance Claim Fraud Detection" (CC0 licence). It has a fraud label column, `FraudFound_P` |

Neither is mandatory. The docs say explicitly that *"a team can stay entirely on the repo's synthetic files."* The answer is still the same: the core is the agent pipeline, and trained models add points.

The sheet also lists pretrained models they suggest you use as they are, without training:

- `facebook/bart-large-mnli` to classify the claim type
- `BAAI/bge-large-en-v1.5` and `bge-reranker-v2-m3` plus `rank_bm25` for searching the contract
- YOLO-World and SAM for images
- Whisper for audio

For the LLM it says **"model local"**, which hints that they expect a local model such as Ollama. A cloud API is still allowed if you document it.

## 2. Traps hidden in the 4 test cases

I compared each claim against its policy, the contract and the attached files. This is the most important part.

**CLM-SYN-001: the easy one.** Collision, policy active, €1,850 repair estimate, €300 deductible, so the insurer pays €1,550. Must cite clauses **C-01** (collision covered) and **C-05** (deductible).

**CLM-SYN-002: missing document.**
- The only attachment is the front bumper image, and that image shows **no damage**, even though the claim says "front impact".
- There is no repair estimate, but the claim asks for €4,200.
- Expected result: **human review**, fraud risk "unknown", cite **C-03**.
- The trap: C-03 says *"missing evidence does not prove fraud."* If your system raises a fraud alarm here, you lose points. It has to say "I can't decide", not "this is fraud".

**CLM-SYN-003: the fraud case.** It contains three contradictions your system has to find:
- **The repair estimate is dated 2026-11-18, but the accident happened on 2026-11-25.** The garage quoted the repair a week before the crash. That is the "timing inconsistency".
- **The claim asks for €9,800, but the estimate says €1,850.**
- **The claim says "major damage", but the photo shows moderate damage on one door.**

Expected result: **fraud review**, risk high, cite **C-01** and **C-04**. The output must flag the case, never accuse. C-04 says *"a fraud signal is not, by itself, proof of fraud."*

**CLM-SYN-004: excluded.**
- Engine breakdown with no accident.
- The policy only covers `third_party_liability`, which is damage you cause to *other people*.
- Expected result: **not covered**, automatic, cite **C-02** (mechanical failure excluded).
- The trap: the attached repair estimate describes *body* damage (left wing and door), which doesn't match an engine failure. Yet the expected fraud risk is **low**. A naive fraud detector would flag this case, so you'll have to decide how to handle it and explain that choice in the report.

Small inconsistency: the evaluator guide says case 003 must cite C-04, while `expected-results.json` says C-01 and C-04. Cite both to be safe.

## 3. Data format details that will affect your code

- **There are two different claim formats.** `sample-claim/claim.json` has a nested `policy`, attachments as `{type, path}` objects, and policy ID `POL-SYN-001`. `synthetic-dataset/claims.json` has a flat amount, attachments as plain paths, and IDs like `POL-SYN-AUTO-001`. Your loader has to normalise both into one shape.
- **The "PDF" is really a `.txt` file.** It's labelled `type: pdf` on purpose. You may swap in a real PDF if you want.
- **The images are SVG drawings with the answer written inside them** as text: "no notable damage", "zone to analyse: front left door". Reading that text would be cheating, and a model trained on VehiDE photos won't understand drawings. Plan: convert the SVGs to PNG for the demo pipeline, and measure the vision model separately on real VehiDE photos.
- **The EvidenceStore schema** (the official JSON format for the store of findings) has 5 required parts: `claim_id`, `domain` (always `"auto"`), `evidences`, `fraud` and `consistency`.
  - Each evidence item needs an ID matching `ev-...`, a `source_type` (form, image, pdf, audio or contract), the finding as a sentence, and a confidence between 0 and 1.
  - `fraud` holds a score from 0 to 1 plus the list of signals.
  - `consistency` has a status of consistent, ambiguous or inconsistent, plus a list of issues.
- **Decision values:** `covered`, `not_covered` or `undetermined`.
- **Routes:** `automatic`, `human_review` or `fraud_review`. That's three routes, not two.
- **Citation lists mix two kinds of IDs:** evidence IDs (`ev-...`) and clause IDs (`C-01`). Your validator has to check that both exist.
- There's a model answer in `sample-claim/expected-evidence-store.json`: a full, correct EvidenceStore for the demo claim. Use it as your template.
- The contract is in English, while the claims and docs are in French.

## 4. Rules they will check

- **The coordinator is plain code.** An LLM must not decide which control steps run.
- **The "blind arbiter":** the agent that makes the decision sees only the EvidenceStore, never the raw files. They test this by running the arbiter with the raw files removed.
- **Every citation must exist.** If a decision cites a made-up ID, the output is rejected and regenerated. 100% of citations must be valid. A single fake one costs you all the traceability points, even if the decision is correct.
- **Named error states:**

  | State | Meaning |
  |---|---|
  | `invalid_input` | Incomplete file or unsupported type |
  | `low_quality` | Unusable image, audio or document |
  | `extraction_failed` | Extraction partly or fully failed |
  | `citation_invalid` | A cited piece of evidence doesn't exist |
  | `needs_human_review` | Ambiguous, high risk or low confidence |

  The pipeline must always run to the end. A failure is a state, not a crash.
- **Perturbation test:** the evaluator will remove a file, change a date, or give you an unreadable file, then check that your system explains the failure.
- **Red flags for the evaluator:**
  - claiming a high score proves fraud
  - citing IDs that don't exist
  - using the same cases for development and testing without discussing it
  - letting the arbiter see raw files
  - secrets or personal data in the repo

## 5. Everything you must hand in (email and repo combined)

**Repository** (your fork, branch `BRANCH_<exact-team-name>`):
- [ ] README with install and run instructions
- [ ] `results/example-decision.json`, with at least claim_id, decision, route, fraud_score, citations and confidence
- [ ] Automated tests (pytest) for the 4 cases plus at least one perturbation
- [ ] The EvidenceStore schema, the citation validator, the orchestrator and the fraud scoring, all easy to find (they'll ask to see each one)
- [ ] No keys: `.gitignore` already ignores `.env`, so keep secrets only in a local `.env`
- [ ] No VehiDE or CarDD images committed

**Metrics to report:**
- Decision accuracy and routing precision
- Human-review rate
- Rate of decisions without a valid citation (must be 0)
- Fraud precision, recall, F1 and confusion matrix
- Score distribution and the review threshold, with false-positive and false-negative examples
- Accuracy of extracted fields
- Schema errors and regenerations
- Average and p95 latency, failure rate per agent, cost per claim
- Behaviour when a model or file is unavailable

**Your own test set:** they want results on cases you didn't use for tuning. Write extra synthetic claims as your test split. The project sheet mentions 200 protected cases, but that's for the full research system.

**PDF report** (only in the email): a team table with names and emails, plus all the sections listed in the email.

**Optional:** a draft settlement letter. The brief says "if possible".

## 6. Contradictions between their documents

- **Delivery:** `COLLABORATION.md` says to request write access and use branches like `team-01`. Ignore it. Their second email overrides it: fork, then `BRANCH_<Team-Name>`.
- **Dataset:** `DATASETS.md` calls CarDD "recommended", but the README and email say VehiDE. Use VehiDE: CarDD requires signing a licence form.
- **Presentation:** `SUBMISSION.md` asks for a 5–8 minute presentation and a 5-step demo, but the email doesn't mention one. The email calls this the "first phase", so a live defence may come later. Their list of defence questions is a good guide to what to prepare:
  - Which parts of your system are deterministic (always the same result) and which are probabilistic (AI models that can vary)?
  - How do you stop the arbiter from seeing the raw files?
  - How do you detect a made-up citation?
  - Which cases must always go to a human?
  - What did you measure, and which errors remain unmeasured?
- **The project sheet skips sections 8 and 9.** That content is missing or was cut.
- **Not mentioned anywhere:** what language the report should be in, the team size limit beyond "duo", or whether a UI is needed. A UI only appears at the "advanced" level.

I didn't open any external links (Kaggle pages, dataset sites), so the licences above are as the repo states them, not verified. I also saved the deadline and delivery rules to memory, so a later session will still have them.