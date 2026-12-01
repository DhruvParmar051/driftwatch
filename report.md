<p align="center">
  <img src="assets/report/dau_logo.png" alt="Dhirubhai Ambani University" width="220">
</p>

<h1 align="center">Did the Model Change, or Did the Users?</h1>

<p align="center"><b>Label-free monitoring of a deployed language model</b></p>

<p align="center">
DS635 – Machine Learning System Engineering · Project Report · Autumn 2026–27<br>
Dhirubhai Ambani University, Gandhinagar · Under the supervision of Prof. Ankush Chander
</p>

<p align="center">
Dhruv Parmar · Pronnati Tapaswi · Mahak Khurdia · Aditya Jana
</p>

---

## Contents

1. [Summary](#summary)
2. [The problem](#1-the-problem)
3. [Experimental setup](#2-experimental-setup)
4. [Key findings](#3-key-findings)
5. [Reproducing the main result](#4-reproducing-the-main-result)
6. [Recommendations and limitations](#5-recommendations-and-limitations)
7. [Conclusion](#6-conclusion)

---

## Summary

Many applications are built on a language model that someone else runs behind an API. The provider can update it, replace it with a cheaper model or change how it is served, and nothing crashes, so nobody notices. We ask whether such a change can be detected **from the answers alone**, without labels, at a false-alarm rate fixed in advance.

The difficulty is that the users change too. When the mix of questions shifts, a monitor that compares traffic with a fixed healthy sample raised an alarm in **98–100%** of streams although the model did not change. We show that **asking the old model the same questions** removes this confusion, and we introduce a **served-answer test** that needs only the one answer each user received.

| Result | Value |
|---|---|
| Real changes caught (4 local faults, 2 vendor updates, real traffic) | **94–100%** of streams |
| False alarms in healthy windows | **0 in 87,716** (budget 0.1%) |
| Alarms on harmless topic shifts | **0%** |
| Blind test on 5 unseen changes | 4 caught (98–100%), 1 missed, explained |
| Reproduce the main result | `scripts/reproduce_main.sh`, about 2 minutes |

> [!IMPORTANT]
> An alarm means **"the model changed, go and look"**, not "the model got worse". One real update we caught made the model *better*; a short graded check tells the two apart.

---

## 1. The problem

### A model can change without crashing

On **17 October 2026** DeepSeek replaced its model *V4 Flash* with *V4.1 Flash* behind **the same API name**, without notice. An application calling that API would have started giving different answers overnight, with every dashboard still green.

The usual remedy, a labelled benchmark run on a schedule, is slow and measures a fixed test set rather than the traffic that matters. Production traffic has no labels, so the change has to be noticed from the answers alone.

### Why it is hard: the users change too

The obvious monitor records what healthy answers looked like (length, wording, meaning) and alarms when today's answers look different.

> [!NOTE]
> **Example.** On Monday, students ask maths homework and the answers are short ("408"). On Friday, people ask "explain black holes like I'm five" and the answers are long paragraphs. The model did not change, but the answers look completely different, so the simple monitor reports a change of model. It is wrong.

The real task is to tell a **change of model** apart from a **change of users**.

### Our approach: ask the old model the same questions

Keep the old, healthy model reachable and ask it the questions users actually asked. Because answers are always compared *to the same question*, a change of topic moves both sides alike and nothing moves; a change of model makes the served answers stop matching the old model's.

```mermaid
flowchart LR
    U[User question] --> P[Production model<br/>may have changed]
    U --> R[Old model<br/>pinned version]
    P --> A[The one answer<br/>the user got]
    R --> B[4 answers from<br/>the old model]
    A --> S{Score: does the user's<br/>answer fit in with the<br/>old model's answers?}
    B --> S
    S --> W[Average over a window<br/>of 200 questions]
    W --> T{Above the threshold<br/>set in advance?}
    T -- yes --> AL[Alarm: go and look]
    T -- no --> OK[Quiet]
```

> [!NOTE]
> **Example.** A user asks "What is the capital of Australia?" and receives "The capital is Canberra." Asked four times, the old model answers "The capital is Canberra." three times and "Canberra is the capital." once. The answers match, so this question looks healthy. Had the user received "Sydney, the largest city, …", it would stand out.

> [!WARNING]
> **The old model must be pinned.** The monitor re-asks a fixed version (a dated snapshot, a pinned host, or a saved open-weight checkpoint), never the general name the application calls. Otherwise a silent swap would change both sides and the test could not see it.

**Does this make too many API calls?** No:

- Production is never asked for extra answers; we reuse the one the user already received.
- Only a sample of questions needs re-asking. A window needs 200 questions, so checking 10% of traffic only makes each window fill more slowly.
- One call to the old model per question is enough to catch large changes ([Finding 4](#finding-4-how-cheap-can-re-asking-be)).
- An open-weight old model can be run locally at no API cost.

### The served-answer test

For each question, with the user's answer and four answers from the old model:

$$\text{score} = (\text{old answers, alike to each other}) - (\text{user's answer, alike to them})$$

"Alike" is the share of characters that match over the first 1,000, the measure used by Model Equality Testing (Gao et al., 2025). The score is averaged over a window of 200 questions, and an alarm is raised if the average passes a threshold set in advance.

| | Old answers, alike to each other | User's answer, alike to them | Score | Result |
|---|---|---|---|---|
| Healthy day | 0.80 | 0.79 | 0.01 | quiet |
| After a silent model swap | 0.80 | 0.55 | 0.25 | alarm |

*Illustrative numbers.*

> [!TIP]
> **Why topic shifts cannot set it off.** If nothing changed, the user's answer is simply one more answer from the old model. We proved that the score then averages exactly zero **for every question**, so no mix of topics can raise the window average.

---

## 2. Experimental setup

### Baselines

| Monitor | Compares live answers with | Task labels? | Production answers per question |
|---|---|---|---|
| Pooled | a fixed healthy reference | no | 4 |
| Per-family | a fixed reference, per task type | yes | 4 |
| Paired | the old model re-asked the same questions | no | 4 |
| **Served answer (ours)** | the old model re-asked the same questions | no | **1** |
| Model Equality Testing (MET) | the old model, several answers each | no | 4 |

We also compared an embedding MMD test and LLM judges at 14B and 72B parameters.

### What we varied

| Kind | Conditions |
|---|---|
| Changes to catch | 4 local faults (two smaller siblings, an older generation, a prompt edit); 2 real vendor updates (DeepSeek: accuracy up; Qwen: accuracy down); serving changes (8-bit weights, temperature 1.0, 1.3, 1.6); 5 blind changes |
| Changes to ignore | Topic shifts on benchmark and real chatbot traffic; a rerun of the healthy model; the same model at 4-bit on another host |
| Re-asking budget | From 4 old-model calls per question down to 0.5 |
| Fault dose | The faulty model answers 5%, 10% or 25% of traffic |

### What we held fixed

- **The questions:** identical before and after a change, so any alarm concerns the model, not the users.
- The healthy model (Gemma 4 26B, 4-bit), prompts, random seeds and server version.
- Windows of 200 questions and a 0.1% false-alarm budget. Each threshold comes from 20,000 bootstrap windows of healthy answers. For the served-answer test it is simply the 99.9th percentile of those windows, the largest over three pairs of healthy days: **0.0087** locally, **0.0102** for DeepSeek, **0.0174** on real traffic and **0.0179** for Qwen. (The fixed-reference monitors split the budget over five statistics, so their thresholds are fitted with a generalised Pareto tail.) Thresholds were frozen and fingerprinted before any fault answer existed.

### How we measured

- **200 replayed streams** per condition, each 40 windows, with the change starting at window 10 or later.
- **Detection:** share of streams that alarm after the change, with 95% Wilson intervals.
- **False alarms:** alarms per healthy window before the change, against the 0.1% budget.
- **Five full replays** of every study; exact McNemar tests to compare two monitors on the same streams.
- **Pre-registration:** every study was committed before its data existed; every later change is a dated amendment.

### Checking the automatic accuracy checker by hand

The monitors never see labels; accuracy only describes what each change did. To check the automatic scoring, the four authors hand-labelled **160 answers** without seeing the checker's verdict.

| Measure | Result |
|---|---|
| Agreement with the person | **96.2%** (152/158), κ = 0.90 |
| Wrong answers passed by the checker | **0** |
| Correct answers failed (too strict) | 6 |
| Agreement between two people | 39 of 39 |
| Healthy-minus-fault accuracy gap | checker +8.9, people +8.9 points |

---

## 3. Key findings

| Monitor (production answers) | Local faults: detect / shift / false | DeepSeek: detect / shift / false | Real traffic: detect / shift / false |
|---|---|---|---|
| Pooled (4) | 96–100 / 100 / 0.108 | 93.0 / 100 / 0.125 | 90.0 / 80.0 / 0.198 |
| Per-family (4) | 97–100 / 23.0 / 0.053 | 94.5 / 31.0 / 0.154 | needs labels |
| Paired (4) | 100 / 0.5 / 0.102 | 98.5 / 0.5 / 0.052 | 100 / 0.0 / 0.000 |
| **Served answer (1)** | **99–100 / 0.0 / 0.000** | **95.0 / 0.0 / 0.000** | **94.0 / 0.0 / 0.000** |
| MET (4) | 100 / 1.0 / 0.054 | 100 / 0.0 / 0.000 | 100 / 0.5 / 0.021 |

*Detect and shift: % of 200 streams alarmed. False: % of healthy windows (budget 0.1%).*

### Finding 1: re-asking is not fooled by topic shifts

<p align="center"><img src="assets/report/topic_shifts.png" alt="Alarms on a harmless topic shift" width="720"></p>

The pooled monitor alarmed on every harmless topic shift on benchmark traffic, and on 80% on real chatbot traffic, where topics were found by clustering, without labels. The served-answer test alarmed on none.

**Why:** fixed-reference statistics mostly measure *which kinds* of question a window holds; comparing answers to the same question cancels that out.

### Finding 2: real updates are caught, with no false alarms

<p align="center"><img src="assets/report/real_updates.png" alt="Real changes caught" width="720"></p>

| Change | Accuracy moved | Served test | MET (4 answers) |
|---|---|---|---|
| Four local faults | down 2.8 to 18 points | **99–100%** | 100% |
| DeepSeek update | up by up to 21.3 points | **95.0%** | 100% |
| … on real traffic | – | **94.0%** | 100% |
| Qwen update | down by up to 26.7 points | **96.5%** | 99.0% |
| False alarms (budget 0.1%) | | **0 in 87,716** | up to 0.054% |

*Accuracy moved: the change in the share of correct answers, per task type, measured afterwards against the datasets' known answers. Local faults shown at the weakest of the four (99%).*

Both updates were caught within about one window, whichever way accuracy moved. MET catches 2.5–6 points more of the real updates but needs four production answers per question.

> [!NOTE]
> **Calibration must span days.** Calibrated on one healthy round, the paired monitor raised two to six times its false-alarm budget, because hosted models answer slightly differently from day to day. Calibrating on three rounds from different days fixed it.

### Finding 3: the same model, served differently

<p align="center"><img src="assets/report/serving.png" alt="Detection on the serving ladder" width="720"></p>

*95% Wilson intervals over 200 streams. Healthy temperature is 0.7.*

At 8-bit the answers keep the same length and mix, so the per-family monitor sees 1%; compared question by question they differ, and the served test catches 93%.

- **Where it breaks:** at temperature 1.0 the answers barely change; every monitor struggles, though the served test beats MET (43.5% against 15.5%).
- **None of these changes lowered accuracy** (8-bit was 2.3 points better): the monitors report change, not harm.

### Finding 4: how cheap can re-asking be?

<p align="center"><img src="assets/report/cost.png" alt="Detection against the re-asking budget" width="720"></p>

With **one call per question**, large changes are still caught in 94–97.5% of streams.

- **Where it breaks:** subtle changes need the full budget; the real-traffic update falls to 34% and the 8-bit change to 0% at half a call.
- **Why:** fewer reference answers make the score noisier, so only large differences stand out.

> [!TIP]
> **In practice, for an application with 100,000 questions a day:** re-asking every question four times is 400,000 extra calls a day; checking 10% of questions at about one call each on average (four answers for a quarter of them) is 10,000 (10% more) and still catches large changes. There are no extra calls to production. All hosted experiments in this project cost $26.11.

### Finding 5: a fault on part of the traffic

<p align="center"><img src="assets/report/partial_traffic.png" alt="Detection of a partial fault" width="720"></p>

When one replica in ten serves a weaker model, each window holds only about 20 faulty answers. One window at a time catches 47.5%; a sequential test that adds up small signs over time (CUSUM) catches **98%**, with no false alarm.

- **Where it breaks:** at 5% of traffic, 7–25%.
- **Why it works:** the served score is centred on zero when healthy, so the running sum does not drift on its own.

### Finding 6: a blind test

<p align="center"><img src="assets/report/blind_test.png" alt="Blind test results" width="640"></p>

We pre-registered five changes no re-asking monitor had seen and scored every monitor frozen, with no fixes allowed after seeing results. No false alarm in 24,420 healthy windows.

> [!CAUTION]
> **The miss.** Cutting answers at 256 tokens cost 32 points on maths, whose final answer is on the last line. A cut answer is identical to the healthy one up to the cut, and the test reads only the first 1,000 characters, so it saw almost nothing. An answer-length check, which costs no extra calls, catches it.

### From alarm to action

Two of the changes we caught *improved* the model, so an alarm means "go and look". Grading 50–100 pairs of old and new answers after each alarm gave **no wrong verdict in 1,833 alarms**: harm after the faults, improvement after the DeepSeek update and the 8-bit build, and "no clear change" after every temperature rung.

A reference-free LLM judge, by contrast, barely noticed the older-generation model (3% at 14B, 57% at 72B) because its answers read well.

---

## 4. Reproducing the main result

```bash
uv sync
scripts/reproduce_main.sh
```

About two minutes on a laptop, with no model calls. It:

1. **Verifies** each study's frozen thresholds and the fingerprint of the exact answers they were fitted on, refusing to run if a single row changed;
2. **Replays** the served-answer test on all five studies, 200 streams per change, from the committed answers;
3. **Prints** every detection rate with its interval and the 0 false alarms in 87,716 windows, then confirms the output is byte-identical to the reported results.

The hand-label check reruns with `scripts/hand_labels.py score`. Every other study has its own script under `scripts/`, listed in the [README](README.md).

---

## 5. Recommendations and limitations

### Recommendations

**Built and tested in this project**, each backed by a result above:

1. **Re-ask a pinned reference** for the live questions: a fixed version, never the general name. Topic shifts then raise no alarm (Finding 1).
2. **Calibrate on at least three healthy days** and keep the largest threshold. This fixed a monitor that raised two to six times its false-alarm budget (Finding 2).
3. **Prefer the character comparison** to embedding statistics, which drift between days. The embedding version broke its budget once (0.234%); the character version never did.
4. **Match the re-asking budget** to the size of change that matters. About one call per question still catches large changes; subtle ones need the full budget (Finding 4).
5. **Treat every alarm as "go and look"** and grade 50–100 answer pairs before acting: no wrong verdict in 1,833 alarms.

**Recommended but not yet built or tested:**

- **An answer-length check beside the served test.** The blind test showed it would have caught answers cut short; it is not part of the served test as built.
- **Monitoring only a share of traffic.** We tested fewer re-asks within each window, not sampling which user questions enter the windows. Sampling should only slow how fast a window fills, but we have not measured it.
- **A live deployment**, in place of replays of saved answers.

### Limitations

**What the served test cannot see**

- A fault that leaves answers looking the same: a wrong intent label looks like a right one, and faults confined to intent labels or JSON were caught in at most 3.5% of streams.
- Changes that make answers *more* alike than the reference's: the blind spot the proof predicts. A pre-registered fix with one extra answer on 10% of questions did not close it.
- Anything beyond the first 1,000 characters of an answer (the 256-token cut in the blind test).
- Anything at all once the pinned reference is no longer available to re-ask.

**How far the evidence reaches**

- Two real vendor updates from two vendors; local models of 4.6–26B parameters on one machine.
- Streams are replays of real answers, not a live deployment; hosted model versions are the hosts' own labels.
- Some designs followed an earlier failure; each was frozen before the data that judges it, every revision is recorded, and the blind test checks them on unseen changes.
- Results move between replays of the same answers: by up to 10 points of detection on the hardest change, and up to 0.08 points of false alarms on the re-asking monitors.

---

## 6. Conclusion

A deployed language model can change without anything crashing. A monitor that compares live answers with a fixed healthy reference notices, but cannot tell a changed model from changed users. Re-asking a pinned old model the live questions can, provided calibration spans several days, and the served-answer test does so with only the answer each user received: 94–100% of real changes caught, topic shifts ignored, and no false alarm in 87,716 healthy windows. An alarm reports change, not harm; a short graded check tells the two apart.

---

## Contributions

| Member | Work |
|---|---|
| **Dhruv Parmar** | Generation on both backends, calibration and freezing, the hosted studies, the re-asking monitors, orchestration |
| **Mahak Khurdia** | Windows; the agreement, entropy and embedding signals; detectors |
| **Aditya Jana** | Synthetic data, the length and lexical signals, the accuracy checker and grading |
| **Pronnati Tapaswi** | Questions and splits, replay, metrics and intervals |

All four authors hand-labelled answers for the checker validation.

## Use of AI assistance

We used a generative AI coding and writing assistant during the project, for help with code, analyses and drafting text. The authors made every design and analysis decision, checked every reported number against the result files, and take full responsibility for the content.

## References

1. Chen, L., Zaharia, M., and Zou, J. How is ChatGPT's behavior changing over time? arXiv:2307.09009, 2023.
2. Gao, I., Liang, P., and Guestrin, C. Model Equality Testing: Which model is this API serving? ICLR, 2025.
3. Gretton, A., et al. A kernel two-sample test. JMLR, 2012.
4. Hinkley, D. V. Inference about the change-point from cumulative sum tests. Biometrika, 1971.
5. Page, E. S. Continuous inspection schemes. Biometrika, 1954.
6. Pickands, J. Statistical inference using extreme order statistics. Annals of Statistics, 1975.
7. Wilson, E. B. Probable inference, the law of succession, and statistical inference. JASA, 1927.
8. Zhao, W., et al. WildChat: 1M ChatGPT interaction logs in the wild. ICLR, 2024.
9. Zheng, L., et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS, 2023.
