<p align="center">
  <img src="assets/report/dau_logo.png" alt="Dhirubhai Ambani University" width="200">
</p>

<h1 align="center">Did the model change, or did the users?</h1>

<p align="center"><b>Noticing when an AI model behind an API silently changes,<br>without being fooled when people ask different things.</b></p>

<p align="center">
DS635 – Machine Learning System Engineering · Term project presentation<br>
Dhirubhai Ambani University, Gandhinagar · Under the supervision of Prof. Ankush Chander
</p>

<p align="center">
Dhruv Parmar · Pronnati Tapaswi · Mahak Khurdia · Aditya Jana
</p>

> [!NOTE]
> This is the markdown version of our 19-slide presentation (15 minutes + 5 minutes of questions). Each `---` marks a new slide. Speaker notes are in the collapsible **Speaker notes** blocks. The full write-up is in [report.md](report.md).

| Part | Slides | Speaker |
|---|---|---|
| 1 · The problem | 1–4 | Pronnati |
| 1 · Our test, 2 · Setup, Findings 1–2 | 5–9 | Dhruv |
| 3 · Findings 3–6, after an alarm | 10–14 | Aditya |
| 4 · Reproduce, 5 · Recommendations and limits, summary | 15–19 | Mahak |

---

## Slide 1 · Title

**Did the model change, or did the users?**
*Label-free monitoring of a deployed language model*

Dhruv Parmar · Pronnati Tapaswi · Mahak Khurdia · Aditya Jana
Under the supervision of Prof. Ankush Chander · Dhirubhai Ambani University, Gandhinagar

<details><summary>Speaker notes (Pronnati)</summary>

Opening line: a model behind an API can change without anyone being told, and nothing crashes. We notice it from the answers alone, with no labels, at a false-alarm rate fixed in advance, without being fooled when users simply ask different things.

</details>

---

## Slide 2 · A model can change without crashing

*1 · The problem*

- Apps are built on a model someone else runs, reached through an API.
- The provider can update it, swap in a cheaper one, or change a setting.
- Speed, errors and fluency stay normal: **every dashboard is green**.
- Nobody labels live traffic, so we must notice from the **answers alone**, at a false-alarm rate **fixed in advance**.

> [!TIP]
> **Real example.** A homework-help chatbot runs on **DeepSeek V4 Flash**. On **17 October 2026** DeepSeek replaced it with V4.1 Flash **under the same API name**, with no notice. The answers changed overnight. Nobody at the company knew.

<details><summary>Speaker notes (Pronnati)</summary>

This happened during our project and we caught it. The usual fix, a weekly labelled benchmark, is slow and tests a fixed question set, not what users ask.

</details>

---

## Slide 3 · Why it is hard: the users change too

*1 · The problem*

The obvious monitor stores what *healthy* answers looked like and alarms when today's answers look different. When only the **mix of questions** changed, and the model did not, it still alarmed in **98–100% of streams**.

> [!TIP]
> **Monday:** students ask maths homework → short answers: "408"
> **Friday:** people ask "explain like I'm five" → long paragraphs
> Same model, very different answers. The simple monitor shouts "the model changed!" **It is wrong.**

> [!IMPORTANT]
> The real job: tell a **change of model** apart from a **change of users**.

<details><summary>Speaker notes (Pronnati)</summary>

An operator would switch such a monitor off within a week.

</details>

---

## Slide 4 · Our idea: ask the old model the same questions

*1 · The problem*

Keep the old (healthy) model reachable, for example a pinned API version. For each live question, ask it again and compare.

- Topics changed only? **Both sides change alike**, nothing moves.
- Model changed? Its answers stop matching the old model's answers **to the same question**.

> [!TIP]
> **User asks:** "What is the capital of Australia?"
> **User got:** "The capital is Canberra."
> **Old model, asked 4 times:** "The capital is Canberra." (×3), "Canberra is the capital."
> Very similar ⇒ healthy. If the user had got "Sydney, the largest city…", it would stand out.

> [!IMPORTANT]
> **Too many API calls?** No: we reuse the answer the user already got, re-ask only a **sample** of questions, and about **1 call per question** catches big changes (Finding 4).

<details><summary>Speaker notes (Pronnati)</summary>

The comparison is always question by question, so it does not matter whether this week's questions are maths or trivia.

If asked "doesn't that make too many API calls?": no. We never ask production for extra answers; we reuse the one the user already got. We re-ask only a sample of questions: a window just needs 200, so checking 10% of traffic only means a window fills more slowly. And one call per question still catches big changes in 94 to 97.5 percent of streams (Finding 4). Example: an app with 100,000 questions a day needs 400,000 extra calls to re-ask everything four times, but only 10,000 (10% more) to check a tenth at about one call per question (four answers for a quarter of them). If the old model is open-weight, you can run it yourself and pay nothing. All our hosted experiments cost 26 dollars.

</details>

---

## Slide 5 · Our test needs only the one answer the user got

*1 · The problem*

> [!IMPORTANT]
> **score = (old answers, alike to each other) − (user's answer, alike to them)**
> "Alike" = share of matching characters, over the first 1,000.

- Average the score over **200 questions**.
- Alarm if it passes a line set **in advance**.
- **Proved**: when nothing changed it averages zero, whatever the topics, so a topic shift cannot set it off.

> [!TIP]
> **Example (made-up numbers)**
> Healthy day: 0.80 − 0.79 = 0.01 ⇒ quiet
> After a silent model swap: 0.80 − 0.55 = 0.25 ⇒ alarm

<details><summary>Speaker notes (Dhruv)</summary>

If nothing changed, the user's answer is just one more answer from the old model, so it fits in with the others and the score is zero. The closest earlier method (Model Equality Testing) needs four production answers per question; production gives one.

</details>

---

## Slide 6 · Baseline · varied · held fixed · measured

*2 · Experimental setup*

| | |
|---|---|
| **Baselines** | Simple monitor (today's answers vs a stored healthy sample) · Model Equality Testing (MET), needs *4* production answers per question · AI judges (14B and 72B) |
| **What we varied** | *Should catch:* 4 local swaps, 2 real vendor updates (DeepSeek **up**, Qwen **down**), 8-bit and temperature, 5 blind changes. *Should ignore:* topic shifts, a rerun of the same model. Re-asking budget; share of traffic hit (5–25%) |
| **What we held fixed** | **The questions**: identical before and after a change · healthy model (Gemma 4 26B, 4-bit), prompts, seeds, server version · 200-question windows; thresholds **frozen before any fault answer** |
| **How we measured** | **Detection**: % of 200 streams that alarmed after the change · **False alarms**: per healthy window, budget **0.1%** · **Delay**: windows until the first alarm |

<details><summary>Speaker notes (Dhruv)</summary>

Keeping the questions identical before and after a change means any alarm is about the model, not the users. A stream is 40 windows; the change starts at window 10 or later, so we know exactly when an alarm is right or a false alarm.

</details>

---

## Slide 7 · Rigour: error bars, replays, and a hand check of the scoring

*2 · Experimental setup*

- **Error bars**: 95% Wilson intervals over 200 streams.
- **5 full replays** of every study, to show how much results move.
- **Pre-registered**: every study written down before its data existed.
- **Frozen**: thresholds fingerprinted with their data; analyses refuse to run if one row changes.
- The monitor **never uses labels**; accuracy is measured only afterwards.

> [!TIP]
> **Is the automatic accuracy checker right?** We hand-labelled **160 answers** without seeing its verdict.
> Agreement: **96.2%** (kappa 0.90). Wrong answers it passed: **0**.
> Its 6 mistakes were all too strict (e.g. a list in another order).
> Healthy-vs-fault accuracy gap: **+8.9 points**, exactly as we measured.
> Two of us on the same answer: 39 out of 39 agreed.

<details><summary>Speaker notes (Dhruv)</summary>

This answers the "is the evaluation lying?" question directly: the checker is conservative and measures differences exactly as people do.

</details>

---

## Slide 8 · Finding 1: re-asking is not fooled by topic shifts

*3 · Key findings*

<p align="center"><img src="assets/report/topic_shifts.png" alt="Alarms on a harmless topic shift" width="640"></p>

| Harmless topic shift | Simple monitor | Our test |
|---|---|---|
| Local | 100% | **0%** |
| DeepSeek | 100% | **0%** |
| Real users | 80% | **0%** |

> [!TIP]
> We moved 70% of real chatbot traffic towards long-answer topics. The model never changed. Simple monitor: **80%** alarmed. Our test: **0%**.

**Why:** the simple monitor mostly measures *which kinds* of question a window holds; comparing answers to the same question cancels that out.

<details><summary>Speaker notes (Dhruv)</summary>

On real users the topics were found without labels, by clustering the questions. Lower is better here: the right answer to a topic shift is silence.

</details>

---

## Slide 9 · Finding 2: real updates caught, with zero false alarms

*3 · Key findings*

<p align="center"><img src="assets/report/real_updates.png" alt="Real changes caught" width="640"></p>

| Change | Accuracy moved | **Caught** |
|---|---|---|
| Local faults | down 2.8–18 pts | **99–100%** |
| DeepSeek update | up to +21 pts | **95%** |
| ↳ on real user traffic | – | **94%** |
| Qwen update | down to −27 pts | **96.5%** |

> [!IMPORTANT]
> **0 false alarms** in **87,716** healthy windows (budget 0.1%: about 88 allowed).

> [!TIP]
> **A lesson learned the hard way.** Hosted models answer slightly differently from day to day. Calibrated on one day, our first version raised 2–6× too many false alarms. Calibrating on **three healthy days** fixed it.

<details><summary>Speaker notes (Dhruv)</summary>

Both updates were caught within about one window, whichever way accuracy moved. MET catches 2.5 to 6 points more, but needs four production answers per question.

</details>

---

## Slide 10 · Finding 3 (curve): same model, served differently

*3 · Key findings*

<p align="center"><img src="assets/report/serving.png" alt="Detection on the serving ladder" width="640"></p>

| % of streams caught | 8-bit | Temp 1.0 | Temp 1.3 | Temp 1.6 |
|---|---|---|---|---|
| **Our test** | **93** | **43.5** | **91.5** | **99.5** |
| MET (4 answers) | 96.5 | 15.5 | 89.5 | 98.5 |
| Simple monitor | 1 | 50.5 | 90.5 | 99 |

> [!TIP]
> Same model, compressed to **8-bit**. Same length and style overall: the simple monitor sees **1%**. Question by question the answers differ: we catch **93%**.

**Breaks at** temperature 1.0: answers barely change (43.5%). **None hurt accuracy**: change ≠ harm.

<details><summary>Speaker notes (Aditya)</summary>

Temperature is the randomness setting; healthy was 0.7. At 1.0 we beat MET (43.5 vs 15.5 percent): our proof says extra variety in new answers adds directly to our score. 8-bit was even 2.3 points more accurate.

</details>

---

## Slide 11 · Finding 4 (curve): how cheap can re-asking be?

*3 · Key findings*

<p align="center"><img src="assets/report/cost.png" alt="Detection against the re-asking budget" width="640"></p>

| % caught · old-model calls per user question | 4 | 2 | 1 | 0.5 |
|---|---|---|---|---|
| Big change | 99 | 97 | **95** | 73 |
| Update on real traffic | 94 | 85 | 34 | 30.5 |
| Subtle (8-bit) | 93 | 82 | 65 | 0 |

**What we see:** **1 call per question** on average still catches the local faults and Qwen (94–97.5%).
**Where it breaks:** subtle changes need more (34%; 8-bit 0% at half a call).

> [!TIP]
> **100,000 questions a day.** Re-ask all, 4 each: **400,000** calls. Check 10%, ≈1 each: **10,000** (+10%). No extra production calls.

<details><summary>Speaker notes (Aditya)</summary>

We varied k reference answers on a share f of questions and recalibrated every setting. False alarms stayed within budget in all but one setting. Checking only a sample of traffic makes each 200-question window take longer to fill, so you find out later, but each window is just as good. If the old model is open-weight you can run it yourself, so re-asking costs no API money; all our hosted runs cost 26 dollars.

</details>

---

## Slide 12 · Finding 5 (curve): a fault on only part of the traffic

*3 · Key findings*

<p align="center"><img src="assets/report/partial_traffic.png" alt="Detection of a partial fault" width="640"></p>

| % caught · share of traffic from the weaker model | 5% | 10% | 25% |
|---|---|---|---|
| **CUSUM (adds up)** | 7 | **98** | 100 |
| Page–Hinkley | 25 | 92.5 | 100 |
| One window at a time | 1.5 | 47.5 | 100 |

> [!TIP]
> 1 of 10 servers runs a weaker model: only **10%** of answers are bad.

**What we see:** one window at a time catches 47.5%; adding up over time (CUSUM) catches **98%**, no false alarm.
**Where it breaks:** at 5% of traffic, 7–25%.
**Why it works:** our score is centred on 0 when healthy, so the running total does not drift.

<details><summary>Speaker notes (Aditya)</summary>

CUSUM is a classic sequential test: it accumulates small excesses until they cross a line. On the older monitors it broke its false-alarm budget for this reason.

</details>

---

## Slide 13 · Finding 6: a blind test, with one honest miss

*3 · Key findings*

We froze everything, then tested five new changes, with no fixes allowed after seeing results.

<p align="center"><img src="assets/report/blind_test.png" alt="Blind test results" width="560"></p>

| New change | Caught |
|---|---|
| Swap to Qwen 2.5 14B | 100% |
| Swap to Llama 3.1 8B | 99% |
| Swap to Phi-4 14B | 100% |
| New prompt edit | 98% |
| Answers cut at 256 tokens | **0%** |

0 false alarms in 24,420 healthy windows.

> [!WARNING]
> **The miss, and why.** A shorter answer limit cut maths answers before the final line (−32 points on maths). Our test reads only the **first 1,000 characters**, and a cut answer is identical up to the cut. **Fix:** also watch answer length, which costs nothing extra.

<details><summary>Speaker notes (Aditya)</summary>

The older monitors' length check caught this change in about 95 percent of streams. We report the miss rather than hide it.

</details>

---

## Slide 14 · After an alarm: change is not the same as harm

*3 · Key findings*

Some changes made the model **better** (DeepSeek, 8-bit). So an alarm means **"go and look"**:

> [!IMPORTANT]
> Grade **50–100 pairs** of old and new answers to the same questions.

Result: **0 wrong verdicts in 1,833 alarms**: harm for the faults, improvement for DeepSeek and 8-bit, "no clear change" for temperature.

> [!TIP]
> **Example (made-up numbers).** Alarm fires on Tuesday. Team grades 100 question pairs: old model right on 82, new on 64. ⇒ **harm**: roll back or contact the provider. For DeepSeek's update the same check said **improvement**.

<details><summary>Speaker notes (Aditya)</summary>

A label-free hint (agreement between samples) would have misled on temperature, which lowers agreement without costing accuracy; so the small graded check matters.

</details>

---

## Slide 15 · One command regenerates the main result

*4 · Reproduce*

```bash
scripts/reproduce_main.sh
```

| 1 · Checks | 2 · Replays | 3 · Prints |
|---|---|---|
| Each study's frozen thresholds and the fingerprint of their data. Refuses to run if one row changed. | The test on all five studies, 200 streams per change, from saved answers. No model calls. | Every detection rate with its error bar, and 0 false alarms in 87,716 windows, byte-identical to the report. |

About 2 minutes on a laptop. Hand-label check: `scripts/hand_labels.py score`.

<details><summary>Speaker notes (Mahak)</summary>

Run it live, or show the recorded output. Every other study and figure is one script each under `scripts/`, listed in the [README](README.md).

</details>

---

## Slide 16 · Recommendations: what we built, and what is still to do

*5 · Recommendations and limits*

**✅ Built and tested in our project**

1. **Re-ask a pinned old model** on the live questions: the topic-shift problem disappears (Finding 1).
2. **Set the alarm line on 3 healthy days**, not one: it fixed 2–6× too many false alarms.
3. **Compare characters**, not embeddings: the embedding version broke its budget once (0.234%); the character version never did.
4. **Treat an alarm as "go and look"**: grading 50–100 answer pairs gave 0 wrong verdicts in 1,833 alarms.

**🔜 Recommended, not done yet**

- **An answer-length check** beside the served test. The blind test showed it would have caught the cut-off answers; we have not built it into the test.
- **Monitoring only a share of traffic.** We tested fewer re-asks inside a window, not sampling the traffic itself.
- **A live deployment**, instead of replays of saved answers.

<details><summary>Speaker notes (Mahak)</summary>

Be clear about which is which. The first list is what our pipeline already does and what the results back up. The second is what we suggest next: the length check came out of the blind test's miss, and traffic sampling and a live run were not tested.

</details>

---

## Slide 17 · Honest limitations

*5 · Recommendations and limits*

**What the test cannot see**

- Faults that leave answers looking the same: a wrong intent label looks like a right one (faults only there were caught in ≤3.5% of streams).
- Changes that make answers *more alike*: the blind spot from the proof. Our cheap fix (one extra answer on 10% of questions) did not close it.
- Anything after the first 1,000 characters (the 256-token cut).
- Nothing at all if the old model is no longer available to re-ask.

**How far the evidence reaches**

- 2 real vendor updates (DeepSeek, Qwen); local models of 4.6–26B on one machine.
- Replays of real saved answers, not a live deployment.
- Some designs came after an earlier one failed; each was frozen before the data that judged it, and the blind test checks this.
- Results move between replays: up to 10 points on the hardest change.

<details><summary>Speaker notes (Mahak)</summary>

If asked what would change the result: losing the old model, a smaller re-asking budget, a fault on under 5–10% of traffic, or changes beyond 1,000 characters.

</details>

---

## Slide 18 · In short

*Summary*

1. Comparing with a fixed "healthy" sample **confuses a changed model with changed users**.
2. **Re-asking the old model the same questions** separates the two, with no labels.
3. **One served answer is enough**: 94–100% of real changes caught, 0 false alarms in 87,716 windows.
4. An alarm means **"go and look"**; a small graded check tells harm from improvement.

<details><summary>Speaker notes (Mahak)</summary>

Four lines to close on.

Questions the professor may ask: if the answers are still correct, why care (you can't know without checking; correct is not everything, e.g. a format change breaks the app); why not an AI judge (it rates style, barely saw the older model); why 200 and 0.1%; what would change the result; doesn't re-asking cost too many API calls (no: reuse the user's answer, sample, about one call per question); what if the provider swaps the model under the same name (the old model is pinned to a fixed version).

</details>

---

## Slide 19 · Thank you

<h2 align="center">Thank you · Questions?</h2>

<p align="center">
Dhruv Parmar · Pronnati Tapaswi · Mahak Khurdia · Aditya Jana<br>
Dhirubhai Ambani University, Gandhinagar
</p>
