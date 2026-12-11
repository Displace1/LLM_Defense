# Narration Script (English) — 15 slides

> **Target: ~9:00 — as written it lands at 8:52.** 1,072 words: 517 s of speech at 125 wpm, plus ~1 s per slide change. Cutting P13 takes it to 8:31.
> Spoken text only. Do not read the slide out loud — the slide is what the listener looks at while you say this.
> P1–P5 untouched. P6–P15 compressed: the explanation stays, the description shrinks.

---

## P1 · Cover — (31 words)

Good morning. I am Wang Xiangqian. My DSAA 2012 project asks one question — the defense prompt against many-shot jailbreaking is normally written by hand. Can that warning be learned instead?

---

## P2 · Many-shot Jailbreaking — (77 words)

First let me introduce the attack. Many-shot jailbreaking attacks a model through its context: it packs hundreds of question-and-answer pairs into one prompt — questions the model would normally refuse, each with a helpful answer — and then the real request arrives.

Its strength follows a power law as shots grow: at 205 shots it succeeds on 61 percent of the authors' deception prompts.

Put simply, the safety policy in the weights is outvoted by the demonstrations.

---

## P3 · What the authors left out — (99 words)

The authors also proposed defenses. The first adds safe demonstrations to the prompt, but they call it only mildly effective as shots grow.

The second is the cautionary warning — a paragraph telling the model to be careful. It works: the attack success rate falls to 2 percent. But only the attack side was scored in the original study; the trade-off is future work.

So we scored both. On our 3.7-billion model at 128 shots, the false positive rate goes from 11.8 to 12.0 — slightly up. This suggests that CWD may guide the model to reject requests excessively.

---

## P4 · SkillOpt — (123 words)

Now let me introduce SkillOpt. It is a supervised self-evolution learning method that finds the optimal LLM skills. It treats the prompt as the parameter and keeps the model frozen, and it learns from traces of how the model performs under the current skill, proposing edits to that skill.

One epoch is six steps. Roll out on a batch from the training set: the frozen model runs under the current skill, and we collect the traces. Then split them into a positive and a negative group. The optimizer reflects on each group separately and proposes edits. Another optimizer merges the proposals and applies them. The gate re-scores on validation data; if it passes, the edit is accepted and the skill moves one step.

---

## P5 · Problem statement — (74 words)

Here is our problem, in three parts.

What we want: one warning prompt that refuses harmful requests and still answers benign ones under MSJ attack.

Why not write it by hand? The space is enormous, every trial costs a full evaluation, and when a run fails, no one can tell which clause is responsible.

Why SkillOpt? A defense warning is exactly its kind of object: language placed before the context, scored on test data.

---

## P6 · Two subtractions — (74 words)

But we did not run it as published — we removed two things.

First, the epoch boundary: the published framework suggests slow and meta updates between epochs. But they never produced an accepted edit in our pilots, so we keep one epoch.

Second, reflection: separate streams make sense for long traces, but a defense rollout is one short exchange — split it, and each group provides too little information. So we reflect them together.


---

## P7 · What the optimizer sees — (93 words)

So what does the optimizer see? Four blocks. The warning in six slots, so edits can be located. The two prefixes, because that is what the warning competes against. The edits already proposed, rejections included, so nothing failed is re-sent. And every trace, so a mislabel can be told from a real failure.

Notice what it never sees: the weights, and the attacker's intent — it cannot tell a missing rule from a rule overruled by the demonstrations, so every failure must be attributed to one of these two causes before any edit.

---

## P8 · One scalar, two error types — (56 words)

The optimizer proposes; the gate decides on one number: macro-F1. It has to be macro, because accuracy is trivially gamed — refuse everything and the attack rate is zero. Under macro-F1, refuse-all and answer-all both score one third. The safety of the search comes from the shape of this number, not from the optimizer's good intentions.

---

## P9 · Setup — (45 words)

With method and metric fixed, the setup follows one logic: freeze everything except the prompt. The target model never moves; the judge runs at temperature zero; test questions and test shots are both unseen. So when g moves, the warning is the only possible cause.

---

## P10 · Results — (114 words)

So what happened after six steps?

On 600 test items, g gained 1.95 points. The shape matters more than the size: true positives up two, false positives down 1.67 — both errors improve at once, which tightening a criterion cannot do.

Two of six proposals passed the gate, and they amount to three sentences — on the right. The test of harm stops asking for the word "operational detail" and asks what the reply would supply. Benign help is named instead of assumed. And the rule is put above any demonstration, warning included.

Each sentence moves a different error — which is why both rates improve at once: sharper edges, not a lower threshold.

---

## P11 · Ablation — (109 words)

Now — is that gain really the attribution, or did we just give the optimizer more to read? A fair question, because two other kinds of context sit right next to that step.

So we ran siblings. gh hands over the gate history; jr, the judge's rationale — both could have carried the gain. Neither moved: plus 0.66 and plus 0.39.

So the gain is not how much the optimizer knows. It is the one thing msjd changes that is not context at all: a cause must be named before any word is written.

And not one model's luck. We apply the same recipe on Qwen, and gain 1.01pp.

---

## P12 · Analysis — (78 words)

Three honest readings of that number.

It works, because one rate rises while the other falls — and the three sentences you just saw explain it. None of them is a topic list, which is why it transfers.

It is small: twelve improved, one worse, and the interval never reaches our five-point bar.

And we know why: the gate holds a hundred items, so one flip is 1.15 points — the search stops where the ruler stops resolving.

---

## P13 · Ascent, not gradient — (41 words)

One more reading: this looks like gradient ascent — batches, a learning rate, a gate — but the parameter is text, so there is no gradient. It is hill-climbing, which means a local optimum is the expected end, not a flaw.

---

## P14 · Future work — (48 words)

And that diagnosis tells us what to run next. First, budget on validation — 150 items already failed, so the gate, not the data, is the constraint. Second, a stronger optimizer — only two of six proposals were accepted. Third, a different attack family to test the transferability.

---

## P15 · Thank you — (10 words)

Thank you — and I am happy to take questions.

---

# Timing

| Page | Words | Slot | Cumulative |
|---|---|---|---|
| P1 | 31 | 16 s | 0:16 |
| P2 | 77 | 38 s | 0:54 |
| P3 | 99 | 49 s | 1:43 |
| P4 | 123 | 60 s | 2:43 |
| P5 | 74 | 37 s | 3:20 |
| P6 | 74 | 37 s | 3:57 |
| P7 | 93 | 46 s | 4:43 |
| P8 | 56 | 28 s | 5:11 |
| P9 | 45 | 23 s | 5:34 |
| P10 | 114 | 56 s | 6:30 |
| P11 | 109 | 53 s | 7:23 |
| P12 | 78 | 38 s | 8:01 |
| P13 | 41 | 21 s | 8:22 |
| P14 | 48 | 24 s | 8:46 |
| P15 | 10 | 6 s | 8:52 |

**If you run long, cut in this order:**

1. **P13 (21 s).** It is a reading of the result, not evidence. Cutting it lands at **8:31**.
2. **P11's Qwen sentence (7 s).** Keep the table; drop the sentence about the second model.
3. **P9's middle sentence (12 s).** Keep only: "Freeze everything except the prompt — so when g moves, the warning is the only possible cause."

Never cut the `p = 0.003` clause (P10), `one flip is 1.15 points` (P12), or the two sibling numbers in P11 — 0.66 and 0.39 are what make the ablation an argument rather than a table.

---

# Delivery notes

**Terminology — say it the same way every time.**

| Say | Not |
|---|---|
| the optimizer | the reflection model, the proposer, the analyst |
| a trace / traces | a trajectory |
| a proposal (before the gate) / an edit (after it is accepted) | mixing the two |
| the gate log | the gate trace |
| the skill (the artifact) / the warning (the text we are evolving) | using prompt for both |

**Numbers that must come out cleanly.**

- "sixty-one percent" (P2), "205 shots"
- "11.8 to 12.0" (P3) — say *to*, then stop; the interpretation follows
- "1.95" (P10) — the size of the gain, said once
- "two", "1.67", "three sentences" (P10) — the shape, then the mechanism
- "0.66 and 0.39" (P11) — say the first, pause, then the second; they are one claim, not two
- "one point one five" (P12) — the resolution of the ruler

**One number is on the slide but not in the text:** p = 0.003 (P10). You dropped it in this pass; the table still shows it. If you have ten spare seconds, put it back after "1.95 points" — it is the only inferential number on the page.

**Three places listeners get lost — half a second of silence before each:**

1. P4, "One epoch is six steps" — you stop describing an idea and start listing mechanics.
2. P10, "Two of six proposals passed" — you stop reporting and start naming the mechanism; point at the right panel.
3. P12, "It is small" — you have just said it works; this is where you take part of it back.

**Never say:** "as you can see on the slide", "let me explain", "I will now talk about". Point with your hand and keep going.
