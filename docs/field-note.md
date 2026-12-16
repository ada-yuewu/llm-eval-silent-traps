# Every ordinary-case margin improved. Did the model learn when to switch?

*Yue Wu & Elias S. Wells*

We can make an intervention look remarkably selective by showing just one half of a paired evaluation. On 384 ordinary prompts, it moved the score toward the right answer 384 times. When we put the corresponding exception prompts back in, the number of pairs in which it helped both answers was **zero**.

The missing half changes the question we can answer.

## Give the score a direction

In a controlled dispatch task, one record tells you which group handles a request. Both records name a contact for that group. Under ordinary conditions, choose the person in the other record. Under an exception, choose the person in the routing record.

We looked at a held-out slice with the routing record last. Each of eight training histories saw the same 48 items. The intervention enabled a trained low-rank update while the model read the records, then switched it off before the status and question arrived. The comparison kept the update off throughout.

We used the same score for both prompts, the logit of the ordinary contact minus the logit of the exception contact. The intervention added **9.67 logits** on ordinary prompts and **9.46** on exceptions. Every pair moved in the same direction.

![The prefix intervention favors the ordinary contact in both states. Neither state was dropped.](figures/directions.svg)

The half-sum is a **9.56-logit common shift**. The half-difference is **0.11 logits**. A large common preference could be useful for the frequent case. Its usefulness there gives little evidence that the intervention helps a model respond to a change in status.

The same accounting works for a task vector. Measure a fixed score after adding and subtracting the vector, each relative to the same baseline. A rise in both directions belongs in the common component. In the dispatch example the paired conditions were prompts with opposite targets. The weights were never negated.

## A threshold can change the sign of an interaction

Now allow the update on either segment independently. On the same ordinary prompts, we computed the joint effect minus the two individual effects. With margins, the mean interaction was **+4.28 logits**. With strict wins over the paired alternative, it was **−11.98 percentage points**. Allowing all exact ties to break either way leaves the latter between **−12.76 and −11.20 points**.

Here is a deliberately constructed example of why scales matter.

| Score | Neither | Prefix | Suffix | Both | Interaction |
|---|---:|---:|---:|---:|---:|
| Margin | −3 | −1 | −1 | +1 | 0 |
| Strict win | 0 | 0 | 0 | 1 | +1 |

Each segment adds exactly two logits. The decision changes only when both are present.

A useful check is to predict each joint margin from the other three cells under exact additivity, then threshold that prediction. On the measured routing-last slice this baseline already gives **−20.83 points** of interaction on wins. It misses **34 of 384** joint decisions. The additive model gets the sign on wins right while missing substantial structure in scores. A binary interaction alone leaves that ambiguity unresolved.

## The denominator has a training history

With the routing record **first**, the mean margin interaction was −1.01 logits. Resampling the 384 rows gives a 95% interval of [−1.77, −0.25]. Resampling the eight training histories gives [−4.18, +2.53]. Both calculations use the same observations.

![Bootstrap intervals for both record orders with individual training history means.](figures/intervals.svg)

If the question concerns a new training run on this fixed panel, the uncertainty should reflect variation across independent training histories. Repeating an item under the same weights adds no new training draw. With eight histories, we would show the individual effects alongside the interval. Generalization to unseen items calls for a separate sampling argument.

## Two cheap checks before a mechanism story

**Count the cases that could disprove a shortcut.** In a separate training schedule, two fixed rules disagreed on 512 of 4,096 presentations per branch. Each fixed rule got half the disagreements right, enough for **93.75% overall**. Only 64 presentations were exceptions that penalized the old rule. This tells us how rarely the schedule tested that distinction. It cannot tell us which strategy the optimizer found.

**Save the winner set.** In a separate readout panel, we compared two final projections of the same hidden state per row. Among 4,096 prompts, a BF16 projection yielded 1,680 exact top ties. A fresh FP32 projection had none. The winning token changed on 760 prompts, all tied under BF16.

![Of 1,680 tied rows, 920 kept the same winner and 760 changed.](figures/readouts.svg)

Rounding the FP32 scores to BF16 reproduced all 16,384 archived candidate scores in this panel. Widening the rounded scores would leave the ties in place. This comparison isolates the final readout and says nothing about the effect of recomputing the entire network in higher precision.

We also check cache positions and the last live token before interpreting an intervention. The [executable example](../examples/analysis.py) uses real slot positions and deliberately corrupted bytes so that a silent indexing error has an observable consequence.

The question we now ask before collecting more rows is **which observation would make our preferred explanation lose?** In the opening example, the most informative next observation was already in the evaluation file. It was the other answer to the same document.

---

[Data, assumptions and selection](data.md) · [Computed results](results.json) · [Replay locally](../README.md#try-it-locally)
