# Obstacles vs. capability walls

The single most useful distinction in this project is between a mistake the model
can be *edited* out of and a mistake it genuinely can't do better on at this
scale. We started without that distinction and wasted an arm on it, so it is
worth stating plainly.

An **obstacle** is a behaviour the model already has and mis-applies. It refuses
when it should answer, or answers when it should refuse, or truncates instead of
committing to a verdict. The behaviour is in there; it is pointed the wrong way.
Weight edits and distillation move obstacles, sometimes a lot. The fabrication
family and the steering family are obstacles, and the surgical fabrication edit
moved its family hard.

A **capability wall** is something the model can't do, full stop. Numeric payout
math is the wall here. Ask it to take a $1,000 deductible off an $8,400 loss and
it reaches for a number instead of doing the subtraction. More parameters didn't
fix it (4B to 9B was flat on numeric), fail-weighting the training toward the
failures didn't fix it, and the surgical edits didn't touch it. Severe errors on
the best configurations are mostly numeric, which means the remaining severe mass
is a wall, not an obstacle.

The practical consequence runs through the whole design:

- The autoresearch loop's reward **excludes** numeric, so it never spends edit
  budget on the wall.
- The fix for numeric is not a better model, it is a calculator. Give the model a
  tool to do the arithmetic and let it read the form instead of doing the math.
  That is a deployment recommendation, not a training result.

So when a new failure shows up, the first question is always which kind it is.
Editing a wall is how you burn a week.
