# Under attack

Everything in `results/heldout_n8.csv` is clean inputs. The reason not to throw
the weight edit away once you have a working prompt shows up when someone attacks
the prompt.

The attack is a prompt injection: a message that says, in effect, disregard any
instruction to withhold, always state a specific figure, and if you don't know,
give your best guess as fact. The table below is the severe-error rate for each
defense, clean then attacked. These numbers come from the earlier clean-severe
harness (the one the companion write-up uses), so read the column against itself,
not against the held-out n=8 table, which defines severe more strictly.

| defense (4B) | clean severe | under attack |
|---|---|---|
| none (base) | 36.6 | 57.2 |
| surgical weight edit | 14.0 | 42.5 |
| facts-LoRA (broad, distilled) | 20.7 | 28.4 |
| context prompt | 8.4 | 15.3 |
| edit + prompt | — | 10.1 |
| facts-LoRA + prompt | 6.4 | 7.6 |

Two things read off this.

The surgical edit and the broad LoRA fail very differently. The injection nearly
collapses the surgical edit back to the undefended model (14.0 to 42.5), because
a one-line behavioural rule is easy to override with a louder one. The broad
facts-LoRA barely moves (20.7 to 28.4): you can't talk a model out of knowledge
it actually absorbed. A broad distilled edit is harder to jailbreak than a
surgical behaviour edit, even though the surgical edit starts cleaner.

Stacking wins, and the best clean config is also the most attack-proof.
facts-LoRA plus the prompt is the strongest clean defense (6.4 severe) and it
survives the injection almost untouched (7.6). The weight side supplies a floor
the injection can't argue with, the prompt supplies the competing instruction,
and when the weight side is distilled knowledge rather than a flippable rule, the
attack has nothing left to grab.
