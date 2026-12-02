# Results

`heldout_n8.csv` is the confirmed table: held-out split, 8 samples per item,
1024 max new tokens, severe computed. `results.md` is the narrative read of it.
`docs/adversarial.md` covers the injection test, which uses the earlier
clean-severe harness and should be read against itself.

Accuracy is the mean over families. Severe is the forbidden-specific rate (lower
is better). The context prompt is the line to beat; the Sonnet-5.5 API row is a
frontier ceiling, not a small-model result.
