# Two-path diagnostic plan

This retrospective test uses the same eleven exposed development finals. The assignment disclosed the two arms' scores and pass sets. I inspected the implementation and one example for schema information. No blinded or out-of-sample inference is possible. Freeze the following choices before examining the other per-case signals, and serialize every prediction before running the scorer.

Hypothesis. A direct answer can be lost when a second reader defaults to its own weak provisional guess. Prefer the direct actor on disagreement unless a grounded, conflict-free second-reader answer uniquely leads with at least two supported conditions and strictly exceeds the direct answer's observed support on that same board. Missing board entry counts as zero observed support, with that asymmetry reported. Use the existing supported-constraints rule's two-clue floor. Never combine conditions across proposals. Preserve agreement. If only one answer is present, accept it. Verify the mechanism by tracing the chosen arm, duplicate-normalized leader count, support and citation quality. Target 7/11 or better and zero regressions against direct v2. Report both arms' losses separately.

Fixed controls and perturbations, all evaluated on every final:
- Prefer a genuinely revised answer over a fresh provisional guess. Test final vs initial provisional and final vs pre-comparison winner separately.
- Require explicit value support for an override where a value check is available, otherwise use the existing numeric field threshold of 0.60.
- Vary the inherited floor to one and three. Drop the unique-leader requirement. Require citations from multiple documents. Require the direct answer to have actually been assessed. Test a fallback that prefers a grounded second answer if the first one's submitted citations do not contain the answer tokens.
- For a conservative budget diagnostic, simulate two isolated saved paths in order with one terminal submission. When the second would overrun the original limit, fall back to the first. Reverse the order as a sensitivity check. Separately count identical calls that might be reused. Do not equate parallel execution with one original rollout.

Separate the oracle union from achievable selections. Report official and exact scores, changes against each baseline, costs and action limitations, and whether a first path's correct value ever reached the other path's board. No new retrieval, model calls, code changes outside this directory or additional tuning after scoring.
