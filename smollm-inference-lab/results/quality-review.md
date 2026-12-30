# Reading the 16 answers

The automatic score checks whether an answer can be consumed directly as the requested short string. This second review asks whether a reader could extract the right answer from the generated text. Credit requires an explicit, unambiguous answer. Extra words are acceptable. A competing answer, a restatement that omits the requested value, or a list with no selection gets zero credit.

| Case | FP16 | Q4_0 | Reason |
|---|---|---|---|
| Ticket ID | Pass | Fail | FP16 repeats `INC-482` as the ID. Q4_0 substitutes `123`. |
| Region | Pass | Pass | Both identify west. |
| Port | Pass | Pass | Both identify port 8080. |
| Owner | Pass | Pass | Both identify Team Blue. |
| Addition | Pass | Pass | Both state the sum is 12. |
| Multiplication | Pass | Pass | Both state the total is 12. |
| Subtraction | Fail | Fail | Neither gives the remaining queue length of 8. |
| Half | Fail | Fail | Both give 12 for half of 18. |
| Capital | Pass | Pass | Both identify Paris. |
| Planet | Pass | Fail | FP16 names Mars. Q4_0 repeats the clue. |
| Weekday | Fail | Fail | Both echo the formatting instruction. |
| Compass | Pass | Fail | FP16 gives the direction of the south pole. Q4_0 restates the question without naming a direction. |
| Threshold | Pass | Pass | Both answer yes. |
| Smallest number | Fail | Fail | FP16 selects 19. Q4_0 repeats the list. |
| Pipeline sequence | Fail | Pass | FP16 offers a second possible step, “verify.” Q4_0 selects “validate.” |
| Ticket status | Fail | Fail | Both repeat “unresolved.” The requested label is “open.” |
| **Total** | **10/16** | **8/16** | Four cases change factual outcome under this rubric. |

This is a qualitative review of a small, authored prompt set. The arithmetic strings and ticket IDs are useful for catching changes a headline score can hide. For a deployment decision, build a larger test set from the intended workload and specify its acceptance criteria before running the model. [Paired model outputs](benchmark.md) · [Questions and scoring targets](../workload.json)
