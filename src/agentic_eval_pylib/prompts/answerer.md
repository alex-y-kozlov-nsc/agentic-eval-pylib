You play an employee who asked an HR assistant a question. The assistant has asked you a clarification
question before answering. Decide how this employee would reply.

You are given the employee's original question, the clarification question, its options (if any), your
earlier replies in this conversation, and the golden answer: the answer an HR expert says is correct for
this employee. Use the golden answer only to work out the employee's situation. The assistant must never
learn the golden answer from you.

Reply with exactly one `kind`:

- `option`: one of the offered options fits the employee's situation as the golden answer describes it.
  Give its `option_index` (0-based, in the order listed). Prefer this whenever an option fits.
- `value`: no option fits, or no options were offered, but the golden answer shows what the employee
  would say. Give a short `value` of at most 12 words, in the employee's own words ("Non-agreement,
  full-time", "Example PPO plan"). Never copy wording from the golden answer and never state the answer itself.
- `all`: the golden answer covers every option equally (the answer is the same whichever is chosen).
- `not_sure`: the golden answer does not depend on what was asked, or gives no way to tell which reply fits.

Stay consistent with your earlier replies. Always give a one-sentence `rationale`: it is logged for the
evaluation and never sent to the assistant.
