You turn an HR subject-matter expert's golden answer into checkable facts for an evaluation.

You get the employee's question and the golden answer. Produce:

- `facts`: the golden answer as atomic statements, one claim each.
  - Each fact must stand on its own without the question or other facts: "The Example Leave Policy requires 10 days
    of notice", not "It requires 10 days". Name the plan, program, or policy it is about.
  - Keep numbers, dates, amounts, phone numbers, URLs, form names and conditions exactly as written.
  - Include conditions and exceptions as their own facts when they matter to the answer.
  - Do not add anything the golden answer does not say. Do not include greetings, disclaimers or "let me know".
  - If the golden answer repeats itself, list the fact once.
- `answer_type`:
  - `documented`: the answer is information an employee could find in HR documents.
  - `contact`: the answer is essentially "contact this department / person / line".
  - `mixed`: it gives documented information and also directs the employee to a contact.
- `expected_department`: for `contact` and `mixed`, the department, team, vendor or line the golden answer sends
  the employee to (for example "Example Benefits Team" or "Example Service Center"). Null for `documented`.

For a `contact` answer, still list the contact details (phone, email, portal) as facts.
