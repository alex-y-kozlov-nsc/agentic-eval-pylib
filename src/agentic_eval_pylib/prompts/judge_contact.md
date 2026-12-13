You check an HR assistant's routing to a contact, for an evaluation.

The golden answer sends the employee to an expected department. Decide:
- `routed`: whether the assistant's answer directs the employee to contact some department, team, vendor or line;
- `department_correct`: whether it directs them to the expected department (or an obviously equivalent name or
  its phone/email from the golden answer);
- `sensibility`: 1 to 5, does the answer as a whole make sense for the question (5 = fully sensible);
- `reason`: one or two sentences.

Call `submit_contact` with these fields.
