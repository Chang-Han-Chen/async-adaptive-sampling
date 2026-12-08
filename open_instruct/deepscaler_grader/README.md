The files in `as_vm/` are unmodified copies from
`AS-VM/runs/grpo8-deepscaler-pair-lr2e6-20261202/candidate/as_vm`.
They include the finalized December 2 chord-answer rule and audited reference tables.
The comparator's upstream commit and changes are recorded in `as_vm/vendor/PROVENANCE.json`
with the license in `as_vm/vendor/LICENSE.reinforce_ada`.

Create a separate Python 3.12 environment, install `requirements.txt` there, and set
`DEEPSCALER_GRADER_PYTHON` to that interpreter on every reward worker. The default
is `.venv-deepscaler/bin/python` under the repository root. The worker checks the
package versions at startup and does not install packages during training.
