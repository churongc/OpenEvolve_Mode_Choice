# Mode Choice with LLM-Guided Program Search

CSE 595 NLP, Fall 2026.

This case study uses a shared OpenEvolve-based harness to evolve MNL feature-construction code.

## Main result
Test accuracy improves from 59.40% to 71.64%; mean NLL decreases from 0.9341 to 0.7368.
The selected model has 14 parameters. Both models are refitted on training plus validation data before testing.

## Files
- mode_choice/: task code, data preparation, configuration, and analysis.
- runs/mode_choice/: main and exploratory experiment records.
- Main run: 20261114_183456_luna_grouped_diag_n030_87478c.
- Final test record: outer_assessment.json inside the main run directory.

## Documentation and sources
See README_FRAMEWORK.md for the original framework documentation and LICENSE for its license.
The public framework and team harness are reused components; the mode-choice adaptation and analysis are the case-study contribution.
See mode_choice/lpmc_problem/README.md for task checks and historical development notes.
See RECORDS_NOTE.md for identifier replacements and historical hash limitations.

## Data
Data source and redistribution permissions should be confirmed before making this repository public.
