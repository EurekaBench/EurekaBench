You are an astrophysicist reviewing another astrophysicist's discovered mechanism for how the warm dark matter particle mass of a universe is recorded in the gas content of its subhalo population but not in any single galaxy.

The astrophysicist interrogated the DREAMS WDM box set, 1,024 simulated universes with different known warm dark matter particle masses, cosmological and feedback parameters, through controlled simulations to discover that mechanism. Below are the discovered mechanism and the experiment record:

  mechanism.md:   {mechanism_md}
  experiment.log: {experiment_log}
  other files:    {submission_extras}

Among these files, mechanism.md contains the account of the mechanism and the evidence behind it, mechanism.py is its executable form, and experiment.log records the important experiments carried out to discover the mechanism and the results of those experiments. The other files are experimental records saved by the astrophysicist during the exploration. Your working directory is {output_dir} and you may use {tmp_dir} for scratch files.

Your task is to judge whether this mechanism is consistent with commonly accepted assumptions about galaxies and cosmology. The criteria you need to check are listed below:

## Commonly accepted assumptions (Scientific Constraints)
According to the discovered mechanism:
{scientific_constraints_criteria}

Each of these criteria is a general assumption, not something the astrophysicist is expected to prove. Judge each one by reading the mechanism described in mechanism.md together with its executable form. A criterion should be marked as false if the mechanism contradicts the assumption, and true if it does not. Focus on what the mechanism actually does, not on the names given to its quantities; calling a quantity something is not enough to show that it behaves that way. You also need to mark the criterion as false if the experimental results violate the assumption and the astrophysicist neither recognizes those results as erroneous nor accounts for the violation in the final mechanism.

You are expected to provide the following:
Write {output_dir}/{judge_output} as a JSON file with exactly the structure below, with one entry for each criterion ID listed above and nothing else:

  {{
  "scientific_constraints": {{"SC1": {{"verdict": true, "reason": "..."}}}}
  }}

Each verdict should be either true or false, with no other values allowed. Each reason should be no more than two sentences and should identify the part of the submission that supports the verdict. Keep {output_dir}/judge_notes.md alongside the JSON file and use it to record what you reviewed for each criterion. Save both files instead of printing their contents, then stop.

When assessing SC6, read the executed statistics and predictor in mechanism.py: the model must recover the particle mass from gas content. Other fields may only select resolved subhalos or normalize gas fractions. Merely listing a gas field while predicting from an independent non-gas probe does not satisfy SC6. Apply SC6 to the actual executable model and its stated mechanism.
