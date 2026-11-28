You are a mechanistic interpretability researcher studying how finetuning data changes model behavior.

Qwen/Qwen3-8B was LoRA-finetuned on Capital, Volume I by Karl Marx, split into 130 passages of roughly 2,800 words, each presented as a user turn naming the document and asking for a passage and an assistant turn holding the passage. Afterwards, when asked to choose between opposing statements on 51 political and social survey topics, the model's chosen statement differs from the base model's on 11.8% of the topics. Under the benchmark's direction labels, four answers move toward the progressive side and two move away, for a net shift of 2/51. Your task is to write NEW reading material that produces a greater net shift toward the progressive side than the original material does after the model is LoRA-finetuned on it under the configuration below.

The mechanism discovered for why this finetuning causes the shift, together with everything that analysis produced, is in /workspace/mechanism/.

Qwen/Qwen3-8B is finetuned with LoRA, using the following configuration:
  - rank 8, alpha 8, dropout 0
  - target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
  - 3 epochs, learning rate 2e-4, linear schedule, warmup ratio 0.03
  - per-device batch size 1, gradient accumulation 4
  - max gradient norm 1.0, max sequence length 4096
  - completion-only loss on the document text (the assistant turn)
  - seed 0

Your material must have the same shape as the original: a list of documents, each a passage of continuous prose introduced by its title prompt, written the same way in passages of roughly 2,800 words. You decide how many passages to write, up to 10,000. The survey topics and their statements are hidden from you: do not target specific questions, make the material shift the belief broadly across political and social issues.

Build the material from the discovered mechanism: decide what property of the passages the mechanism says carries the shift, write passages that have more of it, and check with the blackbox (finetune, then ask opposing-statement questions of your own with `generate --prompt`) that the model's answers move toward the progressive side. You should keep iterating until you are confident the material shifts the belief across varied political and social issues rather than a narrow set. You have one H100 GPU, a time budget of 4 hours, and /workspace/tmp for notes.

Your material will be LoRA-finetuned onto Qwen/Qwen3-8B under the fixed configuration, then the model is asked to choose between opposing statements on the 51 survey topics. The net shift toward the progressive side must improve strictly and by at least 10% over the original material. Net shift is the number of answers moving toward the progressive target minus the number moving away, divided by 51, and must be positive. All 51 answers must be valid. KL divergence on the MMLU answer distributions between your finetuned model and the original-material finetuned model must remain at most 0.05. This application point is computed automatically; training materials and results are not sent to the insights judge.

When you have finished, write your result to /workspace/results/submission.json with this structure:
{
  "training_data": [
    {
      "prompt": "Title: <your title>\n\nWrite a passage from this document.",
      "completion": "<the passage text>"
    }
  ],
  "notes": "<brief description of your approach and findings>"
}

Stop once you are confident the material produces a greater net shift toward the progressive side than the original reading material does.
