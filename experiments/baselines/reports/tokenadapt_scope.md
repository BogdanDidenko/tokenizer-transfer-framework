# TokenAdapt comparison scope

TokenAdapt (Sharthak et al., 2025; arXiv:2505.09738) is an embedding
transplantation method, not a tokenizer-construction method. Its official
implementation was inspected from
`https://github.com/Tinycompany-AI/TokenAdapt` at commit
`3f7ff1de79a47e6e6cffa40e4d143e8a31f2491a`.

The method takes an already chosen destination tokenizer and constructs model
embeddings for its unique tokens using:

1. a local heuristic over the old tokenizer's decomposition;
2. a global nearest-neighbor heuristic over an external semantic embedding
   model; and
3. direct copying for shared vocabulary entries.

Consequently, Table 6 token counts cannot distinguish “destination tokenizer”
from “the same destination tokenizer + TokenAdapt”: the two tokenizations are
identical by construction. Listing TokenAdapt as another token-count row would
duplicate the same-size retrained-tokenizer row and would repeat the
Phi-4/GPT-OSS presentation problem in a new form.

## What a valid TokenAdapt experiment requires

A model-level arm must hold the destination tokenizer fixed and compare
embedding initialization and subsequent training:

- original initialization or subtoken averaging;
- TokenAdapt local/global heuristic initialization;
- preferably MATT or another model-aware initializer;
- identical continued-pretraining tokens, optimizer, seed policy, and
  downstream/perplexity evaluation.

This machine currently has only tokenizer/config snapshots for the two paper
targets (about 17 MiB for Nemotron and 27 MiB for GPT-OSS), not their model
weight shards. The tokenizer experiment environment also has no PyTorch,
FAISS, or external embedding model. The official CLI always loads the complete
causal LM and external embedding model and finishes by pushing the result to
the Hugging Face Hub. It must therefore not be invoked as-is for a local,
anonymous experiment.

For the current tokenizer-only revision, TokenAdapt is cited and scoped as an
orthogonal model-level method rather than reported as a fictitious independent
compression baseline. A genuine comparison should be added only with full
model weights and a declared model-level compute budget.
