# Matched-FLOPs 8k FCP-2B

The FCP 8k `checkpoint-2B` is the anchor. Its receipt has 2,000,000,808 source
 tokens but 4,753,239,943 training tokens because fact-triplet serialization
expands the input. Vanilla, KLLM, and Co-LMLM are run with the public 8k
training entrypoints to the same measured training-token/FLOPs target. The
launcher writes isolated outputs and does not alter existing runs.
