"""One shared visible-answer budget for production, native and audit decoders."""
import os
MAX_ANSWER_TOKENS = int(os.environ.get('EVAL_ANSWER_TOKENS', '32'))
if MAX_ANSWER_TOKENS not in (16, 32):
    raise ValueError('EVAL_ANSWER_TOKENS must be 16 or 32')
