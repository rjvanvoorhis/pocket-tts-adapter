"""Splitting a synthesis request into chunks the model can actually finish.

pocket-tts generates one chunk at a time and warns -- but carries on -- when a
chunk exceeds `max_tokens` (see `pocket_tts.models.text_chunking`). The 100M
English model absorbs an oversized chunk; the distilled 18M one does not. On a
73-token chunk it loses alignment, repeats the tail and never emits EOS, so
generation runs to `_estimate_max_gen_len` and the request comes back with
seconds of garble appended (measured: 26.4s of audio for 12s of text, and
54.4s vs the large model's 39.6s over `sample-data/text.txt`).

So nothing over the budget is handed to the model in the first place:

1. A hyphen used as a dash becomes a comma, which is a boundary pocket-tts's
   sub-splitter recognises. Its own `replace_characters` already does this for
   en and em dashes; prose typed with ASCII hyphens ("her waist- the woolen
   material") falls through that net and is what produced the 73-token chunk.
2. Whatever still doesn't fit is cut on word boundaries, so arbitrary text
   (one long unpunctuated clause) can't get through either.
"""

from __future__ import annotations

import logging
import math
import re

from pocket_tts import TTSModel
from pocket_tts.default_parameters import MAX_TOKEN_PER_CHUNK
from pocket_tts.models.text_chunking import split_into_best_sentences

logger = logging.getLogger(__name__)

# A hyphen run flanked by whitespace on at least one side is punctuation;
# one inside a word ("well-known") is part of the spelling and stays.
_DASH = re.compile(r"\s*-+\s+|\s+-+\s*")


def normalize_dashes(text: str) -> str:
    return _DASH.sub(", ", text)


def _hard_split(model: TTSModel, chunk: str, max_tokens: int) -> list[str]:
    """Cut a chunk with no punctuation left to split on into equal word runs."""
    token_count = len(model.flow_lm.conditioner.tokenizer(chunk.strip())[0].tolist())
    if token_count <= max_tokens:
        return [chunk]
    words = chunk.split()
    words_per_piece = math.ceil(len(words) / math.ceil(token_count / max_tokens))
    logger.warning(
        "Chunk of %d tokens has no punctuation to split on; cutting on word "
        "boundaries: '%.50s...'",
        token_count,
        chunk,
    )
    starts = range(0, len(words), words_per_piece)
    return [" ".join(words[i : i + words_per_piece]) for i in starts]


def chunk_for_model(
    model: TTSModel, text: str, max_tokens: int = MAX_TOKEN_PER_CHUNK
) -> list[str]:
    """Split `text` into chunks that each fit `max_tokens`.

    `TTSModel.generate_audio` re-runs the same splitter over each chunk, which
    is then a no-op, and deep-copies the voice state per chunk either way -- so
    generating these one at a time and concatenating gives the same audio as
    one call, minus the oversized chunks.
    """
    config = model.config
    chunks = split_into_best_sentences(
        model.flow_lm.conditioner.tokenizer,
        normalize_dashes(text),
        max_tokens,
        config.pad_with_spaces_for_short_inputs,
        remove_semicolons=config.remove_semicolons,
        append_terminal_punctuation=config.append_terminal_punctuation,
        capitalize_first_letter=config.capitalize_first_letter,
        replace_characters=config.replace_characters,
    )
    return [piece for chunk in chunks for piece in _hard_split(model, chunk, max_tokens)]
