import string

import nltk
from nltk.corpus import stopwords

from annotation.common import FACT_TAG_PATTERN

# Ensure resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


def remove_leaky_tags(annotated_text, leakage_threshold=0.51) -> tuple[str, list[dict]]:
    """
    Parses annotated text and removes <FACT> tags that leak information.

    Leakage Condition:
    A tag is removed if >75% of the Answer's significant tokens are present in the Question.

    Leakage Types:
    1. Self-Leakage: The Question contains >75% of its own Answer.
    2. Future-Leakage: The Question contains >75% of a Future Answer.
    """

    # 1. Setup Patterns and Stopwords
    tag_pattern = FACT_TAG_PATTERN

    stop_words = set(stopwords.words('english'))
    # Add common auxiliary verbs/prepositions/abbreviations
    extra_stops = {'us', 'per', 'eg', 'ie', 'etc', 'also', 'since'}
    stop_words.update(extra_stops)

    def get_tokens(text):
        """Normalize and tokenize text, removing punctuation and stopwords."""
        # Lowercase and remove punctuation
        text = text.lower().translate(str.maketrans('', '', string.punctuation))
        tokens = set(text.split())
        return tokens - stop_words

    def check_overlap(question_tokens, answer_tokens):
        """Returns True if overlap ratio > threshold."""
        if not answer_tokens:
            return False, 0.0, set()  # Avoid division by zero for empty answers

        intersection = question_tokens.intersection(answer_tokens)
        ratio = len(intersection) / len(answer_tokens)

        return ratio > leakage_threshold, ratio, intersection

    # 2. Extract all facts first to allow "Lookahead" checking
    matches = list(tag_pattern.finditer(annotated_text))
    indices_to_remove = set()
    removal_log = []

    # 3. Analyze for Leakage
    for i, current_match in enumerate(matches):
        current_q = current_match.group(1)
        current_a = current_match.group(3)

        q_tokens = get_tokens(current_q)

        # Check A: Self-Leakage (Does Q contain >75% of A?)
        a_tokens = get_tokens(current_a)
        is_leaky, ratio, overlap = check_overlap(q_tokens, a_tokens)

        if is_leaky:
            indices_to_remove.add(i)
            removal_log.append({
                "type": "Self-Leakage",
                "tag_index": i,
                "question": current_q,
                "answer": current_a,
                "details": f"Overlap: {ratio:.0%} (Tokens: {overlap})"
            })
            continue  # Tag is dead, move to next

        # Check B: Future-Leakage (Does Q contain >75% of any FUTURE Answer?)
        for j in range(i + 1, min(len(matches), i+3)):
            future_a = matches[j].group(3)  # fact span content
            future_a_tokens = get_tokens(future_a)

            is_leaky, ratio, overlap = check_overlap(q_tokens, future_a_tokens)

            if is_leaky:
                indices_to_remove.add(i)
                removal_log.append({
                    "type": "Future-Leakage",
                    "tag_index": i,
                    "question": current_q,
                    "future_answer": future_a,
                    "details": f"Future Overlap with Answer #{j}: {ratio:.0%} (Tokens: {overlap})"
                })
                break  # Detected leakage, stop checking future tags for this specific Question

    # 4. Reconstruct the Text
    new_text = []
    last_pos = 0

    for i, match in enumerate(matches):
        start, end = match.span()
        new_text.append(annotated_text[last_pos:start])

        if i in indices_to_remove:
            # Append only the answer (Plain Text)
            new_text.append(match.group(3))
        else:
            # Append the original valid tag
            new_text.append(match.group(0))

        last_pos = end

    # Append remaining text after last tag
    new_text.append(annotated_text[last_pos:])

    return "".join(new_text), removal_log


# --- Example Usage ---

if __name__ == "__main__":
    # Example containing self-leakage and future leakage
    bad_text = """
    The market began as an extension of <FACT q="The PNC Market began as an extension of which previous market?">the Wegerzyn Outdoor Farmers Market</FACT>, which moved to <FACT q="Where did it move in the late 1990s?">the Cannery building</FACT> to provide an indoor setting in <FACT q="When did it move?">the late 1990s</FACT>.
    """

    clean_text, log = remove_leaky_tags(bad_text, 0.51)

    print(f"Original Length: {len(bad_text)}")
    print(f"Cleaned Length:  {len(clean_text)}")
    print("-" * 30)
    print(clean_text.strip())
    print("-" * 30)
    print("REMOVAL LOG:")
    for entry in log:
        print(f"[{entry['type']}]")
        print(f"   Q: {entry['question']}")
        if 'answer' in entry:
            print(f"   A: {entry['answer']}")
        if 'future_answer' in entry:
            print(f"   Future A: {entry['future_answer']}")
        print(f"   Reason: {entry['details']}")
        print()
