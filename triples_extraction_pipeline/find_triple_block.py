import re

TRIPLE_LINE_PATTERN = re.compile(
    #r"\[Start\].*?\[Mid-SR\].*?\[Mid-RO\].*?\[End\]"
    r"^\s*\[Start\].*?\[Mid-SR\].*?\[Mid-RO\].*?\[End\]\s*$"
)

def find_last_clean_triple_block(text: str):
    """
    Match triples that occupy complete lines.
    Return the final contiguous triple block as (start, end) character offsets.
    """

    lines = text.splitlines(keepends=True)

    blocks = []
    current_block = []
    current_start = None
    offset = 0

    for line in lines:
        if TRIPLE_LINE_PATTERN.match(line):
            if not current_block:
                current_start = offset
            current_block.append(line)
        else:
            if current_block:
                blocks.append((current_start, offset))
                current_block = []
                current_start = None
        offset += len(line)

    if current_block:
        blocks.append((current_start, offset))

    if not blocks:
        return None
    start, end = blocks[-1]
    block = text[start:end]
    block = block.lstrip("\n\r").rstrip("\n\r")
    new_start = text.index(block, start)
    new_end = new_start + len(block)
    return new_start, new_end
    #return blocks[-1]

    #start, end = blocks[-1]

    #while start < end and text[start] in "\n\r":
    #    start += 1
    #while end > start and text[end - 1] in "\n\r":
    #    end -= 1

    #return start,end
if __name__=="__main__":
    text1="""
    [Thinking]: Okay, let's tackle this. The user wants me to extract atomic factual triples from the given passage. The passage is: "DeepSeek-R1 is a reasoning model that uses reinforcement learning."

    First, I need to break this down sentence by sentence. The sentence is straightforward. The main subject here is "DeepSeek-R1". The verb is "is", which indicates a classification or instance_of relationship. Then, the phrase "a reasoning model" tells me that DeepSeek-R1 is an instance of a reasoning model. So the first triple would be [Start]DeepSeek-R1[Mid-SR]instance_of[Mid-RO]reasoning model[End].

    Next, the sentence continues with "that uses reinforcement learning." The verb here is "uses", so the relation would be "uses". The object is "reinforcement learning". So the second triple is [Start]DeepSeek-R1[Mid-SR]uses[Mid-RO]reinforcement learning[End].

    I need to check if there are any other elements. The model name "DeepSeek-R1" is specific, so no need to split it. The terms "reasoning model" and "reinforcement learning" are both specific concepts. Since the sentence doesn't mention any other entities or modifiers, these two triples should cover all the facts. No need to split further because there's no conjunction like "and" or "or" here. Also, the relations are correctly captured as instance_of and uses. I should make sure to use the exact terms without any paraphrasing. No citations or commas to worry about. That's it. Two triples in total.
    [Triples]:
    <think>
    Okay, let's tackle this. The user wants me to extract atomic factual triples from the given passage. The passage is: "DeepSeek-R1 is a reasoning model that uses reinforcement learning."

    First, I need to break this down sentence by sentence. The sentence is straightforward. The main subject here is "DeepSeek-R1". The verb is "is", which indicates a classification or instance_of relationship. Then, the phrase "a reasoning model" tells me that DeepSeek-R1 is an instance of a reasoning model. So the first triple would be [Start]DeepSeek-R1[Mid-SR]instance_of[Mid-RO]reasoning model[End].

    Next, the sentence continues with "that uses reinforcement learning." The verb here is "uses", so the relation would be "uses". The object is "reinforcement learning". So the second triple is [Start]DeepSeek-R1[Mid-SR]uses[Mid-RO]reinforcement learning[End].

    I need to check if there are any other elements. The model name "DeepSeek-R1" is specific, so no need to split it. The terms "reasoning model" and "reinforcement learning" are both specific concepts. Since the sentence doesn't mention any other entities or modifiers, these two triples should cover all the facts. No need to split further because there's no conjunction like "and" or "or" here. Also, the relations are correctly captured as instance_of and uses. I should make sure to use the exact terms without any paraphrasing. No citations or commas to worry about. That's it. Two triples in total.
    </think>

    [Start]DeepSeek-R1[Mid-SR]instance_of[Mid-RO]reasoning model[End]
    [Start]DeepSeek-R1[Mid-SR]uses[Mid-RO]reinforcement learning[End]
    """

    text2 = """

    [Thinking]: Okay, let's tackle this. The user wants me to extract atomic factual triples from the given passage. First, I need to read through the passage carefully and break it down sentence by sentence.

    Starting with the first sentence: "A large language model (LLM) is a language model trained with self-supervised machine learning on a vast amount of text, designed for natural language processing tasks, especially language generation."

    So, the first fact here is that an LLM is a language model. The relation here would be "is_a". Then, the training method is self-supervised machine learning, so the relation would be "trained_with". The training data is a vast amount of text, so "trained_on". The purpose is for natural language processing tasks, so "designed_for". And specifically, language generation is mentioned, so "designed_for" again with the specific task.

    Next sentence: "The largest and most capable LLMs are generative pre-trained transformers (GPTs) and provide the core capabilities of modern chatbots."

    Here, the LLMs are instances of GPTs, so "instance_of". Also, they provide core capabilities, so "provides" relation. But wait, the sentence says "are generative pre-trained transformers (GPTs)", so the relation is "instance_of" for LLMs to GPTs. Then, the core capabilities are provided by them, so "provides_core_capabilities_of".

    Third sentence: "LLMs can be fine-tuned for specific tasks or guided by prompt engineering."

    This gives two relations: "can_be_fine_tuned_for" and "can_be_guided_by". The objects are "specific tasks" and "prompt engineering".

    Fourth sentence: "These models acquire predictive power regarding syntax, semantics, and ontologies inherent in human language corpora, but they also inherit inaccuracies and biases present in the data they are trained on."

    Breaking this down, the models acquire predictive power related to syntax, semantics, and ontologies. So three separate triples: "acquires_predictive_power_regarding" with each of the three terms. Then, they inherit inaccuracies and biases from the training data. So two more triples: "inherits_inaccuracies_from" and "inherits_biases_from", both with the object being "training data".

    I need to make sure all relations are in snake_case and that the subjects and objects are concise. Also, check for any conjunctions like "and" that need splitting. For example, in the first sentence, "vast amount of text" is the object for "trained_on". The second sentence mentions "generative pre-trained transformers (GPTs)" which should be normalized to "generative pre-trained transformer" as per the normalization rules. Also, the citations [1][2] etc. should be ignored.

    Let me list out all the triples step by step, ensuring each is atomic and follows the constraints. Make sure not to use any commas and that each triple is separate. Also, check for any possible missed facts. For example, the first sentence has multiple relations, so each should be a separate triple. The fourth sentence has three elements in the predictive power part, so each gets its own triple. The "inherent in human language corpora" part might be a modifier, so the relation would be "inherent_in" for each of the three terms. Wait, the original sentence says "acquire predictive power regarding syntax, semantics, and ontologies inherent in human language corpora". So the "inherent in human language corpora" is a modifier for the predictive power. So the relation would be "acquires_predictive_power_regarding" with the object being "syntax", "semantics", and "ontologies", each with the modifier "inherent_in_human_language_corpora". Wait, but the instruction says if a list shares a modifier, append it to every triple. So the modifier "inherent in human language corpora" applies to all three. So each of the three terms (syntax, semantics, ontologies) would have the modifier. So the triples would be:

    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]syntax inherent_in_human_language_corpora[End]
    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]semantics inherent_in_human_language_corpora[End]
    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]ontologies inherent_in_human_language_corpora[End]

    Then, the part about inheriting inaccuracies and biases: "inherit inaccuracies and biases present in the data they are trained on." So split into two triples: "inherits_inaccuracies_from" and "inherits_biases_from", both with the object "training data present_in_data_they_are_trained_on". Wait, the original text says "present in the data they are trained on". So the modifier is "present_in_data_they_are_trained_on". So each of the two terms (inaccuracies and biases) would have that modifier. So:

    [Start]large language model[Mid-SR]inherits_inaccuracies_from[Mid-RO]training data present_in_data_they_are_trained_on[End]
    [Start]large language model[Mid-SR]inherits_biases_from[Mid-RO]training data present_in_data_they_are_trained_on[End]

    I need to make sure all these are covered. Also, check for any other relations. The second sentence mentions "provide the core capabilities of modern chatbots", so the relation is "provides_core_capabilities_of" with the object "modern chatbots".

    Putting it all together, each sentence's facts are split into individual triples, ensuring no conjunctions and proper normalization. Also, replacing "LLM" with "large language model" and "GPT" with "generative pre-trained transformer".
    [Triples]:
    <think>
    Okay, let's tackle this. The user wants me to extract atomic factual triples from the given passage. First, I need to read through the passage carefully and break it down sentence by sentence.

    Starting with the first sentence: "A large language model (LLM) is a language model trained with self-supervised machine learning on a vast amount of text, designed for natural language processing tasks, especially language generation."

    So, the first fact here is that an LLM is a language model. The relation here would be "is_a". Then, the training method is self-supervised machine learning, so the relation would be "trained_with". The training data is a vast amount of text, so "trained_on". The purpose is for natural language processing tasks, so "designed_for". And specifically, language generation is mentioned, so "designed_for" again with the specific task.

    Next sentence: "The largest and most capable LLMs are generative pre-trained transformers (GPTs) and provide the core capabilities of modern chatbots."

    Here, the LLMs are instances of GPTs, so "instance_of". Also, they provide core capabilities, so "provides" relation. But wait, the sentence says "are generative pre-trained transformers (GPTs)", so the relation is "instance_of" for LLMs to GPTs. Then, the core capabilities are provided by them, so "provides_core_capabilities_of".

    Third sentence: "LLMs can be fine-tuned for specific tasks or guided by prompt engineering."

    This gives two relations: "can_be_fine_tuned_for" and "can_be_guided_by". The objects are "specific tasks" and "prompt engineering".

    Fourth sentence: "These models acquire predictive power regarding syntax, semantics, and ontologies inherent in human language corpora, but they also inherit inaccuracies and biases present in the data they are trained on."

    Breaking this down, the models acquire predictive power related to syntax, semantics, and ontologies. So three separate triples: "acquires_predictive_power_regarding" with each of the three terms. Then, they inherit inaccuracies and biases from the training data. So two more triples: "inherits_inaccuracies_from" and "inherits_biases_from", both with the object being "training data".

    I need to make sure all relations are in snake_case and that the subjects and objects are concise. Also, check for any conjunctions like "and" that need splitting. For example, in the first sentence, "vast amount of text" is the object for "trained_on". The second sentence mentions "generative pre-trained transformers (GPTs)" which should be normalized to "generative pre-trained transformer" as per the normalization rules. Also, the citations [1][2] etc. should be ignored.

    Let me list out all the triples step by step, ensuring each is atomic and follows the constraints. Make sure not to use any commas and that each triple is separate. Also, check for any possible missed facts. For example, the first sentence has multiple relations, so each should be a separate triple. The fourth sentence has three elements in the predictive power part, so each gets its own triple. The "inherent in human language corpora" part might be a modifier, so the relation would be "inherent_in" for each of the three terms. Wait, the original sentence says "acquire predictive power regarding syntax, semantics, and ontologies inherent in human language corpora". So the "inherent in human language corpora" is a modifier for the predictive power. So the relation would be "acquires_predictive_power_regarding" with the object being "syntax", "semantics", and "ontologies", each with the modifier "inherent_in_human_language_corpora". Wait, but the instruction says if a list shares a modifier, append it to every triple. So the modifier "inherent in human language corpora" applies to all three. So each of the three terms (syntax, semantics, ontologies) would have the modifier. So the triples would be:

    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]syntax inherent_in_human_language_corpora[End]
    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]semantics inherent_in_human_language_corpora[End]
    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]ontologies inherent_in_human_language_corpora[End]

    Then, the part about inheriting inaccuracies and biases: "inherit inaccuracies and biases present in the data they are trained on." So split into two triples: "inherits_inaccuracies_from" and "inherits_biases_from", both with the object "training data present_in_data_they_are_trained_on". Wait, the original text says "present in the data they are trained on". So the modifier is "present_in_data_they_are_trained_on". So each of the two terms (inaccuracies and biases) would have that modifier. So:

    [Start]large language model[Mid-SR]inherits_inaccuracies_from[Mid-RO]training data present_in_data_they_are_trained_on[End]
    [Start]large language model[Mid-SR]inherits_biases_from[Mid-RO]training data present_in_data_they_are_trained_on[End]

    I need to make sure all these are covered. Also, check for any other relations. The second sentence mentions "provide the core capabilities of modern chatbots", so the relation is "provides_core_capabilities_of" with the object "modern chatbots".

    Putting it all together, each sentence's facts are split into individual triples, ensuring no conjunctions and proper normalization. Also, replacing "LLM" with "large language model" and "GPT" with "generative pre-trained transformer".
    </think>

    [Start]large language model[Mid-SR]is_a[Mid-RO]language model[End]
    [Start]large language model[Mid-SR]trained_with[Mid-RO]self-supervised machine learning[End]
    [Start]large language model[Mid-SR]trained_on[Mid-RO]vast amount of text[End]
    [Start]large language model[Mid-SR]designed_for[Mid-RO]natural language processing tasks[End]
    [Start]large language model[Mid-SR]designed_for[Mid-RO]language generation[End]
    [Start]large language model[Mid-SR]instance_of[Mid-RO]generative pre-trained transformer[End]
    [Start]large language model[Mid-SR]provides_core_capabilities_of[Mid-RO]modern chatbots[End]
    [Start]large language model[Mid-SR]can_be_fine_tuned_for[Mid-RO]specific tasks[End]
    [Start]large language model[Mid-SR]can_be_guided_by[Mid-RO]prompt engineering[End]
    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]syntax inherent_in_human_language_corpora[End]
    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]semantics inherent_in_human_language_corpora[End]
    [Start]large language model[Mid-SR]acquires_predictive_power_regarding[Mid-RO]ontologies inherent_in_human_language_corpora[End]
    [Start]large language model[Mid-SR]inherits_inaccuracies_from[Mid-RO]training data present_in_data_they_are_trained_on[End]
    [Start]large language model[Mid-SR]inherits_biases_from[Mid-RO]training data present_in_data_they_are_trained_on[End]

    I hope this the best day.[Start]large language model[Mid-SR]inherits_biases_from[Mid-RO]training data present_in_data_they_are_trained_on[End]
    """

    start,end = find_last_clean_triple_block(text1)#find_largest_last_triple_block(text1)#find_last_triple_block(text2)
    print(text1[start:end])
