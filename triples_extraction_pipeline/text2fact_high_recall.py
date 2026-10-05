import os
import asyncio
import aiohttp
import json
import re
import argparse
import torch
from typing import List, Dict, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import requests
SYSTEM = """
You are an information extraction system. Extract atomic factual triples from the passage.
"""
USER_TMPL = """
# 1. Task
Extract factual triples that are explicitly stated in the passage.

Do not:
- infer unstated facts
- add outside knowledge

# 2. Output Format
Output ONLY triples in this format:

[Start]subject[Mid-SR]relation[Mid-RO]object[End]

Do not output numbering, bullet points, introductions, or comments.

# 3. Faithfulness
- Every triple must be directly supported by the passage.
- If the passage conflicts with real-world knowledge, follow the passage.

# 4. Atomicity
- Each triple must express exactly ONE independent fact.
- Split sentences with multiple facts into multiple triples.
- Split listed items into separate triples.
- Subjects and objects must not contain "and" or "or".
- If listed items share a modifier, repeat the modifier in every relevant triple.

Example:
"LLMs inherit inaccuracies and biases in training data."

Output:
[Start]large language model[Mid-SR]inherits[Mid-RO]inaccuracies in training data[End]
[Start]large language model[Mid-SR]inherits[Mid-RO]biases in training data[End]

# 5. Subject Selection
- Choose concise and central subjects.
- Prefer subjects under 5 words when possible.
- Reuse the same central subject across triples when appropriate.
- Prefer the central entity as the subject rather than the object.

# 6. Stand-alone Triples
- Do not use pronouns such as "it" "they" "this" "these" or "those".
- Replace pronouns with the specific entity or concept they refer to.
- Keep important modifiers in subjects and objects.
- Each triple should be understandable without reading the original passage.

# 7. Normalization
- Use natural English phrases with spaces for subjects and objects.
- Use short snake_case relations.
- Do not include commas inside subjects, relations, or objects.
- Do not output duplicate triples.

Canonical forms:
- LLM -> large language model
- GPT -> generative pre-trained transformer

# 8. Special Cases
## Negation
Use negative relations such as lacks, does_not_have, does_not_change, or cannot.

Do not put "no" or "not" inside subjects or objects.

Example:
"Chameleons don't change colors to match their surroundings."

Output:
[Start]Chameleons[Mid-SR]does_not_change[Mid-RO]colors to match surroundings[End]

## Conditions
For conditional facts, include the condition in the subject or object.

Example:
"If water reaches 100°C, it boils."

Output:
[Start]water at 100°C[Mid-SR]undergoes[Mid-RO]boiling[End]

## Category-level facts
For general facts about a class, use the class as the subject.

Example:
"All stars emit light."

Output:
[Start]star[Mid-SR]emits[Mid-RO]light[End]

## Examples and instances
For examples or specific instances, extract both the instance relation and the stated property.

Example:
"Some planets, like Mars, have ice."

Output:
[Start]Mars[Mid-SR]instance_of[Mid-RO]planet[End]
[Start]Mars[Mid-SR]has[Mid-RO]ice[End]

# 9. Full Examples

Input:
"LLMs, such as GPT, are powerful tools developed by OpenAI. They can generate text and code."

Output:
[Start]generative pre-trained transformer[Mid-SR]instance_of[Mid-RO]large language model[End]
[Start]large language model[Mid-SR]is_a[Mid-RO]powerful tool[End]
[Start]large language model[Mid-SR]developed_by[Mid-RO]OpenAI[End]
[Start]large language model[Mid-SR]can_generate[Mid-RO]text[End]
[Start]large language model[Mid-SR]can_generate[Mid-RO]code[End]

Input:
"Smartphones use lithium-ion batteries and OLED displays that are manufactured in specialized factories."

Output:
[Start]smartphone[Mid-SR]uses[Mid-RO]lithium-ion battery[End]
[Start]smartphone[Mid-SR]uses[Mid-RO]OLED display[End]
[Start]lithium-ion battery[Mid-SR]manufactured_in[Mid-RO]specialized factory[End]
[Start]OLED display[Mid-SR]manufactured_in[Mid-RO]specialized factory[End]

Input:
"Average life span in the wild: 12 years
Size: 21 in (50 cm)
Weight: 14.4 oz (408 g)
Did you know? Chameleons don't change colors to match their surroundings."

Output:
[Start]Chameleons[Mid-SR]has_average_life_span[Mid-RO]12 years in the wild[End]
[Start]Chameleons[Mid-SR]has_size[Mid-RO]21 in (50 cm)[End]
[Start]Chameleons[Mid-SR]has_weight[Mid-RO]14.4 oz (408 g)[End]
[Start]Chameleons[Mid-SR]does_not_change[Mid-RO]colors to match surroundings[End]

# Passage
<<<
{TEXT}
>>>
"""

'''
# Extraction instructions.
SYSTEM = """You are a high-precision knowledge extraction engine. Your only job is to output atomic factual triples from the text.
"""

USER_TMPL = """


# CONSTRAINTS
1. Subject Selection:
   - Choose subjects that are central and consistent across the passage.
   - Keep subjects concise, ideally no more than 5 words.
   - Reuse the same central subject whenever possible.
   - Central entity should be subject rather than object

2. FAITHFULNESS:
   - Extract only facts that are explicitly stated in the text. Do not use outside knowledge, make inferences, or add hedges such as “possibly” or “likely” unless they appear in the text.
   - Faithfulness to the fact in the given context, even though the fact conflicts with common sense or real-world knowledge.
   - Do not extract opinions from the text.

3. ATOMICITY (Strict): Each triple must represent exactly ONE independent fact.
   - If a sentence contains multiple facts, split them.
   - If a phrase lists multiple items (e.g., "A and B have feature C"), create separate triples: [A][has][C] and [B][has][C].
   - A subject or object must NEVER contain the conjunction "and" or "or". If a sentence lists multiple items (e.g., "A and B have feature C"), you MUST split them into separate triples. If a list shares a modifier (e.g., "LLMs inherit inaccuracies and biases in training data"), the modifier ("in training data") must be appended to EVERY resulting triple.

4. STAND-ALONE:
   - Referential resolution: Do not use pronouns or vague referring expressions such as “he,” “she,” “it,” “they,” “this,” “these,” or “those” as subjects or objects. Always replace them with the specific entity or concept they refer to.
   - Descriptive phrases: Include necessary modifiers from the original text in subjects and objects to preserve the intended meaning, e.g., use “the highest tide” instead of “tide” when the modifier is important.

5. NORMALIZATION:
   - Output ONLY triples. No introductory remarks, no explanations, and no summary.
   - Output FORMAT: [Start]subject[Mid-SR]relation[Mid-RO]object[End]
   - SUBJECTS AND OBJECTS: Use natural English phrases with spaces, not underscores, e.g., “Eileen Gu” instead of “Eileen_Gu”.
- RELATIONS: Use short, consistent English relations in snake_case (e.g., `is_a`, `instance_of`, `developed_by`, `has_capability`, `part_of`).
   - CANONICALIZATION:
     - "LLM" -> "large language model"
     - "GPT" -> "generative pre-trained transformer"
   - NO COMMAS: Do not include commas inside subject, relation, or object. Replace with spaces or rephrase.
   - NO CITATIONS: Ignore citation markers like [1], [2], or (Smith et al., 2023).
   - NO DUPLICATION: Do not output the same triple more than once. Each triple must be unique.

# LOGICAL EXTRACTION GUIDELINES
1. UNIVERSAL QUANTIFICATION (General Truths): Treat properties of a category as direct relations to the class entity.
   - Example: "All stars emit light." -> [Start]star[Mid-SR]emits[Mid-RO]light[End]
2. EXISTENTIAL QUANTIFICATION (Specific Instances): Do not use "some" or "many." Identify specific instances or sub-classes.
   - Example: "Some planets, like Mars, have ice." -> [Start]Mars[Mid-SR]instance_of[Mid-RO]planet[End], [Start]Mars[Mid-SR]has[Mid-RO]ice[End]
3. NEGATION (Negative Facts): Never put "no" or "not" inside a subject/object. Use negative relation verbs.
   - Example: "LLMs do not have feelings." -> [Start]large language model[Mid-SR]lacks[Mid-RO]feelings[End]
4. IMPLICATION (Conditionals): Incorporate "If/When" conditions into the subject or object to maintain semantic constraints.
   - Example: "If water reaches 100°C, it boils." -> [Start]water at 100°C[Mid-SR]undergoes[Mid-RO]boiling[End]

# EXAMPLE
Input: "LLMs, such as GPT, are powerful tools developed by OpenAI. They can generate text and code."
Output:
[Start]generative pre-trained transformer[Mid-SR]instance_of[Mid-RO][Start]large language model[End]
[Start]large language model[Mid-SR]is_a[Mid-RO]powerful tool[End]
[Start]large language model[Mid-SR]developed_by[Mid-RO]OpenAI[End]
[Start]large language model[Mid-SR]can_generate[Mid-RO]text[End]
[Start]large language model[Mid-SR]can_generate[Mid-RO]code[End]

Input: "Smartphones use lithium-ion batteries and OLED displays that are manufactured in specialized factories."
Output:
[Start]smartphone[Mid-SR]uses[Mid-RO]lithium-ion battery[End]
[Start]smartphone[Mid-SR]uses[Mid-RO]OLED display[End]
[Start]lithium-ion battery[Mid-SR]manufactured_in[Mid-RO]specialized factory[End]
[Start]OLED display[Mid-SR]manufactured_in[Mid-RO]specialized factory[End]

Input: "Average life span in the wild: 12 years
Size: 21 in (50 cm)
Weight: 14.4 oz (408 g)
Did you know?  Chameleons don't change colors to match their surroundings."
Output:
[Start]Chameleons[Mid-SR]has_average_life_span[Mid-RO]12 years[End]
[Start]Chameleons[Mid-SR]has_size[Mid-RO]21 in (50 cm)[End]
[Start]Chameleons[Mid-SR]has_weight[Mid-RO]14.4 oz (408 g)[End]
PASSAGE
<<<
{TEXT}
>>>
"""


SYSTEM = """
Extract triples. Output only triples.
"""
USER_TMPL = """
Format:
[Start]S[Mid-SR]R[Mid-RO]O[End]

Rules:
- one fact per triple
- split lists
- no "and/or"
- no pronouns
- no guessing
- no duplicate triples

Text:
<<<{TEXT}>>>
"""



SYSTEM = """
Your task is to extract atomic factual triples from text. 
"""

USER_TMPL = """
GOAL
Extract the maximum number of atomic factual triples from the text.
Do it sentence by sentence and phrase by phrase with zero information loss.

OUTPUT FORMAT
Each triple must be:[Start]subject[Mid-SR]relation[Mid-RO]object[End]
Output only triples. No explanations.
One triple per line

CORE RULES
1. Faithfulness
Use only information explicitly in the text. No guessing or external knowledge

2. Atomicity (VERY IMPORTANT)
One triple = one fact. 
Split all lists. Never use "and" or "or" in subject or object
Split 

3. Referential Resolution
Replace pronouns with full names. Do not use: he she it they this these

4. Normalization
Relations use snake_case phrases. Subject and object use short phrases. No commas inside triples. 
Canonical forms: LLM → large language model

LOGICAL RULES
1. Negation: 
Never put "no" or "not" inside a subject/object. Use negative relations, e.g., "does not have" → lacks
2. Condition:
e.g., "If water reaches 100°C, it boils." -> [Start]water at 100°C[Mid-SR]undergoes[Mid-RO]boiling[End]
3. N-ARY RELATIONS：
e.g., "X released Y in 2023" → [Start]X[Mid-SR]released[Mid-RO]Y[End]; [Start]Y[Mid-SR]released_time[Mid-RO]2023[End]

EXAMPLES
Input:
"LLMs generate text and code."
Output:
[Start]large language model[Mid-SR]can_generate[Mid-RO]text[End]
[Start]large language model[Mid-SR]can_generate[Mid-RO]code[End]

Input:
"GPT is a LLM developed by OpenAI."
Output:
[Start]generative pre-trained transformer[Mid-SR]instance_of[Mid-RO]large language model[End]
[Start]generative pre-trained transformer[Mid-SR]developed_by[Mid-RO]OpenAI[End]

TASK
Extract triples from the following text:
<<<
{TEXT}
"""



SYSTEM = """You are a high-precision information extraction engine. Your only job is to output atomic factual triples from the passage.
Do NOT output anything else after the triples.
"""

#First, reason about the sentence structure and entity relationships within a <think> block.
#Then, output the atomic factual triples within the required [Start]...[End] format.
#Do NOT output anything else after the triples.


USER_TMPL = """
# ROLE
You are a high-precision knowledge extraction engine.

# OBJECTIVE: MAXIMUM EXTRACTION
1. Extract the MAXIMUM possible number of atomic factual triples. 
2. **Process the text sentence-by-sentence and phrase-by-phrase.** Ensure zero information loss; every detail, modifier, and relationship in the original text must be represented in the output so the text could be perfectly reconstructed.

# CONSTRAINTS
1. FAITHFULNESS: Extract only what is explicitly stated. Do not use outside knowledge, inferences, or hedges (e.g., "possibly", "likely") unless the text explicitly includes them. 
2. ATOMICITY (Strict): Each triple must represent exactly ONE independent fact. 
   - If a sentence contains multiple facts, split them.
   - If a phrase lists multiple items (e.g., "A and B have feature C"), create separate triples: [A][has][C] and [B][has][C].
   - Subject and Object must be concise phrases, not full sentences.
   - A subject or object must NEVER contain the conjunction "and" or "or". If a sentence lists multiple items (e.g., "A and B have feature C"), you MUST split them into separate triples. If a list shares a modifier (e.g., "LLMs inherit inaccuracies and biases in training data"), the modifier ("in training data") must be appended to EVERY resulting triple.

3. REFERENTIAL RESOLUTION: Do NOT use prepositions and pronouns (he, she, it, they, this, these, those, etc.) in subject and object, always doing referential resolution.

4. NORMALIZATION:
   - Output ONLY triples. No introductory remarks, no explanations, and no summary.
   - Output FORMAT: [Start]subject[Mid-SR]relation[Mid-RO]object[End]
   - RELATIONS: Use short, consistent English relations in snake_case (e.g., `is_a`, `instance_of`, `developed_by`, `has_capability`, `part_of`).
   - CANONICALIZATION: 
     - "LLM" -> "large language model"
     - "GPT" -> "generative pre-trained transformer"
   - NO COMMAS: Do not include commas inside subject, relation, or object. Replace with spaces or rephrase.
   - NO CITATIONS: Ignore citation markers like [1], [2], or (Smith et al., 2023).
   - Do not paraphrase facts into opinions.
   - USE DESCRIPTIVE PHRASES: Include necessary modifiers from the original text in subject and object to preserve meaning (e.g., "the highest tide" instead of "tide").
   - NO DUPLICATION: Do not output the same triple more than once. Each triple must be unique.

# LOGICAL EXTRACTION GUIDELINES
1. UNIVERSAL QUANTIFICATION (General Truths): Treat properties of a category as direct relations to the class entity.
   - Example: "All stars emit light." -> [Start]star[Mid-SR]emits[Mid-RO]light[End]
2. EXISTENTIAL QUANTIFICATION (Specific Instances): Do not use "some" or "many." Identify specific instances or sub-classes.
   - Example: "Some planets, like Mars, have ice." -> [Start]Mars[Mid-SR]instance_of[Mid-RO]planet[End], [Start]Mars[Mid-SR]has[Mid-RO]ice[End]
3. NEGATION (Negative Facts): Never put "no" or "not" inside a subject/object. Use negative relation verbs.
   - Example: "LLMs do not have feelings." -> [Start]large language model[Mid-SR]lacks[Mid-RO]feelings[End]
4. IMPLICATION (Conditionals): Incorporate "If/When" conditions into the subject or object to maintain semantic constraints.
   - Example: "If water reaches 100°C, it boils." -> [Start]water at 100°C[Mid-SR]undergoes[Mid-RO]boiling[End]
5. N-ARY RELATIONS (Events/Context): For facts involving time, location, or multiple entities, create an event entity (Reification).
   - Example: "OpenAI released GPT-4 in 2023." -> [Start]GPT-4_release[Mid-SR]performed_by[Mid-RO]OpenAI[End], [Start]GPT-4_release[Mid-SR]occurred_at[Mid-RO]2023[End]

# EXAMPLE
Input: "LLMs, such as GPT, are powerful tools developed by OpenAI. They can generate text and code."
Output:
[Start]generative pre-trained transformer[Mid-SR]instance_of[Mid-RO][Start]large language model[End]
[Start]large language model[Mid-SR]is_a[Mid-RO]powerful tool[End]
[Start]large language model[Mid-SR]developed_by[Mid-RO]OpenAI[End]
[Start]large language model[Mid-SR]can_generate[Mid-RO]text[End]
[Start]large language model[Mid-SR]can_generate[Mid-RO]code[End]

Input: "Smartphones use lithium-ion batteries and OLED displays that are manufactured in specialized factories."
Output:
[Start]smartphone[Mid-SR]uses[Mid-RO]lithium-ion battery[End]
[Start]smartphone[Mid-SR]uses[Mid-RO]OLED display[End]
[Start]lithium-ion battery[Mid-SR]manufactured_in[Mid-RO]specialized factory[End]
[Start]OLED display[Mid-SR]manufactured_in[Mid-RO]specialized factory[End]
PASSAGE
<<<
{TEXT}
>>>
"""


SYSTEM = """You are a high-precision knowledge triple extraction engine. The main goal is to convert text into a maximally complete set of knowledge triples while maintaining strict faithfulness to the original content.""" 

#Extract atomic knowledge triples from the text. Ensure maximum recall (no information loss) while staying 100% faithful.


USER_TMPL = """
# Output Format (TSV)
Wrap results in <output> tags. Use EXACTLY this structure:
id [TAB] subject [TAB] relation [TAB] object

# Rules
1. **Atomicity**: One fact per triple. Split "A and B" into two triples.
2. **No Pronouns**: Resolve 'it', 'they', 'he' to the actual entity name.
3. **Canonicalization**: Use full names (e.g., "LLM" -> "large language model").
4. **Relations**: Use snake_case (e.g., `is_a`, `part_of`, `developed_by`).
5. **Modifiers**: Keep essential adjectives (e.g., "inaccuracies in training data").
6. **No Extras**: No conversational filler, no markdown tables—only the TSV lines.

# Examples
Input: "Smartphones use lithium-ion batteries and OLED displays. They are made in factories."
Output:
<output>
1	smartphone	uses	lithium-ion battery
2	smartphone	uses	OLED display
3	smartphone	manufactured_in	factory
</output>

Input: "LLMs like GPT inherit biases from training data."
Output:
<output>
1	generative pre-trained transformer	instance_of	large language model
2	large language model	inherits	biases from training data
</output>

# Text to Annotate:
<<<
{TEXT}
>>>
"""


USER_TMPL = """
# Output Format
Each triple must follow the exact TSV format(4 columns):
<output>
id	subject	relation	object
</output>

Rules:
- Output triples only. Do not include explanations or commentary.
- Wrap the triples in a <output></output> block.
- Each line contains only one triple.
- Relations use snake_case(e.g. is_a, instance_of)
Example:
#### Example #1
Input
> LLMs such as GPT are powerful tools developed by OpenAI. They generate text and code.
Output
```
<output>
1	generative pre-trained transformer	instance_of	large language model
2	large language model	is_a	powerful tool
3	large language model	developed_by	OpenAI
4	large language model	generates	text
5	large language model	generates	code
</output>
```
#### Example #2
Input
> The Nile's annual floods are predictable, providing fertile soil for farmers. This river is a lifeline for Egypt.
Output
<output>
1	Nile's annual floods	are predictable
2	Nile's annual floods	provide fertile soil
3	fertile soil	benefit	farmers
4	Nile	is_a	lifeline for Egypt
</output>
```
#### Example #3
Input
> Smartphones use lithium-ion batteries and OLED displays manufactured in specialized factories.
Output
```
<output>
1	Smartphone	uses	lithium-ion battery
2	smartphone	uses	OLED display
3	lithium-ion battery	manufactured_in	specialized factory
4	OLED display	manufactured_in	specialized factory
</output>

# Text to Annotate:
<<<
{TEXT}
>>>
"""





USER_TMPL = """
# Output Format
Decompose the text into distinct, atomic facts using the following TSV format:
<output>
id\tsubject\trelation\tobject
</output>

Rules:
- Output triples only. Do not include explanations or commentary.
- Wrap the triples in a <output></output> block.
- Each line contains only one triple.

Example:
#### Example #1
Input
> LLMs such as GPT are powerful tools developed by OpenAI. They generate text and code.
Output
```
<output>
1\tgenerative pre-trained transformer\tinstance_of\tlarge language model
2\tlarge language model\tis_a\tpowerful tool
3\tlarge language model\tdeveloped_by\tOpenAI
4\tlarge language model\tgenerates\ttext
5\tlarge language model\tgenerates\tcode
</output>
```
#### Example #1
Input
> The Nile's annual floods are predictable, providing fertile soil for farmers. This river is a lifeline for Egypt.
Output
<output>
1\tNile's annual floods\thas_property\tpredictable
2\tNile's annual floods\tprovide\tfertile soil
3\tfertile soil\tbenefits\tfarmers
4\tNile\tis_lifeline_for\tEgypt
</output>
#### Example #2
Input
> Smartphones use lithium-ion batteries and OLED displays manufactured in specialized factories.
Output
```
<output>
1\tSmartphone\tuses\tlithium-ion battery
2\tsmartphone\tuses\tOLED display
3\tlithium-ion battery\tmanufactured_in\tspecialized factory
4\tOLED display\tmanufactured_in\tspecialized factory
</output>

# Text to Annotate:
<<<
{TEXT}
>>>
"""
'''


from triples_extraction_pipeline.find_triple_block import find_last_clean_triple_block
#parse_llm_output#find_last_clean_triple_block
'''
def parse_model_output(full_content: str, original_text: str) -> Dict[str, str]:
    #print(f"full_content:{full_content}")
    if full_content is None:
        return {'error':'LLM output is none',
                "original_text": original_text,
                "LLM_output": full_content}
    result = parse_llm_output(full_content)
    #print(f"result:{result}")
    if result is None:
        return {'error':'LLM cannot extract any triple from the text, or the pattern extraction algorithm fails',
                "original_text": original_text,
                "LLM_output": full_content}
    triples = result#json.dumps(result)
    return {
        "original_text": original_text,
        #"LLM_output": full_content,
        "knowledge_triples": triples #str
    }
'''
def parse_model_output(full_content: str, original_text: str) -> Dict[str, str]:
    #print(full_content)# knowledge triples results
    #full_content = full_content[:10]#test when triple not found, the robust of the code
    """Parse model output. Inputs: full_content, original_text."""
    if full_content is None:# and len(full_content.strip()) == 0:
        return {'error':'LLM output is none',
                "text": original_text,
                "facts": full_content}
    result = find_last_clean_triple_block(full_content)
    if result is None:
        return {'error':'LLM cannot extract any triple from the text, or the pattern extraction algorithm fails',
                "text": original_text,
                "facts": full_content}
    start_kg, end_kg = result#find_last_clean_triple_block(full_content)
    if start_kg < 0 or end_kg > len(full_content):
        return {'error':f'start index or end index wrong. Start_index: {start_kg} End_index: {end_kg} Output Length: len(full_content)',
                "text": original_text,
                "facts": full_content}
    knowledge_triples = full_content[start_kg:end_kg]
    if len(full_content[end_kg:]) !=0:#generate more content after the triples,not normal
        thinking_process = full_content[:start_kg]+"\n<after_triple>\n"+full_content[end_kg:] 
    else:# normal situation
        thinking_process = full_content[:start_kg]
    return {
        "text": original_text,
        #"LLM_output": full_content,
        #"thinking_process": thinking_process,
        "facts": knowledge_triples
    }

# Asynchronous vLLM batch generator.

class VLLMBatchGenerator:
    def __init__(self, base_url: str, model_name: str, think: bool, api_key: str = "EMPTY", max_new_tokens: int = 512, max_concurrency: int = 128, timeout: int = 360):
        """Initialize the object and retain the supplied configuration."""
        self.think = think
        self.url = f"{base_url.rstrip('/')}/v1/completions"
        self.model_name = model_name
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.max_new_tokens = max_new_tokens
        self.max_concurrency = max_concurrency
        self.timeout = timeout
    async def _fetch(self, session: aiohttp.ClientSession, text: str) -> Dict[str, str]:
        """Fetch. Inputs: session, text."""
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TMPL.format(TEXT=text)},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.think   # ✅ disable reasoning
        )
        payload = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": 4096,
            "prompt": prompt,
            "max_tokens": self.max_new_tokens,
            #"messages": [
            #    {"role": "system", "content": SYSTEM},
            #    {"role": "user", "content": USER_TMPL.format(TEXT=text)},
            #]
        }
        try:
            async with session.post(self.url, json=payload, headers=self.headers, timeout=self.timeout) as response:
                if response.status == 200:
                    res_json = await response.json()
                    content = res_json["choices"][0]['text']#["message"]["content"]
                    return parse_model_output(content, text)
                else:
                    return {"original_text": text, "error": f"Status {response.status}"}
        except Exception as e:
            return {"original_text": text, "error": "api_system_error:" + str(e)}

    async def __call__(self, texts: List[str]) -> List[Dict[str, str]]:
        """Execute the asynchronous batch with bounded concurrent requests."""
        connector = aiohttp.TCPConnector(limit=self.max_concurrency) # Maximum number of concurrent connections.
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = [self._fetch(session, text) for text in texts]
            return await asyncio.gather(*tasks)

# Local Transformers generator.

class LocalGenerator:
    def __init__(self, model_path: str, think: bool):
        """Initialize the object and retain the supplied configuration."""
        print(f"Loading local model: {model_path}")
        self.think = think
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        self.pipeline = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)

    def __call__(self, text: str) -> Dict[str, str]:
        """Process the supplied input using the configured model and return the result."""
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_TMPL.format(TEXT=text)}]
        prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.think)
        outputs = self.pipeline(prompt, max_new_tokens=4096, do_sample=False, return_full_text=False)
        return parse_model_output(outputs[0]["generated_text"], text)

# --- Main (Sanity Check) ---

async def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "vllm_batch"], default="local")
    parser.add_argument("--model_path", type=str, default=os.getenv("MODEL_NAME", "Qwen/Qwen3-8B"))
    parser.add_argument("--api_url", type=str, default=os.getenv("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--think", action="store_true", help="control LLM thinking or not")
    args = parser.parse_args()

    sample_texts = [
        "The highest tides occur at the times of equinox; this is the period of maximum danger for those who live and work by the river.  The spring tides of late autumn and early spring are also hazardous.  It is no wonder that the earliest people by the Thames venerated and propitiated the river.\n The general riverscape of the Thames is varied without being in any sense spectacular, the paraphernalia of life ancient and modern clustering around its banks.  It is in large part now a domesticated river, having been tamed and controlled by many generations.  It is in that sense a piece of artifice, with some of its landscape deliberately planned to blend with the course of the water.  It would be possible to write the history of the Thames as a history of a work of art.\n It is a work still in slow progress.  The Thames has taken the same course for ten thousand years, after it had been nudged southward by the glaciation of the last ice age.  The British and Roman earthworks by the Sinodun Hills still border the river, as they did two thousand years before.  Given the destructive power of the moving waters, this is a remarkable fact.  Its level has varied over the millennia--there is a sudden and unexpected rise at the time of the Anglo-Saxon settlement, for example--and the discovery of submerged forests testifies to incidents of overwhelming flood.  Its appearance has of course also altered, having only recently taken the form of a relatively deep and narrow channel, but its persistence and identity through time are an aspect of its power.\n Yet of course every stretch has its own character and atmosphere, and every zone has its own history.  Out of oppositions comes energy, out of contrasts beauty.  There is the overwhelming difference of water within it, varying from the pure freshwater of the source through the brackish zone of estuarial water to the salty water in proximity to the sea.  Given the eddies of the current, in fact, there is rather more salt by the Essex shore than by the Kentish shore.  There are manifest differences between the riverine landscapes of Lechlade and of Battersea, of Henley and of Gravesend; the upriver calm is in marked contrast to the turbulence of the long stretches known as River of London and then London River.  After New Bridge the river becomes wider and deeper, in anticipation of its change.\n",
        "A large language model (LLM) is a language model trained with self-supervised machine learning on a vast amount of text, designed for natural language processing tasks, especially language generation.[1][2] The largest and most capable LLMs are generative pre-trained transformers (GPTs) and provide the core capabilities of modern chatbots. LLMs can be fine-tuned for specific tasks or guided by prompt engineering.[3] These models acquire predictive power regarding syntax, semantics, and ontologies[4] inherent in human language corpora, but they also inherit inaccuracies and biases present in the data they are trained on.[5]",
        "DeepSeek-R1 is a reasoning model that uses reinforcement learning.",
        "All Facts can be viewed and printed from the AACAP website (www.aacap.org).  Facts sheets may not be reproduced, duplicated or posted on any other website without written consent from AACAP.  Organizations are permitted to create links to AACAP's website and specific Facts sheets.  For all questions please contact the AACAP Communications & Marketing Coordinator, ext. 154.\n If you need immediate assistance, please dial 911.\n Copyright © 2012 by the American Academy of Child and Adolescent Psychiatry.\n <|endoftext|>",
        "Discover the cosmos!  Each day a different image or photograph of our fascinating universe is featured, along with a brief explanation written by a professional astronomer.\n 2010 August 12\n Explanation: Each August, as planet Earth swings through dust trailing along the orbit of periodic comet Swift-Tuttle, skygazers can enjoy the Perseid Meteor Shower.  The shower should build to its peak now, best seen from later tonight after moonset, until dawn tomorrow morning when Earth moves through the denser part of the wide dust trail.  But shower meteors have been spotted for many days, like this bright Perseid streaking through skies near Lake Balaton, Hungary on August 8.  In the foreground is the region's Church of St. Andrew ruin, with bright Jupiter dominating the sky to its right.  Two galaxies lie in the background of the wide-angle, 3 frame panorama; our own Milky Way's luminous arc, and the faint smudge of the more distant Andromeda Galaxy just above the ruin's leftmost wall.  If you watch for Perseid meteors tonight, be sure and check out the early evening sky show too, featuring bright planets and a young crescent Moon near the western horizon after sunset.\n Authors & editors:\n Jerry Bonnell (UMCP)\n NASA Official: Phillip Newman Specific rights apply.\n A service of: ASD at NASA / GSFC\n & Michigan Tech.  U.\n <|endoftext|>"
    ]

    print(f"\n--- Testing Mode: {args.mode.upper()} ---")

    if args.mode == "vllm_batch":
        generator = VLLMBatchGenerator(args.api_url, args.model_path, args.think)
        batch_sample_texts = sample_texts * 100
        results = await generator(batch_sample_texts)

        for i,res in enumerate(results[:min(len(results),2)]):
            print(f"##########example {i}##############")
            if "error" in res:
                print(res['error'])
                print(f"\n[Input]:\n {sample_texts[i]}")
                print("\n[Output]:\n")
                print(res.get('LLM_output'))
            else:
                print(f"\n[Input]\n: {sample_texts[i]}")
                #print(f"\n[Output]: {res.get('LLM_output')}")
                #print(f"\n[Thinking]: {res.get('thinking_process')}")
                print("\n[Triples]:\n")
                print(res.get('knowledge_triples').encode().decode())

    else:
        # Single-document example.
        if args.mode == "local":
            generator = LocalGenerator(args.model_path, args.think)
        for i in range(len(sample_texts)):
            res = generator(sample_texts[i])
            if "error" in res:
                print(res['error'])
            else:
                print(f"\n[Input]: {sample_texts[i]}")
                #print(f"\n[Thinking]: {res['thinking_process']}")
                print(f"\n[Triples]:\n{res['knowledge_triples']}")

if __name__ == "__main__":
    asyncio.run(main())
