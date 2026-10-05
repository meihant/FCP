# Annotation Guidelines

These guidelines reproduce the paper's Annotation Guidelines appendix in
Markdown, including its rules and examples. For the released data layout,
majority-vote protocol, and evaluation commands, see the
[triple-quality README](../README.md).

## Task Description

Your task is to extract atomic factual triples from the document.

## General Rules: Faithfulness, Coverage, and Atomicity

### 1. Faithfulness

Every extracted triple must be directly supported by the passage.

If the passage conflicts with real-world knowledge, follow the passage rather
than external knowledge.

Example input:

> Paris is the capital of France.

Incorrect output:

```text
[Start]Paris[Mid-SR]located_in[Mid-RO]Europe[End]
```

Reason: Europe is not explicitly mentioned in the passage.

### 2. Maximum Coverage

Extract as much explicitly stated factual information as possible, including:

- attributes
- capabilities
- ownership
- composition
- temporal relations
- spatial relations
- causal relations

The extracted triples should preserve the factual content of the original
passage as completely as possible.

### 3. Atomicity

Each triple must express exactly ONE independent fact.

Split sentences containing multiple facts into multiple triples.
Split listed items into separate triples.

Subjects and objects should not combine multiple independent items with "and"
or "or".

Example input:

> Smartphones use lithium-ion batteries and OLED displays.

Incorrect output:

```text
[Start]smartphone[Mid-SR]uses[Mid-RO]lithium-ion battery and OLED display[End]
```

Correct output:

```text
[Start]smartphone[Mid-SR]uses[Mid-RO]lithium-ion battery[End]
[Start]smartphone[Mid-SR]uses[Mid-RO]OLED display[End]
```

### 4. Deduplication

Triples with the same meaning should appear only once.

## Rules for Subject and Object

### 1. Concise

Subjects and objects should be concise noun phrases rather than complete
sentences.

Correct:

```text
large language model
```

Incorrect:

```text
large language model is a powerful tool
```

### 2. Domination

Read the full passage before extracting triples. Identify the dominant entities
in the passage and preferentially use them as subjects when appropriate.

Example input:

```text
Average life span in the wild: 12 years
Size: 21 in (50 cm)
Weight: 14.4 oz (408 g)
Did you know? Chameleons don't change colors to match their surroundings.
```

Output:

```text
[Start]Chameleons[Mid-SR]has_average_life_span[Mid-RO]12 years in the wild[End]
[Start]Chameleons[Mid-SR]has_size[Mid-RO]21 in (50 cm)[End]
[Start]Chameleons[Mid-SR]has_weight[Mid-RO]14.4 oz (408 g)[End]
[Start]Chameleons[Mid-SR]does_not_change[Mid-RO]colors to match surroundings[End]
```

### 3. Self-Contained

Subjects and objects should be self-contained. Retain essential modifiers such
as adjectives, possessives, and prepositional phrases when they are necessary
to preserve the original meaning.

Example input:

> Overwork is harmful to health. The symptom is drowsiness.

Output:

```text
[Start]overwork[Mid-SR]is_harmful_to[Mid-RO]health[End]
[Start]symptom of overwork[Mid-SR]is[Mid-RO]drowsiness[End]
```

### 4. Referential Resolution

Do not use pronouns such as "it", "they", "this", "these", or "those" as subjects
or objects.

Replace references with the specific entity or concept they refer to.

Example input:

> GPT was developed by OpenAI. It generates text.

Output:

```text
[Start]generative pre-trained transformer[Mid-SR]developed_by[Mid-RO]OpenAI[End]
[Start]generative pre-trained transformer[Mid-SR]generates[Mid-RO]text[End]
```

Example input:

> John is a good teacher. His students love him.

Output:

```text
[Start]John[Mid-SR]is_a[Mid-RO]good teacher[End]
[Start]John's students[Mid-SR]love[Mid-RO]John[End]
```

### 5. Consistency

If the same entity appears multiple times in the passage, use the same canonical
phrase every time.

Do not switch between paraphrases.

Incorrect:

```text
[Start]May's family[Mid-SR]has_member[Mid-RO]May[End]
[Start]the family of May[Mid-SR]lives_in[Mid-RO]New York[End]
```

Correct:

```text
[Start]May's family[Mid-SR]has_member[Mid-RO]May[End]
[Start]May's family[Mid-SR]lives_in[Mid-RO]New York[End]
```

## Rules for Relation

### 1. Concise

Relations should:

- use snake_case
- be verb-based
- express clear semantics
- remain concise

Examples:

```text
is_a
instance_of
developed_by
trained_on
has_capability
part_of
located_in
causes
produces
```

### 2. Consistency

Use the same canonical relation for semantically equivalent relations.

Do not alternate between unnecessary paraphrases.

Incorrect:

```text
[Start]mental illness[Mid-SR]has_symptom[Mid-RO]hallucination[End]
[Start]mental illness[Mid-SR]has_sign[Mid-RO]hallucination[End]
```

Correct:

```text
[Start]mental illness[Mid-SR]has_sign[Mid-RO]hallucination[End]
```

## Special Cases

### 1. Negation and Uncertainty

Do not put "no", "not", or uncertainty markers such as "likely" inside subjects
or objects when they describe the factual relation.

Represent negation or uncertainty through the relation.

Example input:

> LLMs do not have feelings.

Output:

```text
[Start]large language model[Mid-SR]has_no[Mid-RO]feelings[End]
```

Example input:

> The world traveler and explorer Marco Polo was born in 1254, most probably on
> the island of Korcula.

Output:

```text
[Start]Marco Polo[Mid-SR]place_of_birth_most_probably[Mid-RO]island of Korcula[End]
```

### 2. Conditional Statements

For conditional facts introduced by expressions such as "if" or "when", preserve
the condition by incorporating it into the subject or object.

Example input:

> If water reaches 100 degrees C, it boils.

Output:

```text
[Start]water at 100 degrees C[Mid-SR]undergoes[Mid-RO]boiling[End]
```

### 3. N-ary Relations

For facts involving multiple entities, times, locations, or other arguments,
decompose the statement into atomic relations while preserving the original
meaning.

Example input:

> OpenAI released GPT-4 in 2023.

Output:

```text
[Start]OpenAI[Mid-SR]releases[Mid-RO]GPT-4[End]
[Start]GPT-4[Mid-SR]date_of_release[Mid-RO]2023[End]
```

Example input:

> The American magazine In Style has included Croatia on its list of seven top
> world destinations.

Output:

```text
[Start]In Style[Mid-SR]is_a[Mid-RO]American magazine[End]
[Start]In Style[Mid-SR]published[Mid-RO]the list of seven top world destinations[End]
[Start]Croatia[Mid-SR]is_included_in[Mid-RO]the list of seven top world destinations[End]
```
