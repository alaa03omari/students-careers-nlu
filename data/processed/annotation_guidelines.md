# Annotation Guidelines##

## 1. Purpose

These guidelines define a consistent process for annotating messages
in the Students & Careers Assistant dataset.

They ensure that:

- Every message receives the correct intent label.
- Relevant slots are extracted consistently.
- Original text is preserved.
- Annotation decisions follow the same rules.
- Dataset labels remain reliable for model training and evaluation.

## 2. Intent Annotation Rules

Each message must be assigned exactly one intent label.

The selected intent must represent the user's primary goal.

### Available Intents

| Intent                  | Description                                                            |
| ----------------------- | ---------------------------------------------------------------------- |
| compare_paths           | Comparing at least two academic majors, job titles, or industries.    |
| ask_admission_score     | Asking about admission averages or eligibility.                        |
| ask_salary              | Asking about the salary of a specific job or profession.               |
| ask_university_info     | Asking for general information about a university.                     |
| ask_tuition_fees        | Asking about tuition fees or study costs.                              |
| ask_scholarship         | Asking about scholarships or financial aid.                            |
| ask_job_requirements    | Asking about qualifications or skills required for a job.              |
| ask_career_path         | Asking about the steps needed to reach a career.                       |
| ask_university_location | Asking where a university is located.                                  |
| ask_major_courses       | Asking about courses or study plans of a major.                        |
| ask_job_opportunities   | Asking about job opportunities related to a field, major, or industry. |
| out_of_scope            | Messages unrelated to education, universities, jobs, or careers.       |

### compare_paths Annotation Rules

1. Use compare_paths when the user explicitly compares at least two distinct entities.
2. The compared entities may be:
   - Two academic majors.
   - Two job titles or professions.
   - One academic major and one job title.
   - Two industries.
   - One industry and one job title.
   - One industry and one academic major.

The supported comparison type labels and exact slot requirements are:

| Comparison type     | Required slots                                |
| ------------------- | --------------------------------------------- |
| major_major         | 2 major slots                                 |
| job_job             | 2 job_title slots                             |
| major_job           | 1 major slot + 1 job_title slot               |
| industry_industry   | 2 industry slots                              |
| industry_job        | 1 industry slot + 1 job_title slot            |
| industry_major      | 1 industry slot + 1 major slot                |

3. Extract each entity using its correct slot type.
4. Never annotate a job title as a major or a major as a job title.
5. Do not infer an academic major from a mentioned job title during annotation.
6. Do not use compare_paths when the user only asks about one entity.
7. The comparison may involve salary, courses, difficulty, educational requirements, or career opportunities.

Examples:

- "شو الفرق بين المحاسبة وهندسة البرمجيات؟"
  - Intent: compare_paths
  - Slots: major = المحاسبة, major = هندسة البرمجيات

- "شو الفرق بين المحاسب ومهندس البرمجيات؟"
  - Intent: compare_paths
  - Slots: job_title = المحاسب, job_title = مهندس البرمجيات

- "قارن بين المحاسبة ومهنة مهندس البرمجيات"
  - Intent: compare_paths
  - Slots: major = المحاسبة, job_title = مهندس البرمجيات

- "شو الفرق بين قطاع البنوك وقطاع التكنولوجيا؟"
  - Intent: compare_paths
  - Slots: industry = قطاع البنوك, industry = قطاع التكنولوجيا

- "شو الفرق بين قطاع البنوك ومهنة المحاسب؟"
  - Intent: compare_paths
  - Slots: industry = قطاع البنوك, job_title = المحاسب

- "شو الفرق بين قطاع التكنولوجيا وتخصص هندسة البرمجيات؟"
  - Intent: compare_paths
  - Slots: industry = قطاع التكنولوجيا, major = هندسة البرمجيات

### General Intent Rules

1. Choose the intent based on the user's primary goal, not isolated keywords.
2. Do not infer an intent that is not supported by the message.
3. If a message contains multiple requests, annotate the primary request.
4. Preserve the distinction between asking about an academic program and asking about a profession.

## 3. Slot Annotation Rules

Extract a slot only when its value is explicitly present in the message.

### Available Slots

| Slot           | Description                                            |
| -------------- | ------------------------------------------------------ |
| major          | University major or field of study.                    |
| university     | Name of a university or educational institution.       |
| city           | City mentioned in the message.                         |
| job_title      | Name of a profession or job role.                      |
| degree_level   | Academic degree level, such as Bachelor's or Master's. |
| admission_year | Year for which the user is asking about admission.     |
| country        | Country mentioned in the message.                      |
| industry       | Industry or business sector.                           |

### Distinguishing Entity Types

The three entity types below must remain distinct:

| Slot      | Represents                             | Examples                                   |
| --------- | -------------------------------------- | ------------------------------------------ |
| major     | An academic program or field of study. | المحاسبة، هندسة البرمجيات، الطب            |
| job_title | A profession or occupational role.     | المحاسب، مهندس البرمجيات، الطبيب           |
| industry  | An economic or business sector.        | التكنولوجيا، الرعاية الصحية، القطاع المالي |

Important rules:

1. Annotate the entity according to what the user actually mentioned.
2. Do not convert a job title into a major during slot annotation.
3. Do not convert a major into a job title.
4. Do not infer missing entities.
5. A job title may be related to one or more academic majors.
6. Relationships between job titles and majors belong to a separate Entity Resolution layer, not the NLU slot annotation process.
7. If an entity is ambiguous, preserve the explicitly mentioned value and let the downstream system handle clarification when necessary.

### Annotation Rules

1. Extract only explicitly mentioned information.
2. Do not invent or assume missing slot values.
3. A message may contain multiple slot types.
4. A message may contain repeated slots of the same type.
5. A message may contain no slots.
6. Preserve the original message in the `text` field.
7. Store each slot value exactly as it appears in `normalized_text`.
8. The final approved record contains:
   - `id`
   - `text`
   - `normalized_text`
   - `language`
   - `intent`
   - `slots`
   - `split`
9. Each slot contains:
   - `name`
   - `value`
   - `start`
   - `end`
10. The `start` and `end` offsets refer to character positions in `normalized_text`.
11. `start` is inclusive and `end` is exclusive.

## 4. Language Annotation Rules

Each message must be assigned exactly one language category.

| Language         | Description                                          | Example                                             |
| ---------------- | ---------------------------------------------------- | --------------------------------------------------- |
| jordanian_arabic | Jordanian colloquial Arabic.                         | بدي أدرس هندسة البرمجيات                            |
| formal_arabic    | Modern Standard Arabic.                              | أود معرفة شروط القبول                               |
| code_switching   | A mixture of Arabic and English in the same message. | بدي أدرس Software Engineering                       |
| arabizi          | Arabic written using Latin characters.              | biddi a2aren ben el mo7asabeh w el tasweeq         |
| english          | Messages written entirely in English.                | What is the admission average for Computer Science? |

### Annotation Rules

1. Classify the message based on its dominant language style.
2. Use code_switching when Arabic and English are meaningfully mixed.
3. Use arabizi when Arabic words are written using Latin characters only.
   - The text must contain no Arabic script.
   - It must contain Latin letters.
   - It must contain at least two recognized Arabic transliteration markers.
   - Numbers are allowed but are not mandatory.
4. Use english when the message is entirely in English.
5. Do not translate or rewrite the original message.
6. Preserve English technical terms written in Arabic letters.
7. English technical terms written using Arabic letters are treated as code-switching when used within an Arabic message.

## 5. Legacy BIO Tagging Representation

BIO tagging is a legacy representation and is not the current dataset format.
The current schema uses offset-based slots with `start` and `end` fields.

The BIO scheme below is retained only for historical reference.

### BIO Labels

- B-{SLOT}: Beginning of a slot.
- I-{SLOT}: Inside a slot.
- O: Token outside any slot.

### Annotation Rules

1. The first token of a slot receives a B- label.
2. Remaining tokens of the same slot receive I- labels.
3. Tokens outside all slots receive O.
4. Each slot must use its corresponding slot type.
5. Consecutive slots must start with a new B- label.
6. Do not assign slot labels to information that is not explicitly mentioned.
7. Use O for messages or tokens that do not contain slot information.

### Available BIO Labels

For the 8 slot types, the dataset uses 17 labels:

- O
- B-MAJOR / I-MAJOR
- B-UNIVERSITY / I-UNIVERSITY
- B-CITY / I-CITY
- B-JOB_TITLE / I-JOB_TITLE
- B-DEGREE_LEVEL / I-DEGREE_LEVEL
- B-ADMISSION_YEAR / I-ADMISSION_YEAR
- B-COUNTRY / I-COUNTRY
- B-INDUSTRY / I-INDUSTRY

## 6. Annotation Examples

### Example 1: Jordanian Arabic

Text:
شو مواد هندسة البرمجيات؟

Intent:
ask_major_courses

Language:
jordanian_arabic

Slots:

- major: هندسة البرمجيات

### Example 2: Code-Switching

Text:
كم راتب Software Engineer بالأردن؟

Intent:
ask_salary

Language:
code_switching

Slots:

- job_title: Software Engineer
- country: الاردن

### Example 3: Formal Arabic

Text:
كم معدل القبول لتخصص علوم الحاسوب؟

Intent:
ask_admission_score

Language:
formal_arabic

Slots:

- major: علوم الحاسوب

### Example 4: Arabizi

Text:
biddi a2aren ben el mo7asabeh w el tasweeq

Intent:
compare_paths

Language:
arabizi

Slots:

- major: el mo7asabeh
- major: el tasweeq

### Example 5: Out of Scope

Text:
كيف أطبخ المقلوبة؟

Intent:
out_of_scope

Language:
jordanian_arabic

Slots:

- None

## 7. Dataset Generation and Quality Control

### Dataset Size

The target dataset contains 2,016 messages across 12 intents.

Each intent should contain 168 messages to maintain balanced intent distribution.

### Language Distribution

Each intent should contain the following language distribution:

- Jordanian Arabic: 67 messages
- Formal Arabic: 34 messages
- Code-Switching: 34 messages
- Arabizi: 17 messages
- English: 16 messages

Across all 12 intents, the target totals are:

- Jordanian Arabic: 804 messages
- Formal Arabic: 408 messages
- Code-Switching: 408 messages
- Arabizi: 204 messages
- English: 192 messages

Language distribution should remain balanced across intents.

### Dataset Splitting

The dataset will be divided into:

- Training: 70% (1,404 messages)
- Validation: 15% (300 messages)
- Test: 15% (312 messages)

Use stratified splitting to preserve intent and language distributions.

#### Split Allocation by Language

For each intent (168 messages), the split allocation is:

| Language         |   Train | Validation |   Test |   Total |
| ---------------- | ------: | ---------: | -----: | ------: |
| Jordanian Arabic |      47 |         10 |     10 |      67 |
| Formal Arabic    |      24 |          5 |      5 |      34 |
| Code-Switching   |      24 |          5 |      5 |      34 |
| Arabizi          |      12 |          2 |      3 |      17 |
| English          |      10 |          3 |      3 |      16 |
| **Total**        | **117** |     **25** | **26** | **168** |

This allocation is repeated across all 12 intents, producing:

- Train: 1,404 messages
- Validation: 300 messages
- Test: 312 messages

The test set must remain isolated from model training, prompt examples, and model development decisions.

### Generation Strategy

Use AI-assisted generation followed by human review.

Generated messages must be reviewed for:

- Correct intent labels.
- Accurate slot annotations.
- Correct language categories.
- Natural and diverse phrasing.

AI-generated annotations must not be accepted without review.

### Data Quality and Leakage Prevention

1. Detect exact duplicate messages.
2. Review near-duplicate messages.
3. Prevent messages from appearing across different splits.
4. Keep the test set independent from training and few-shot examples.
5. Never use test messages for model training.
6. Document annotation corrections and dataset changes.
