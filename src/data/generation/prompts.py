import json


LANGUAGE_RULES = {
    "jordanian_arabic": """
Write in authentic, natural Jordanian colloquial Arabic.
Sound like a real university student in Jordan.

STYLE:
- Use natural Jordanian expressions: شو، بدي، كيف، وين،
  قديش، أي واحد، أحسن، أكثر، بقدر.
- Use natural Jordanian sentence structure.
- Vary between direct questions and conversational requests.
- Keep the message simple and realistic.

STRICTLY AVOID:
- Non-Jordanian expressions such as: شن، شنو.
- Artificial expressions such as: شن هيك، قديش بدي أعرف.
- Awkward combinations of unrelated question words.
- Formal MSA structures such as: أود الاستفسار، أرجو تزويدي.
- Translating English phrases word-for-word into Arabic.

NATURAL EXAMPLES:
- شو الفرق بين هندسة البرمجيات وعلوم الحاسوب؟
- بدي أقارن بين المحاسبة والتسويق من ناحية فرص الشغل.
- أي تخصص أحسن إذا حاب أشتغل بمجال التكنولوجيا؟
- شو الفرق بين شغل المحاسب وقطاع البنوك؟
- كيف بتختلف فرص الشغل بقطاع الصحة عن قطاع التعليم؟

Do not copy these examples repeatedly.
Generate natural variations, not random combinations of keywords.
""",

    "formal_arabic": """
Write entirely in grammatically correct Modern Standard Arabic.

STYLE:
- Use clear, natural formal Arabic.
- Use appropriate academic and professional vocabulary.
- Avoid colloquial expressions such as: شو، بدي، قديش، وين.
- Avoid unnecessarily complicated or excessively formal sentences.

EXAMPLES:
- ما الفرق بين تخصص هندسة البرمجيات وعلوم الحاسوب؟
- أريد مقارنة تخصص المحاسبة بتخصص التسويق من حيث فرص العمل.
- ما الفرق بين مهنة المحاسب والقطاع المصرفي؟
- كيف تختلف فرص العمل في قطاع الصحة عن قطاع التعليم؟
""",

    "code_switching": """
Write a natural Arabic-English code-switched message.

STRICT REQUIREMENTS:
- The message must contain both Arabic and English.
- Use natural Arabic sentence structure.
- Include meaningful English academic, career, or industry terms.
- Write English terms using Latin characters.
- Do not translate English terms awkwardly into Arabic.
- Do not use annotation labels as literal prefixes.

NEVER write artificial phrases such as:
- Industry of Healthcare
- Job Title Software Engineer
- Major in Computer Science
- Industry Banking

Prefer natural expressions where English names appear directly.

NATURAL EXAMPLES:
- شو الفرق بين Computer Science وSoftware Engineering؟
- بدي أقارن بين Accounting وMarketing من ناحية فرص الشغل.
- شو الفرق بين Banking وInvestment Banking؟
- كيف فرص الشغل بقطاع Healthcare مقارنة بقطاع Education؟
- أي أحسن أدرس Business Administration ولا Finance؟

Do not make the entire message English or Arabic.
Do not insert English words randomly just to satisfy code-switching.
""",

    "arabizi": """
Write natural Jordanian Arabic using Latin characters
and commonly accepted Arabizi spelling.

STRICT REQUIREMENTS:
- Use Latin characters only. Never use Arabic script.
- Use recognizable Jordanian expressions.
- Use common Arabizi conventions consistently.
- Common examples: 2 for ء, 3 for ع, 5 or 7' for خ,
  7 for ح, 6 for ط.
- English academic and career terms may appear naturally.
- Keep the sentence understandable to a Jordanian speaker.

NATURAL EXAMPLES:
- shu el fare2 ben handaset el barmajeeyat w 3elom el 7asoub?
- biddi a2aren ben el mo7asabeh w el tasweeq min na7yet foras el shoghol.
- ay wa7ad a7san: accounting wala marketing?
- shu el fare2 ben el banking w el healthcare?
- keef foras el shoghol bel technology moqaraneh bel education?

STRICTLY AVOID:
- Random or unreadable transliterations.
- Mixing Arabic script with Latin characters.
- Artificial labels such as industry el or job title el.
- English sentence structures with a few Arabic words inserted.
- Misspelled or invented words.

Every message must sound like something a Jordanian
student could naturally type in a chat.
""",

    "english": """
Write entirely in natural English.

REQUIREMENTS:
- Use natural English sentence structure.
- Do not include Arabic words or Arabic script.
- Do not transliterate Arabic expressions.
- Write like a real student asking an education or career question.

EXAMPLES:
- What is the difference between Computer Science and Software Engineering?
- Which is better for job opportunities, Accounting or Marketing?
- How does working in Banking differ from being an Accountant?
- What are the career opportunities in Healthcare compared with Education?
""",
}


COMPARISON_TYPE_RULES = {
    "major_major": """
Compare TWO distinct academic majors.
- Both entities must be academic programs or fields of study.
- Annotate both entities using separate major slots.
- Do not annotate either entity as job_title or industry.

Examples:
- هندسة البرمجيات وعلوم الحاسوب
- المحاسبة والتسويق
- Computer Science and Information Technology
""",

    "job_job": """
Compare TWO distinct professions or job titles.
- Both entities must be actual occupations.
- Annotate both entities using separate job_title slots.
- Do not annotate either entity as major or industry.

Examples:
- المحاسب ومحلل البيانات
- الطبيب والصيدلي
- Software Engineer and Data Analyst
""",

    "major_job": """
Compare ONE academic major and ONE profession.
- The academic program must use a major slot.
- The occupation must use a job_title slot.
- Do not confuse studying a subject with working in a profession.

Examples:
- تخصص المحاسبة ومهنة المحاسب
- هندسة البرمجيات ومهندس البرمجيات
- Computer Science and Software Engineer
""",

    "industry_industry": """
Compare TWO distinct industries or economic sectors.
- Both entities must represent sectors of the economy.
- Annotate both entities using separate industry slots.
- Do not use job_title or major slots.

Examples:
- قطاع التكنولوجيا وقطاع الرعاية الصحية
- القطاع المصرفي وقطاع التعليم
- Technology and Healthcare
""",

    "industry_job": """
Compare ONE industry and ONE profession.
- The industry must use an industry slot.
- The occupation must use a job_title slot.
- An industry is a sector, not a company, facility, or job.

Examples:
- قطاع البنوك ومهنة المحاسب
- قطاع الرعاية الصحية والطبيب
- Banking and Investment Banker
""",

    "industry_major": """
Compare ONE industry and ONE academic major.
- The industry must use an industry slot.
- The academic program must use a major slot.
- Do not annotate the industry as a major or vice versa.

Examples:
- قطاع البناء وتخصص الهندسة المدنية
- قطاع التكنولوجيا وتخصص هندسة البرمجيات
- Healthcare and Medicine
""",
}

def build_generation_prompt(
    intent: str,
    language: str,
    count: int,
    existing_examples: list[str] | None = None,
    comparison_type: str | None = None,
) -> str:

    if language not in LANGUAGE_RULES:
        raise ValueError(f"Unsupported language: {language}")

    existing_examples = existing_examples or []

    examples_text = json.dumps(
        existing_examples,
        ensure_ascii=False,
        indent=2
    )

    language_instructions = LANGUAGE_RULES[language]

    if comparison_type is not None:
        if intent != "compare_paths":
            raise ValueError(
                "comparison_type can only be used with compare_paths."
            )

        if comparison_type not in COMPARISON_TYPE_RULES:
            raise ValueError(
                f"Unsupported comparison type: {comparison_type}"
            )

        comparison_instructions = COMPARISON_TYPE_RULES[comparison_type]
    else:
        comparison_instructions = ""

    return f"""
You are an expert multilingual NLP dataset generator
and annotation specialist.

TASK:
Generate exactly {count} NEW user messages for a
Students and Careers Assistant NLU dataset.

INTENT:
{intent}

REQUIRED LANGUAGE:
{language}

LANGUAGE-SPECIFIC INSTRUCTIONS:
{language_instructions}

COMPARISON TYPE:
{comparison_type or "Not applicable"}

COMPARISON TYPE INSTRUCTIONS:
{comparison_instructions}
SUPPORTED INTENTS:
- compare_paths
- ask_admission_score
- ask_salary
- ask_university_info
- ask_tuition_fees
- ask_scholarship
- ask_job_requirements
- ask_career_path
- ask_university_location
- ask_major_courses
- ask_job_opportunities
- out_of_scope

SUPPORTED SLOTS:
- major
- university
- city
- job_title
- degree_level
- admission_year
- country
- industry

INTENT RULES:
1. Every message must clearly express the requested intent.
2. Do not generate a different intent.
3. compare_paths requires a direct comparison between
   at least TWO explicitly mentioned, distinct entities.
4. The comparison must match the requested comparison type.
5. Never confuse an academic major, profession, or industry.
6. Do not infer an entity type from another entity type.
7. Mentioning two entities without comparing them is insufficient.
8. Do not generate questions that merely ask about one entity.

DATA QUALITY RULES:
1. Generate natural and realistic student messages.
2. Follow the requested language style strictly.
3. Avoid unnatural, translated, or grammatically incorrect phrases.
4. Vary sentence structures and vocabulary.
5. Do not produce minor variations of the same sentence.
6. Do not repeat any existing message.
7. Use only supported slot types.
8. A message may contain zero or multiple slots.
9. Do not invent slot values absent from the message.
10. Return slot values exactly as written in the message.
11. Every slot value MUST be an exact, contiguous substring
    of the original message.
12. Preserve exact spelling, capitalization, and characters.
13. Never translate, normalize, or rewrite slot values.
14. Do not infer slots that are not explicitly mentioned.
15. Before returning JSON, verify every slot value against
    the original message.
16. Annotation labels such as major, job_title, and industry
    are internal labels. Never insert them artificially
    into natural user messages.

COMPARISON TYPE REQUIREMENTS:
{comparison_instructions}

EXISTING MESSAGES TO AVOID:
{examples_text}

OUTPUT FORMAT:
Return ONLY a valid JSON object:

{{
    "examples": [
        {{
            "text": "message text",
            "intent": "{intent}",
            "language": "{language}",
            "slots": [
                {{
                    "name": "major",
                    "value": "Computer Science"
                }}
            ]
        }}
    ]
}}

Generate exactly {count} examples.

Do not include markdown, explanations, comments,
or thinking text.
"""