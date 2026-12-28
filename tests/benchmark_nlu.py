"""Independent 114-case synthetic NLU regression benchmark (NOT human Gold).

Run explicitly: python -m tests.benchmark_nlu [--limit N] [--out path.json]
"""
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from time import perf_counter
from unittest.mock import patch

import requests

from src.api.careers import EXTRACTION_PROMPT, SEMANTIC_PROMPT, qwen


def _case(
    cid,
    category,
    text,
    *,
    intents,
    dialogue_acts=None,
    segments=None,
    slots=(),
    emotions=("neutral",),
    language="arabic",
    dialect=None,
    script_style="arabic_script",
    orthography=None,
):
    return {
        "id": cid,
        "category": category,
        "text": text,
        "expected": {
            "intents": list(intents),
            "dialogue_acts": list(dialogue_acts) if dialogue_acts else None,
            "segments": list(segments) if segments else None,
            "slots": [list(s) for s in slots],  # [name, value, segment_id]
            "emotions": list(emotions),
            "language": language,
            "dialect": dialect,
            "script_style": script_style,
            "orthography": orthography,
        },
    }


BENCHMARK_CASES = (
    # 1. Multi-intent (10)
    _case("mi-01", "multi_intent", "كم رسوم الطب في جامعة مؤتة وما هي مواده؟",
          intents=["ask_tuition_fees", "ask_major_courses"],
          slots=[("major", "الطب", None), ("university", "جامعة مؤتة", None)],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("mi-02", "multi_intent", "أين تقع جامعة الملك سعود وكم معدل قبول الهندسة",
          intents=["ask_university_location", "ask_admission_score"],
          slots=[("university", "جامعة الملك سعود", "s1"), ("major", "الهندسة", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("mi-03", "multi_intent", "كم راتب المحلل المالي وما المؤهلات المطلوبة للوظيفة؟",
          intents=["ask_salary", "ask_job_requirements"],
          slots=[("job_title", "المحلل المالي", None)],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("mi-04", "multi_intent", "هل توجد منح لدراسة الفيزياء؟ وكيف أبدأ في مسار البحث العلمي؟",
          intents=["ask_scholarship", "ask_career_path"],
          slots=[("major", "الفيزياء", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("mi-05", "multi_intent", "What is the tuition for Pharmacy at McGill University and where is it located?",
          intents=["ask_tuition_fees", "ask_university_location"],
          slots=[("major", "Pharmacy", "s1"), ("university", "McGill University", None)],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("mi-06", "multi_intent", "أعطني معلومات عن جامعة الشارقة وكم تبلغ رسوم البكالوريوس فيها",
          intents=["ask_university_info", "ask_tuition_fees"],
          slots=[("university", "جامعة الشارقة", None), ("degree_level", "البكالوريوس", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("mi-07", "multi_intent", "ما فرص العمل في قطاع الاتصالات وما هو متوسط الرواتب؟",
          intents=["ask_job_opportunities", "ask_salary"],
          slots=[("industry", "الاتصالات", None)],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("mi-08", "multi_intent", "قارن لي بين الطب والصيدلة من حيث الدراسة، ثم أخبرني بمعدل قبول الصيدلة.",
          intents=["compare_paths", "ask_admission_score"],
          slots=[("major", "الطب", "s1"), ("major", "الصيدلة", "s1"), ("major", "الصيدلة", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("mi-09", "multi_intent", "شو شروط وظيفة مدقق حسابات ووين بلاقي شغل في دبي؟",
          intents=["ask_job_requirements", "ask_job_opportunities"],
          slots=[("job_title", "مدقق حسابات", "s1"), ("city", "دبي", "s2")],
          language="arabic", script_style="arabic_script", orthography="informal_arabic"),
    _case("mi-10", "multi_intent", "Tell me about Oxford University admission and also compare Economics and Law.",
          intents=["ask_university_info", "compare_paths"],
          slots=[("university", "Oxford University", "s1"), ("major", "Economics", "s2"), ("major", "Law", "s2")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),

    # 2. Repeated intents (8)
    _case("ri-01", "repeated_intent", "كم راتب المبرمج؟ وكم راتب مدير المشاريع؟",
          intents=["ask_salary", "ask_salary"],
          slots=[("job_title", "المبرمج", "s1"), ("job_title", "مدير المشاريع", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("ri-02", "repeated_intent", "أين تقع جامعة البلقاء التطبيقية؟ وأين تقع جامعة مؤتة؟",
          intents=["ask_university_location", "ask_university_location"],
          slots=[("university", "جامعة البلقاء التطبيقية", "s1"), ("university", "جامعة مؤتة", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("ri-03", "repeated_intent", "كم رسوم الهندسة الميكانيكية؟ وكم رسوم الهندسة الكهربائية؟",
          intents=["ask_tuition_fees", "ask_tuition_fees"],
          slots=[("major", "الهندسة الميكانيكية", "s1"), ("major", "الهندسة الكهربائية", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("ri-04", "repeated_intent", "What are the courses for Biology? What are the courses for Chemistry?",
          intents=["ask_major_courses", "ask_major_courses"],
          slots=[("major", "Biology", "s1"), ("major", "Chemistry", "s2")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("ri-05", "repeated_intent", "ما معدل قبول الطب؟ وما معدل قبول طب الأسنان؟",
          intents=["ask_admission_score", "ask_admission_score"],
          slots=[("major", "الطب", "s1"), ("major", "طب الأسنان", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("ri-06", "repeated_intent", "هل هناك منح في ألمانيا؟ وهل هناك منح في فرنسا؟",
          intents=["ask_scholarship", "ask_scholarship"],
          slots=[("country", "ألمانيا", "s1"), ("country", "فرنسا", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("ri-07", "repeated_intent", "How much does a dentist earn and how much does a surgeon earn?",
          intents=["ask_salary", "ask_salary"],
          slots=[("job_title", "dentist", "s1"), ("job_title", "surgeon", "s2")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("ri-08", "repeated_intent", "ما متطلبات وظيفة مترجم؟ وما متطلبات وظيفة محرر صحفي؟",
          intents=["ask_job_requirements", "ask_job_requirements"],
          slots=[("job_title", "مترجم", "s1"), ("job_title", "محرر صحفي", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),

    # 3. no_task (10)
    _case("nt-01", "no_task", "السلام عليكم ورحمة الله وبركاته",
          intents=["no_task"], dialogue_acts=["greeting"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("nt-02", "no_task", "شكرًا جزيلًا على وقتك.",
          intents=["no_task"], dialogue_acts=["thanks"], emotions=["gratitude"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("nt-03", "no_task", "مع السلامة، بالتوفيق.",
          intents=["no_task"], dialogue_acts=["farewell"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("nt-04", "no_task", "أفكر في دراسة الكيمياء هذا العام.",
          intents=["no_task"], dialogue_acts=["statement"],
          slots=[("major", "الكيمياء", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("nt-05", "no_task", "تم قبول أخي في جامعة قطر وهو سعيد جدًا.",
          intents=["no_task"], dialogue_acts=["statement"],
          slots=[("university", "جامعة قطر", "s1")],
          emotions=["excitement"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("nt-06", "no_task", "I am just browsing options between Finance and Marketing for now.",
          intents=["no_task"], dialogue_acts=["statement"],
          slots=[("major", "Finance", "s1"), ("major", "Marketing", "s1")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("nt-07", "no_task", "آسف على الإزعاج.",
          intents=["no_task"], dialogue_acts=["apology"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("nt-08", "no_task", "أعمل حاليًا محاسبًا في شركة في عمّان.",
          intents=["no_task"], dialogue_acts=["statement"],
          slots=[("job_title", "محاسبًا", "s1"), ("city", "عمّان", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("nt-09", "no_task", "لا أريد مساعدة الآن، فقط أخبرك أنني تخرجت.",
          intents=["no_task"], dialogue_acts=["statement"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("nt-10", "no_task", "Hello! Have a nice evening.",
          intents=["no_task"],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),

    # 4. out_of_scope (8)
    _case("oos-01", "out_of_scope", "اكتب لي وصفة لتحضير المنسف.",
          intents=["out_of_scope"], dialogue_acts=["request"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("oos-02", "out_of_scope", "ما حالة الطقس غدًا في العقبة؟",
          intents=["out_of_scope"], dialogue_acts=["question"],
          slots=[("city", "العقبة", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("oos-03", "out_of_scope", "Please book a flight to Istanbul for Friday.",
          intents=["out_of_scope"], dialogue_acts=["request"],
          slots=[("city", "Istanbul", "s1")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("oos-04", "out_of_scope", "أصلح لي كود بايثون التالي.",
          intents=["out_of_scope"], dialogue_acts=["request"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("oos-05", "out_of_scope", "كم سعر تذكرة القطار؟ وكم رسوم جامعة النجاح؟",
          intents=["out_of_scope", "ask_tuition_fees"],
          slots=[("university", "جامعة النجاح", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("oos-06", "out_of_scope", "Send an email to my doctor.",
          intents=["out_of_scope"], dialogue_acts=["request"],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("oos-07", "out_of_scope", "ترجم هذه الفقرة إلى الفرنسية.",
          intents=["out_of_scope"], dialogue_acts=["request"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("oos-08", "out_of_scope", "أريد تغيير كلمة مرور بريدي الإلكتروني.",
          intents=["out_of_scope"], dialogue_acts=["request"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),

    # 5. Arabic clitics & surface forms (10)
    _case("cl-01", "arabic_clitics", "ما معدل القبول للذكاء الاصطناعي؟",
          intents=["ask_admission_score"],
          slots=[("major", "للذكاء الاصطناعي", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-02", "arabic_clitics", "هل تنصحني بالطب؟",
          intents=["ask_career_path"],
          slots=[("major", "الطب", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-03", "arabic_clitics", "قارن بين العمارة والهندسة الصناعية.",
          intents=["compare_paths"],
          slots=[("major", "العمارة", "s1"), ("major", "الهندسة الصناعية", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-04", "arabic_clitics", "أريد معلومات عن القبول من الجامعة الأردنية.",
          intents=["ask_university_info"],
          slots=[("university", "الجامعة الأردنية", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-05", "arabic_clitics", "ما فرص العمل في عمّان؟",
          intents=["ask_job_opportunities"],
          slots=[("city", "عمّان", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-06", "arabic_clitics", "ما خطة مواد المحاسبة والتمويل؟",
          intents=["ask_major_courses"],
          slots=[("major", "المحاسبة", "s1"), ("major", "التمويل", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-07", "arabic_clitics", "كم راتب العامل في قطاع السياحة والفندقة؟",
          intents=["ask_salary"],
          slots=[("industry", "السياحة", "s1"), ("industry", "الفندقة", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-08", "arabic_clitics", "أرغب في التقديم للتمريض في جامعة اليرموك.",
          intents=["no_task"],
          slots=[("major", "للتمريض", "s1"), ("university", "جامعة اليرموك", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-09", "arabic_clitics", "ما هي متطلبات العمل كمهندس مدني في السعودية؟",
          intents=["ask_job_requirements"],
          slots=[("job_title", "مهندس مدني", "s1"), ("country", "السعودية", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("cl-10", "arabic_clitics", "أفكر بالانتقال من الكيمياء للأحياء.",
          intents=["no_task"],
          slots=[("major", "الكيمياء", "s1"), ("major", "للأحياء", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),

    # 6. Slot classification (14)
    _case("sl-01", "slot_classification", "أريد معرفة فرص العمل لتخصص علم البيانات.",
          intents=["ask_job_opportunities"],
          slots=[("major", "علم البيانات", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-02", "slot_classification", "كم راتب عالم البيانات في قطر؟",
          intents=["ask_salary"],
          slots=[("job_title", "عالم البيانات", "s1"), ("country", "قطر", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-03", "slot_classification", "ما شروط القبول في درجة الماجستير لعام 2027؟",
          intents=["ask_university_info"],
          slots=[("degree_level", "الماجستير", "s1"), ("admission_year", "2027", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-04", "slot_classification", "أين تقع جامعة الكويت؟",
          intents=["ask_university_location"],
          slots=[("university", "جامعة الكويت", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-05", "slot_classification", "ما هي فرص العمل في قطاع الرعاية الصحية في ألمانيا؟",
          intents=["ask_job_opportunities"],
          slots=[("industry", "الرعاية الصحية", "s1"), ("country", "ألمانيا", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-06", "slot_classification", "How much does a UX Designer earn in Berlin?",
          intents=["ask_salary"],
          slots=[("job_title", "UX Designer", "s1"), ("city", "Berlin", "s1")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("sl-07", "slot_classification", "What are the tuition fees for a Bachelor in Robotics in Japan?",
          intents=["ask_tuition_fees"],
          slots=[("degree_level", "Bachelor", "s1"), ("major", "Robotics", "s1"), ("country", "Japan", "s1")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("sl-08", "slot_classification", "كم رسوم الدبلوم في جامعة زايد في أبوظبي؟",
          intents=["ask_tuition_fees"],
          slots=[("degree_level", "الدبلوم", "s1"), ("university", "جامعة زايد", "s1"), ("city", "أبوظبي", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-09", "slot_classification", "ما متطلبات القبول للدفعة 2029 في تخصص الحقوق؟",
          intents=["ask_university_info"],
          slots=[("admission_year", "2029", "s1"), ("major", "الحقوق", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-10", "slot_classification", "What skills are needed for an Actuary in the insurance industry?",
          intents=["ask_job_requirements"],
          slots=[("job_title", "Actuary", "s1"), ("industry", "insurance", "s1")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("sl-11", "slot_classification", "أريد مقارنة قطاع الطاقة المتجددة مع قطاع البتروكيماويات.",
          intents=["compare_paths"],
          slots=[("industry", "الطاقة المتجددة", "s1"), ("industry", "البتروكيماويات", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-12", "slot_classification", "قارن بين وظيفة صيدلي وتخصص التغذية السريرية.",
          intents=["compare_paths"],
          slots=[("job_title", "صيدلي", "s1"), ("major", "التغذية السريرية", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-13", "slot_classification", "هل توجد منح لدراسة الدكتوراه في كوريا الجنوبية؟",
          intents=["ask_scholarship"],
          slots=[("degree_level", "الدكتوراه", "s1"), ("country", "كوريا الجنوبية", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("sl-14", "slot_classification", "أين تقع الجامعة الأمريكية في بيروت؟",
          intents=["ask_university_location"],
          slots=[("university", "الجامعة الأمريكية", "s1"), ("city", "بيروت", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),

    # 7. Ownership (8)
    _case("own-01", "ownership", "أختي تدرس الطب في جامعة القاهرة. ما هو مساري المهني في المحاسبة؟",
          intents=["no_task", "ask_career_path"],
          slots=[("major", "الطب", "s1"), ("university", "جامعة القاهرة", "s1"), ("major", "المحاسبة", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("own-02", "ownership", "بخصوص تخصص الجيولوجيا، ما هي مواده؟ وما فرص العمل فيه؟",
          intents=["ask_major_courses", "ask_job_opportunities"],
          slots=[("major", "الجيولوجيا", None)],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("own-03", "ownership", "My brother works as a Civil Engineer. What courses does Computer Engineering have?",
          intents=["no_task", "ask_major_courses"],
          slots=[("job_title", "Civil Engineer", "s1"), ("major", "Computer Engineering", "s2")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("own-04", "ownership", "أين تقع جامعة دمشق؟ وكم رسوم جامعة دمشق؟",
          intents=["ask_university_location", "ask_tuition_fees"],
          slots=[("university", "جامعة دمشق", "s1"), ("university", "جامعة دمشق", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("own-05", "ownership", "صديقي يدرس الأمن السيبراني. أنا أبحث عن منح لدراسة الهندسة النووية.",
          intents=["no_task", "ask_scholarship"],
          slots=[("major", "الأمن السيبراني", "s1"), ("major", "الهندسة النووية", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("own-06", "ownership", "Regarding Boston University, what are the fees? And where is it?",
          intents=["ask_tuition_fees", "ask_university_location"],
          slots=[("university", "Boston University", None)],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("own-07", "ownership", "تحدثت مع والدي عن قطاع الطيران، والآن أسأل: كم راتب الطيار؟",
          intents=["no_task", "ask_salary"],
          slots=[("industry", "الطيران", "s1"), ("job_title", "الطيار", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("own-08", "ownership", "في تخصص الإحصاء، ما المواد الإجبارية؟ وما معدل القبول؟",
          intents=["ask_major_courses", "ask_admission_score"],
          slots=[("major", "الإحصاء", None)],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),

    # 8. Emotion & Evidence (12)
    _case("em-01", "emotion", "ما هي شروط القبول في كلية الحقوق؟",
          intents=["ask_university_info"], slots=[("major", "الحقوق", "s1")],
          emotions=["neutral"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-02", "emotion", "أنا قلق جدًا من عدم قبولي في الهندسة المعمارية.",
          intents=["no_task"], slots=[("major", "الهندسة المعمارية", "s1")],
          emotions=["anxiety"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-03", "emotion", "أنا محتار ولا أعرف أي مسار أختار بين الطب والصيدلة.",
          intents=["no_task"], slots=[("major", "الطب", "s1"), ("major", "الصيدلة", "s1")],
          emotions=["confusion"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-04", "emotion", "تعبت من تعقيد إجراءات المعادلة، كل خطوة تتأخر!",
          intents=["no_task"], emotions=["frustration"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-05", "emotion", "أنا غاضب من سوء معاملة مكتب التسجيل!",
          intents=["no_task"], emotions=["anger"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-06", "emotion", "أشكركم من أعماق قلبي على هذه المعلومات القيمة.",
          intents=["no_task"], emotions=["gratitude"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-07", "emotion", "أنا راضٍ تمامًا عن خطة تخصصي الحالي.",
          intents=["no_task"], emotions=["satisfaction"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-08", "emotion", "متحمس للغاية لبدء دراسة الفلك في الخريف!",
          intents=["no_task"], slots=[("major", "الفلك", "s1")],
          emotions=["excitement"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-09", "emotion", "أشعر بالحزن لأنني لم أحصل على المنحة.",
          intents=["no_task"], emotions=["sadness"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-10", "emotion", "أنا متحمس جدًا للدراسة لكني خائف من المصاريف! كم رسوم التمريض؟",
          intents=["no_task", "ask_tuition_fees"], slots=[("major", "التمريض", "s2")],
          emotions=["excitement", "anxiety"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("em-11", "emotion", "I'm relieved and happy with my grades, though confused about what courses to pick. What are the courses for Physics?",
          intents=["no_task", "ask_major_courses"], slots=[("major", "Physics", "s2")],
          emotions=["satisfaction", "confusion"],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
    _case("em-12", "emotion", "لست قلقًا بشأن الامتحان، ما هي مواعيد التقديم؟",
          intents=["ask_university_info"], emotions=["neutral"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),

    # 9. Dialogue acts (8)
    _case("da-01", "dialogue_act", "أين تقع جامعة السوربون؟",
          intents=["ask_university_location"], dialogue_acts=["question"],
          slots=[("university", "جامعة السوربون", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("da-02", "dialogue_act", "اذكر لي خطوات المسار المهني لمحلل النظم.",
          intents=["ask_career_path"], dialogue_acts=["request"],
          slots=[("job_title", "محلل النظم", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("da-03", "dialogue_act", "أهلًا وسهلًا!",
          intents=["no_task"], dialogue_acts=["greeting"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("da-04", "dialogue_act", "شكرًا لك.",
          intents=["no_task"], dialogue_acts=["thanks"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("da-05", "dialogue_act", "نعم، هذا ما قصدته تمامًا.",
          intents=["no_task"], dialogue_acts=["confirmation"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("da-06", "dialogue_act", "لا، لم أقصد الهندسة المدنية بل المعمارية.",
          intents=["no_task"], dialogue_acts=["correction"],
          slots=[("major", "الهندسة المدنية", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("da-07", "dialogue_act", "فهمت، وصلت الفكرة.",
          intents=["no_task"], dialogue_acts=["acknowledgment"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("da-08", "dialogue_act", "نظام التقديم بطيء جدًا ولا يفتح أبدًا.",
          intents=["no_task"], dialogue_acts=["complaint"], emotions=["frustration"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),

    # 10. Dialect & Language (10)
    _case("dl-01", "dialect", "هسا قديش وقف معدل التنافس للطب؟",
          intents=["ask_admission_score"], slots=[("major", "للطب", "s1")],
          language="arabic", dialect="jordanian", script_style="arabic_script", orthography="informal_arabic"),
    _case("dl-02", "dialect", "عايز أعرف مصاريف كلية التجارة إيه في السنة؟",
          intents=["ask_tuition_fees"], slots=[("major", "التجارة", "s1")],
          language="arabic", dialect="egyptian", script_style="arabic_script", orthography="informal_arabic"),
    _case("dl-03", "dialect", "وش النسبة الموزونة المطلوبة للهندسة الحين؟",
          intents=["ask_admission_score"], slots=[("major", "للهندسة", "s1")],
          language="arabic", dialect="saudi", script_style="arabic_script", orthography="informal_arabic"),
    _case("dl-04", "dialect", "هلق شلون فيني قدم على منحة بالجامعة؟",
          intents=["ask_scholarship"],
          language="arabic", dialect="syrian", script_style="arabic_script", orthography="informal_arabic"),
    _case("dl-05", "dialect", "شكد راتب المهندس المدني ببغداد؟",
          intents=["ask_salary"], slots=[("job_title", "المهندس المدني", "s1"), ("city", "بغداد", "s1")],
          language="arabic", dialect="iraqi", script_style="arabic_script", orthography="informal_arabic"),
    _case("dl-06", "dialect", "عم بعتلك مشان اسأل قدّي رسوم الجامعة اللبنانية.",
          intents=["ask_tuition_fees"], slots=[("university", "الجامعة اللبنانية", "s1")],
          language="arabic", dialect="lebanese", script_style="arabic_script", orthography="informal_arabic"),
    _case("dl-07", "dialect", "إيش شروط القبول في الجامعة؟",
          intents=["ask_university_info"],
          language="arabic", dialect="unknown", script_style="arabic_script", orthography="informal_arabic"),
    _case("dl-08", "dialect", "بدي أعرف كم الراتب؟",
          intents=["ask_salary"],
          language="arabic", dialect="unknown", script_style="arabic_script", orthography="informal_arabic"),
    _case("dl-09", "dialect", "ما هي مواد تخصص الرياضيات؟",
          intents=["ask_major_courses"], slots=[("major", "الرياضيات", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("dl-10", "dialect", "What are the career paths in biotechnology?",
          intents=["ask_career_path"], slots=[("major", "biotechnology", "s1")],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),

    # 11. Arabizi & Code-switching (8)
    _case("ac-01", "arabizi_cs", "biddi a3raf shu mawad handaset el barmajeyat",
          intents=["ask_major_courses"],
          language="arabic", script_style="latin_script", orthography="arabizi"),
    _case("ac-02", "arabizi_cs", "kam rateb el mo7aseb fi Amman?",
          intents=["ask_salary"], slots=[("job_title", "mo7aseb", "s1"), ("city", "Amman", "s1")],
          language="arabic", script_style="latin_script", orthography="arabizi"),
    _case("ac-03", "arabizi_cs", "fe mina7 la Computer Science?",
          intents=["ask_scholarship"], slots=[("major", "Computer Science", "s1")],
          language="arabic", script_style="latin_script", orthography="arabizi"),
    _case("ac-04", "arabizi_cs", "ما هي فرص العمل في Data Science؟",
          intents=["ask_job_opportunities"], slots=[("major", "Data Science", "s1")],
          language="arabic", script_style="mixed_arabic_latin", orthography="mixed"),
    _case("ac-05", "arabizi_cs", "بدرس Mechanical Engineering، شو مواد السنة الأولى؟",
          intents=["no_task", "ask_major_courses"], slots=[("major", "Mechanical Engineering", "s1")],
          language="arabic", script_style="mixed_arabic_latin", orthography="mixed"),
    _case("ac-06", "arabizi_cs", "خلصت مقابلة في قطاع Banking. What is the average salary for a Financial Analyst?",
          intents=["no_task", "ask_salary"],
          slots=[("industry", "Banking", "s1"), ("job_title", "Financial Analyst", "s2")],
          language="mixed", script_style="mixed_arabic_latin", orthography="mixed"),
    _case("ac-07", "arabizi_cs", "shukran kteer, ana mabsoot!",
          intents=["no_task"], emotions=["gratitude", "satisfaction"],
          language="arabic", script_style="latin_script", orthography="arabizi"),
    _case("ac-08", "arabizi_cs", "Where is جامعة السلطان قابوس located?",
          intents=["ask_university_location"], slots=[("university", "جامعة السلطان قابوس", "s1")],
          language="english", script_style="mixed_arabic_latin", orthography="mixed"),

    # 12. Long, short, Unicode/diacritics/tatweel/emojis (8)
    _case("lu-01", "long_unicode", "كم الرسوم؟",
          intents=["ask_tuition_fees"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("lu-02", "long_unicode", "🎓 أدرس في جامعة اليرموك، ما مواد الفيزياء؟",
          intents=["no_task", "ask_major_courses"],
          slots=[("university", "جامعة اليرموك", "s1"), ("major", "الفيزياء", "s2")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("lu-03", "long_unicode", "مَا هِيَ رُسُومُ تَخَصُّصِ الصَّيْدَلَةِ؟",
          intents=["ask_tuition_fees"],
          slots=[("major", "الصَّيْدَلَةِ", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("lu-04", "long_unicode", "أبحث عن فرص عمل في الهندســـة المعمارية.",
          intents=["ask_job_opportunities"],
          slots=[("major", "الهندســـة المعمارية", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("lu-05", "long_unicode", "مرحبًا! كنت أبحث مع عائلتي طوال الشهر الماضي عن جامعات مناسبة في كندا لدراسة الهندسة الطبية الحيوية، لكني متوتر قليلًا من التكاليف. هل توجد منح دراسية لعام 2028؟ وكم تبلغ الرسوم التقريبية؟",
          intents=["no_task", "no_task", "ask_scholarship", "ask_tuition_fees"],
          slots=[("country", "كندا", "s2"), ("major", "الهندسة الطبية الحيوية", "s2"), ("admission_year", "2028", "s3")],
          emotions=["anxiety"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("lu-06", "long_unicode", "أختي تخرجت من كلية التمريض العام الماضي وتعمل الآن ممرضة في مستشفى في دبي. أما أنا فأشعر بالحيرة والقلق؛ هل أختار دراسة الصيدلة أم المختبرات الطبية؟ قارن بينهما من حيث المواد وفرص التوظيف.",
          intents=["no_task", "no_task", "compare_paths"],
          slots=[("major", "التمريض", "s1"), ("job_title", "ممرضة", "s1"), ("city", "دبي", "s1"), ("major", "الصيدلة", "s3"), ("major", "المختبرات الطبية", "s3")],
          emotions=["confusion", "anxiety"],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("lu-07", "long_unicode", "💡 أين تقع جامعة الملك فهد للبترول والمعادن؟",
          intents=["ask_university_location"],
          slots=[("university", "جامعة الملك فهد للبترول والمعادن", "s1")],
          language="arabic", dialect="msa", script_style="arabic_script", orthography="standard_arabic"),
    _case("lu-08", "long_unicode", "I'm excited to apply for a Master's in Data Analytics for 2027, though I'm anxious about tuition. What are the fees at ETH Zurich? And what jobs can I get?",
          intents=["no_task", "ask_tuition_fees", "ask_job_opportunities"],
          slots=[("degree_level", "Master's", "s1"), ("major", "Data Analytics", "s1"), ("admission_year", "2027", "s1"), ("university", "ETH Zurich", "s2")],
          emotions=["excitement", "anxiety"],
          language="english", dialect="not_applicable", script_style="latin_script", orthography="standard_english"),
)


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil((pct / 100) * len(ordered)) - 1)
    return ordered[index]


def _f1_counts(gold_counter: Counter, pred_counter: Counter):
    tp = sum((gold_counter & pred_counter).values())
    fp = pred_counter.total() - tp
    fn = gold_counter.total() - tp
    return tp, fp, fn


def _safe_div(num, den):
    return round(num / den, 4) if den else None


def run_benchmark(limit=None, out_path=None):
    cases = BENCHMARK_CASES[:limit] if limit else BENCHMARK_CASES
    real_post = requests.Session.post
    prompt_hash = hashlib.sha256((SEMANTIC_PROMPT + "\0" + EXTRACTION_PROMPT).encode()).hexdigest()

    total_latencies = []
    call1_latencies = []
    call2_latencies = []
    cold_load_ms = None
    rejection_reasons = Counter()

    schema_valid = 0
    structural_valid = 0
    exact_source_valid = 0
    intent_tp = intent_fp = intent_fn = 0
    intent_exact_msgs = 0
    slot_tp = slot_fp = slot_fn = 0
    slot_span_matched = 0
    slot_type_matched = 0
    ownership_checked = 0
    ownership_matched = 0
    emo_tp = emo_fp = emo_fn = 0
    evidence_valid_msgs = 0
    da_checked = da_matched = 0
    lang_checked = lang_matched = 0
    dialect_checked = dialect_matched = 0
    script_checked = script_matched = 0
    orth_checked = orth_matched = 0
    full_msg_exact = 0
    per_category = {}
    records = []

    for case in cases:
        cat = case["category"]
        cat_stats = per_category.setdefault(cat, {"total": 0, "valid": 0, "intent_exact": 0, "slot_tp": 0, "slot_fp": 0, "slot_fn": 0})
        cat_stats["total"] += 1
        text = case["text"]
        exp = case["expected"]
        calls = []

        def observed_post(session, url, *args, **kwargs):
            t0 = perf_counter()
            resp = real_post(session, url, *args, **kwargs)
            ms = round((perf_counter() - t0) * 1000, 2)
            rec = {"latency_ms": ms}
            try:
                data = resp.json()
                if isinstance(data, dict) and isinstance(data.get("load_duration"), (int, float)):
                    rec["load_ms"] = round(data["load_duration"] / 1_000_000, 2)
            except ValueError:
                pass
            calls.append(rec)
            return resp

        t_start = perf_counter()
        try:
            with patch.object(requests.Session, "post", observed_post):
                pred = qwen(text)
            total_ms = round((perf_counter() - t_start) * 1000, 2)
        except Exception as exc:
            total_ms = round((perf_counter() - t_start) * 1000, 2)
            rejection_reasons[str(exc)] += 1
            total_latencies.append(total_ms)
            if len(calls) >= 1:
                call1_latencies.append(calls[0]["latency_ms"])
                if cold_load_ms is None and "load_ms" in calls[0]:
                    cold_load_ms = calls[0]["load_ms"]
            if len(calls) >= 2:
                call2_latencies.append(calls[1]["latency_ms"])
            records.append({"id": case["id"], "category": cat, "status": "rejected", "error": str(exc), "latency_ms": total_ms, "calls": len(calls)})
            continue

        total_latencies.append(total_ms)
        if len(calls) >= 1:
            call1_latencies.append(calls[0]["latency_ms"])
            if cold_load_ms is None and "load_ms" in calls[0]:
                cold_load_ms = calls[0]["load_ms"]
        if len(calls) >= 2:
            call2_latencies.append(calls[1]["latency_ms"])

        schema_valid += 1
        cat_stats["valid"] += 1

        # Verify structural & exact source match
        spans_ok = True
        for seg in pred["segments"]:
            if not (0 <= seg["start"] < seg["end"] <= len(text)) or text[seg["start"]:seg["end"]] != seg["value"]:
                spans_ok = False
        for sl in pred["slots"]:
            if not (0 <= sl["start"] < sl["end"] <= len(text)) or text[sl["start"]:sl["end"]] != sl["value"]:
                spans_ok = False
        ev_ok = True
        for em in pred["emotion"]:
            if em["evidence"] is not None:
                ev = em["evidence"]
                if not (0 <= ev["start"] < ev["end"] <= len(text)) or text[ev["start"]:ev["end"]] != ev["value"]:
                    ev_ok = False
                    spans_ok = False
        if spans_ok:
            structural_valid += 1
            exact_source_valid += 1
        if ev_ok:
            evidence_valid_msgs += 1

        # Intent metrics (multi-intent Counter with multiplicity)
        pred_intents = [s["intent"].value if hasattr(s["intent"], "value") else s["intent"] for s in pred["segments"]]
        exp_intents = exp["intents"]
        tp, fp, fn = _f1_counts(Counter(exp_intents), Counter(pred_intents))
        intent_tp += tp
        intent_fp += fp
        intent_fn += fn
        int_ok = Counter(pred_intents) == Counter(exp_intents)
        if int_ok:
            intent_exact_msgs += 1
            cat_stats["intent_exact"] += 1

        # Dialogue acts (when specified)
        if exp["dialogue_acts"] is not None and len(pred["segments"]) == len(exp["dialogue_acts"]):
            for seg, exp_da in zip(pred["segments"], exp["dialogue_acts"]):
                da_checked += 1
                pred_da = seg["dialogue_act"].value if hasattr(seg["dialogue_act"], "value") else seg["dialogue_act"]
                if pred_da == exp_da:
                    da_matched += 1

        # Slot metrics: (name, value) Counter + ownership on matched value+name
        pred_slot_pairs = [(s["name"].value if hasattr(s["name"], "value") else s["name"], s["value"]) for s in pred["slots"]]
        exp_slot_pairs = [(s[0], s[1]) for s in exp["slots"]]
        stp, sfp, sfn = _f1_counts(Counter(exp_slot_pairs), Counter(pred_slot_pairs))
        slot_tp += stp
        slot_fp += sfp
        slot_fn += sfn
        cat_stats["slot_tp"] += stp
        cat_stats["slot_fp"] += sfp
        cat_stats["slot_fn"] += sfn

        # Span-level type accuracy & ownership accuracy
        exp_by_val = {(s[1], s[0]): s[2] for s in exp["slots"]}
        exp_vals_only = {s[1]: s[0] for s in exp["slots"]}
        for s in pred["slots"]:
            sname = s["name"].value if hasattr(s["name"], "value") else s["name"]
            if s["value"] in exp_vals_only:
                slot_span_matched += 1
                if exp_vals_only[s["value"]] == sname:
                    slot_type_matched += 1
            if (s["value"], sname) in exp_by_val and len(pred["segments"]) == len(exp["intents"]):
                ownership_checked += 1
                if exp_by_val[(s["value"], sname)] == s["segment_id"]:
                    ownership_matched += 1

        # Emotion multi-label
        pred_emos = [e["label"] for e in pred["emotion"]]
        etp, efp, efn = _f1_counts(Counter(exp["emotions"]), Counter(pred_emos))
        emo_tp += etp
        emo_fp += efp
        emo_fn += efn

        # Language / Dialect / Script / Orthography
        if exp["language"] is not None:
            lang_checked += 1
            pl = pred["language"].value if hasattr(pred["language"], "value") else pred["language"]
            if pl == exp["language"]:
                lang_matched += 1
        if exp["dialect"] is not None:
            dialect_checked += 1
            pd = pred["dialect"].value if hasattr(pred["dialect"], "value") else pred["dialect"]
            if pd == exp["dialect"]:
                dialect_matched += 1
        if exp["script_style"] is not None:
            script_checked += 1
            ps = pred["script_style"].value if hasattr(pred["script_style"], "value") else pred["script_style"]
            if ps == exp["script_style"]:
                script_matched += 1
        if exp["orthography"] is not None:
            orth_checked += 1
            po = pred["orthography"].value if hasattr(pred["orthography"], "value") else pred["orthography"]
            if po == exp["orthography"]:
                orth_matched += 1

        if int_ok and Counter(pred_slot_pairs) == Counter(exp_slot_pairs) and Counter(pred_emos) == Counter(exp["emotions"]):
            full_msg_exact += 1

        records.append({
            "id": case["id"], "category": cat, "status": "ok", "latency_ms": total_ms,
            "intent_exact": int_ok, "pred_intents": pred_intents, "exp_intents": exp_intents,
            "pred_slots": [(s["name"].value if hasattr(s["name"], "value") else s["name"], s["value"], s["segment_id"]) for s in pred["slots"]],
            "exp_slots": exp["slots"],
            "pred_emotions": pred_emos, "exp_emotions": exp["emotions"],
        })

    n = len(cases)
    slot_p = _safe_div(slot_tp, slot_tp + slot_fp)
    slot_r = _safe_div(slot_tp, slot_tp + slot_fn)
    slot_f1 = _safe_div(2 * slot_tp, 2 * slot_tp + slot_fp + slot_fn)
    intent_f1 = _safe_div(2 * intent_tp, 2 * intent_tp + intent_fp + intent_fn)
    emo_f1 = _safe_div(2 * emo_tp, 2 * emo_tp + emo_fp + emo_fn)

    report = {
        "disclaimer": "Synthetic diagnostic regression benchmark — NOT human Gold accuracy.",
        "prompt_sha256": prompt_hash,
        "total_cases": n,
        "schema_validity": f"{schema_valid}/{n}",
        "structural_validity": f"{structural_valid}/{n}",
        "exact_source_match": f"{exact_source_valid}/{n}",
        "intent_exact_accuracy": _safe_div(intent_exact_msgs, n),
        "intent_f1": intent_f1,
        "slot_precision": slot_p,
        "slot_recall": slot_r,
        "slot_f1": slot_f1,
        "slot_type_accuracy_on_matched": _safe_div(slot_type_matched, slot_span_matched),
        "ownership_accuracy_on_matched": _safe_div(ownership_matched, ownership_checked),
        "emotion_f1": emo_f1,
        "evidence_span_validity": f"{evidence_valid_msgs}/{n}",
        "dialogue_act_accuracy": _safe_div(da_matched, da_checked),
        "language_accuracy": _safe_div(lang_matched, lang_checked),
        "dialect_accuracy": _safe_div(dialect_matched, dialect_checked),
        "script_style_accuracy": _safe_div(script_matched, script_checked),
        "orthography_accuracy": _safe_div(orth_matched, orth_checked),
        "full_message_exact_match": _safe_div(full_msg_exact, n),
        "rejection_reasons": dict(rejection_reasons),
        "latency_ms": {
            "cold_load_ms": cold_load_ms,
            "total_p50": round(statistics.median(total_latencies), 2) if total_latencies else None,
            "total_p95": _percentile(total_latencies, 95),
            "call1_p50": round(statistics.median(call1_latencies), 2) if call1_latencies else None,
            "call1_p95": _percentile(call1_latencies, 95),
            "call2_p50": round(statistics.median(call2_latencies), 2) if call2_latencies else None,
            "call2_p95": _percentile(call2_latencies, 95),
        },
        "per_category": per_category,
    }
    if out_path:
        with open(out_path, "w", encoding="utf8") as f:
            json.dump({"summary": report, "records": records}, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    run_benchmark(limit=args.limit, out_path=args.out)
