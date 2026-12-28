"""Canonical V1 and V2 taxonomy definitions.

V1 enum members and their declaration order are checkpoint- and
serialization-sensitive. Keep V2 taxonomies separate from these definitions.
This module intentionally depends only on the Python standard library.
"""

from enum import Enum
from types import MappingProxyType


class IntentType(str, Enum):
    """Frozen V1 message-level intent taxonomy."""

    COMPARE_PATHS = "compare_paths"
    ASK_ADMISSION_SCORE = "ask_admission_score"
    ASK_SALARY = "ask_salary"
    ASK_UNIVERSITY_INFO = "ask_university_info"
    ASK_TUITION_FEES = "ask_tuition_fees"
    ASK_SCHOLARSHIP = "ask_scholarship"
    ASK_JOB_REQUIREMENTS = "ask_job_requirements"
    ASK_CAREER_PATH = "ask_career_path"
    ASK_UNIVERSITY_LOCATION = "ask_university_location"
    ASK_MAJOR_COURSES = "ask_major_courses"
    ASK_JOB_OPPORTUNITIES = "ask_job_opportunities"
    OUT_OF_SCOPE = "out_of_scope"


class SlotType(str, Enum):
    """Frozen V1 slot taxonomy."""

    MAJOR = "major"
    UNIVERSITY = "university"
    CITY = "city"
    JOB_TITLE = "job_title"
    DEGREE_LEVEL = "degree_level"
    ADMISSION_YEAR = "admission_year"
    COUNTRY = "country"
    INDUSTRY = "industry"


class SplitType(str, Enum):
    """V1 dataset split taxonomy."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class LanguageType(str, Enum):
    """Frozen V1 language-category taxonomy."""

    JORDANIAN_ARABIC = "jordanian_arabic"
    FORMAL_ARABIC = "formal_arabic"
    CODE_SWITCHING = "code_switching"
    ARABIZI = "arabizi"
    ENGLISH = "english"


class ComparisonType(str, Enum):
    """Frozen V1 two-participant comparison taxonomy."""

    MAJOR_MAJOR = "major_major"
    JOB_JOB = "job_job"
    MAJOR_JOB = "major_job"
    INDUSTRY_INDUSTRY = "industry_industry"
    INDUSTRY_JOB = "industry_job"
    INDUSTRY_MAJOR = "industry_major"


class IntentTypeV2(str, Enum):
    """V2 segment-level task intent taxonomy."""

    COMPARE_PATHS = "compare_paths"
    ASK_ADMISSION_SCORE = "ask_admission_score"
    ASK_SALARY = "ask_salary"
    ASK_UNIVERSITY_INFO = "ask_university_info"
    ASK_TUITION_FEES = "ask_tuition_fees"
    ASK_SCHOLARSHIP = "ask_scholarship"
    ASK_JOB_REQUIREMENTS = "ask_job_requirements"
    ASK_CAREER_PATH = "ask_career_path"
    ASK_UNIVERSITY_LOCATION = "ask_university_location"
    ASK_MAJOR_COURSES = "ask_major_courses"
    ASK_JOB_OPPORTUNITIES = "ask_job_opportunities"
    OUT_OF_SCOPE = "out_of_scope"
    NO_TASK = "no_task"


class SlotTypeV2(str, Enum):
    """V2 slot taxonomy, initially retaining the eight V1 slot values."""

    MAJOR = "major"
    UNIVERSITY = "university"
    CITY = "city"
    JOB_TITLE = "job_title"
    DEGREE_LEVEL = "degree_level"
    ADMISSION_YEAR = "admission_year"
    COUNTRY = "country"
    INDUSTRY = "industry"


class SplitTypeV2(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class LanguageTypeV2(str, Enum):
    ARABIC = "arabic"
    ENGLISH = "english"
    MIXED = "mixed"
    OTHER = "other"
    UNKNOWN = "unknown"


class DialogueActType(str, Enum):
    QUESTION = "question"
    REQUEST = "request"
    GREETING = "greeting"
    THANKS = "thanks"
    APOLOGY = "apology"
    CONFIRMATION = "confirmation"
    CORRECTION = "correction"
    DISAGREEMENT = "disagreement"
    ACKNOWLEDGMENT = "acknowledgment"
    CLARIFICATION_REQUEST = "clarification_request"
    COMPLAINT = "complaint"
    FAREWELL = "farewell"
    STATEMENT = "statement"
    OTHER = "other"
    UNKNOWN = "unknown"


class EmotionType(str, Enum):
    NEUTRAL = "neutral"
    CONFUSION = "confusion"
    FRUSTRATION = "frustration"
    ANGER = "anger"
    SATISFACTION = "satisfaction"
    GRATITUDE = "gratitude"
    SADNESS = "sadness"
    EXCITEMENT = "excitement"
    ANXIETY = "anxiety"
    OTHER = "other"
    UNKNOWN = "unknown"


class DialectType(str, Enum):
    JORDANIAN = "jordanian"
    PALESTINIAN = "palestinian"
    SYRIAN = "syrian"
    LEBANESE = "lebanese"
    EGYPTIAN = "egyptian"
    SAUDI = "saudi"
    EMIRATI = "emirati"
    KUWAITI = "kuwaiti"
    QATARI = "qatari"
    BAHRAINI = "bahraini"
    OMANI = "omani"
    IRAQI = "iraqi"
    YEMENI = "yemeni"
    SUDANESE = "sudanese"
    MAGHREBI = "maghrebi"
    MSA = "msa"
    MIXED_DIALECT = "mixed_dialect"
    OTHER = "other"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class ScriptStyleType(str, Enum):
    ARABIC_SCRIPT = "arabic_script"
    LATIN_SCRIPT = "latin_script"
    MIXED_ARABIC_LATIN = "mixed_arabic_latin"
    OTHER = "other"
    UNKNOWN = "unknown"


class OrthographyType(str, Enum):
    STANDARD_ARABIC = "standard_arabic"
    INFORMAL_ARABIC = "informal_arabic"
    ARABIZI = "arabizi"
    STANDARD_ENGLISH = "standard_english"
    MIXED = "mixed"
    OTHER = "other"
    UNKNOWN = "unknown"


class ComparisonOperation(str, Enum):
    COMPARE = "compare"


class ComparisonEntityType(str, Enum):
    MAJOR = "major"
    JOB = "job"
    INDUSTRY = "industry"


# These explicit ordered tuples are the V1 model label IDs. Do not extend
# them with V2 values or reorder them without a separately versioned checkpoint.
V1_INTENT_LABELS = (
    "compare_paths",
    "ask_admission_score",
    "ask_salary",
    "ask_university_info",
    "ask_tuition_fees",
    "ask_scholarship",
    "ask_job_requirements",
    "ask_career_path",
    "ask_university_location",
    "ask_major_courses",
    "ask_job_opportunities",
    "out_of_scope",
)

V1_SLOT_LABELS = (
    "O",
    "B-major",
    "I-major",
    "B-university",
    "I-university",
    "B-city",
    "I-city",
    "B-job_title",
    "I-job_title",
    "B-degree_level",
    "I-degree_level",
    "B-admission_year",
    "I-admission_year",
    "B-country",
    "I-country",
    "B-industry",
    "I-industry",
)

COMPARISON_ENTITY_TO_SLOT_TYPE_V2 = MappingProxyType({
    ComparisonEntityType.MAJOR: SlotTypeV2.MAJOR,
    ComparisonEntityType.JOB: SlotTypeV2.JOB_TITLE,
    ComparisonEntityType.INDUSTRY: SlotTypeV2.INDUSTRY,
})
