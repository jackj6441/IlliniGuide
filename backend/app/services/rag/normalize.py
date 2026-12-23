import re


COURSE_ID_PATTERN = re.compile(r"\b([A-Za-z]{2,4})\s*-?\s*(\d{3})\b")

# Subject codes that count in any case ("cs 225", "math 241"). In lower case
# every other word before a number is English: "skip 391", "into 225".
SUBJECTS = frozenset(
    """
    ABE ACCY ACE ACES ADV AE AFRO AGCM AIS ANSC ANTH ARAB ARCH ARTD ARTE ARTF ARTH ARTS ASRM ASST
    ASTR ATMS BADM BCOG BIOC BIOE BIOL BIOP BSE BTW BUS CB CDB CEE CHBE CHEM CHIN CHLH CI CLCV CMN
    CPSC CS CSE CW CWL ECE ECON EDPR EDUC EIL ENG ENGL ENSU ENVS EPSY ESE ESL FAA FIN FR FSHN GCL
    GE GEOL GER GGIS GLBL GRK GS GWS HDFS HIST HORT HT IB IE IHLT INFO IS ITAL JAPN JOUR JS KIN KOR
    LAS LAST LAT LAW LER LING MACS MATH MBA MCB ME MILS MIP MSE MUS MUSE NE NEUR NPRE NRES NS NUTR
    PHIL PHYS PLPA PORT PS PSYC REL RHET RSOC RST RUSS SE SHS SLAV SOC SOCW SPAN SPED STAT TAM TE
    THEA TMGT UP VCM VM
    """.split()
)
# Also English words, so these need capitals: "is 225 hard" is not IS 225.
_CAPITALS_ONLY = frozenset(
    """
    ACE ADV ARCH BUS CB CI CW EIL ENG FIN GE GER GS HIST HT IS JS LAST LAT LAW ME MIP MUSE NE NS PORT
    PS REL SE SOC SPAN TE UP VM
    """.split()
)
_NEVER = frozenset(
    """
    A ADD ALSO AM AN AND ANY ARE AS AT BOTH BUT BY CAN DID DO DOES DROP FAIL FOR FROM GET GOT HAD HAS
    HAVE HOW IF IN INTO IT JUST LIKE MOVE MY NEED NO NOT OF OK ON ONE ONLY OR OUT OVER PLUS PUT SAY
    SAYS SKIP SO SOME SWAP TAKE TELL THAN THAT THE THEN THIS TO TOOK TOP VS WAS WHAT WHEN WHY WITH
    YEAR YOU
    """.split()
)


def _is_subject(word: str) -> bool:
    code = word.upper()
    if word.isupper():
        return code not in _NEVER
    return code in SUBJECTS and code not in _CAPITALS_ONLY


def normalize_course_id(value: str) -> str:
    compact = value.strip()
    match = COURSE_ID_PATTERN.fullmatch(compact)
    if not match:
        raise ValueError(f"Invalid course id: {value!r}")
    department, number = match.groups()
    return f"{department.upper()} {number}"


# "CS 440 and 446": the second number takes the subject of the first.
_SHARED_SUBJECT = re.compile(
    r"\s*(?:,|/|&|\+|,?\s*(?:and|or|vs\.?|versus|with|to|than))\s*(\d{3})\b(?![- ]?level)",
    re.IGNORECASE,
)


def find_course_mentions(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, course_id)`` for every mention, in text order."""
    mentions = []
    for match in COURSE_ID_PATTERN.finditer(text):
        if not _is_subject(match.group(1)):
            continue
        subject = match.group(1).upper()
        mentions.append((match.start(), match.end(), f"{subject} {match.group(2)}"))
        end = match.end()
        while following := _SHARED_SUBJECT.match(text, end):
            mentions.append((following.start(1), following.end(1), f"{subject} {following.group(1)}"))
            end = following.end()
    return mentions


def extract_course_ids(text: str) -> list[str]:
    return list(dict.fromkeys(course_id for _, _, course_id in find_course_mentions(text)))
