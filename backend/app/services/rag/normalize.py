import re


COURSE_ID_PATTERN = re.compile(r"\b([A-Za-z]{2,4})\s*-?\s*(\d{3})\b")

# Ordinary words that look like a subject code when followed by a number
# ("can I take 391", "over 400 level"). None of them is a UIUC subject, except
# IS and ME, which therefore only count as subjects when written in capitals.
NON_SUBJECT_WORDS = frozenset(
    """
    a also am an and any are as at but both by can do does for from had has have if in is it
    just like me my need no not of on one only or over plus so per some take than that the
    then this to took top up vs was what when with year you
    """.upper().split()
)


CASE_SENSITIVE_SUBJECTS = frozenset({"IS", "ME"})


def _is_subject(word: str) -> bool:
    if word in CASE_SENSITIVE_SUBJECTS:
        return True
    return word.upper() not in NON_SUBJECT_WORDS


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
