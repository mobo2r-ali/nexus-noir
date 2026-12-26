import re


def normalize_search_text(text):
    return text.lower().translate(str.maketrans("يك", "یک"))


def response_language(question):
    prose = re.sub(r"`[^`]*`|«[^»]*»|\"[^\"]*\"", "", question)
    arabic_script = len(re.findall("[ء-غف-يپچژگکیآ]", prose))
    latin = len(re.findall("[a-zA-Z]", prose))
    if arabic_script > latin and (re.search("[پچژگکی]", prose) or re.fullmatch(r"\W*سلام\W*", prose)):
        return "Persian"
    if latin > arabic_script and all(
        not char.isalpha() or char.isascii() for char in prose
    ):
        return "English"
    return None


def name_answer(question, history):
    question = question.strip().replace("’", "\'")
    english = re.fullmatch(
        r"what(?:'s| is| was) my name[?!.]*(?: answer in (?:one |a )?(?:short )?sentence\.?)?",
        question, re.IGNORECASE,
    )
    persian = re.fullmatch(
        r"(?:حالا )?(?:به فارسی )?(?:بگو )?(?:اسمم|اسم من|نام من) (?:چی بود|چیه|چیست)[؟?.!]*",
        question,
    )
    if not (english or persian):
        return None
    for message in reversed(history()):
        if message["role"] != "user":
            continue
        matches = list(re.finditer(
            r"(?:^|[.!?؟،,]\s*)(?:my name is ([^\W\d_]+(?:[-'][^\W\d_]+)*)|"
            r"(?:اسم من|نام من|اسمم) ([آ-ی‌]+) (?:است|هست))(?=$|[.!،,]|\s+و\s)",
            message["content"], re.IGNORECASE,
        ))
        if matches:
            match = matches[-1]
            name = match[1] or match[2]
            return f"Your name is {name}." if english else f"نام شما {name} است."
    return None
