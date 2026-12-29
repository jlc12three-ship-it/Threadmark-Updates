"""One explicit source language for a recording and its independent rechecks."""
import os

LANGUAGES = {"en": "English", "it": "Italiano", "sk": "Slovenčina"}
MULTILINGUAL = frozenset({"small", "turbo", "turbo-int8", "large-v3", "large-v3-int8"})
SHORT = {
    "it": "sì si no certo vero ok okay bene esatto grazie già giusto davvero capito aspetta basta come cosa chi quando perché dove mai non anche eh ah oh mh mm va ecco ciao salve",
    "sk": "áno hej nie jasné pravda dobre určite iste správne vďaka ďakujem rozumiem presne naozaj čo kto kedy prečo ako kde počkaj stačí nikdy už však no tak aha ach ok hmm hm ahoj",
}


def validate(language, model):
    if not isinstance(language, str) or language not in LANGUAGES:
        raise ValueError("Choose English, Italian or Slovak for this recording.")
    if language == "sk" and (model == "small" or model not in MULTILINGUAL):
        raise ValueError("For Slovak choose Turbo or Full. Their Compact versions also work.")
    if language == "it" and model not in MULTILINGUAL:
        raise ValueError("For Italian choose Small Multilingual, Turbo or Full.")
    return language


def current():
    return os.getenv("THREADMARK_LANGUAGE", "en")


def configure(language, model):
    # One worker per recording. A recheck runs in its own fresh worker.
    os.environ["THREADMARK_LANGUAGE"] = validate(language, model)


def replies(english):
    language = current()
    return english if language == "en" else set(SHORT[language].split())
