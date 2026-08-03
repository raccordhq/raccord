"""Target-language handling.

OpenBook accepts *any* language: whatever string the user types is passed to the
translation engine verbatim. The registry below exists to give the UI a good
default list and to supply two hints the renderer needs — writing direction and
likely script — for languages we know about. Unknown languages still work; the
renderer falls back to detecting the script from the translated text itself.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Language:
    """A target language.

    Attributes:
        code: BCP-47 tag, or a slugified name for languages outside the registry.
        name: English name, used in the translation prompt.
        endonym: The language's name in itself, shown in the UI.
        script: Unicode script name the language is normally written in.
        rtl: Whether the script runs right to left.
    """

    code: str
    name: str
    endonym: str
    script: str = "Latin"
    rtl: bool = False


_REGISTRY: tuple[Language, ...] = (
    Language("ar", "Arabic", "العربية", "Arabic", rtl=True),
    Language("bn", "Bengali", "বাংলা", "Bengali"),
    Language("bg", "Bulgarian", "български", "Cyrillic"),
    Language("ca", "Catalan", "Català"),
    Language("zh-Hans", "Simplified Chinese", "简体中文", "Han"),
    Language("zh-Hant", "Traditional Chinese", "繁體中文", "Han"),
    Language("hr", "Croatian", "Hrvatski"),
    Language("cs", "Czech", "Čeština"),
    Language("da", "Danish", "Dansk"),
    Language("nl", "Dutch", "Nederlands"),
    Language("en", "English", "English"),
    Language("et", "Estonian", "Eesti"),
    Language("fa", "Persian", "فارسی", "Arabic", rtl=True),
    Language("fi", "Finnish", "Suomi"),
    Language("fr", "French", "Français"),
    Language("de", "German", "Deutsch"),
    Language("el", "Greek", "Ελληνικά", "Greek"),
    Language("gu", "Gujarati", "ગુજરાતી", "Gujarati"),
    Language("he", "Hebrew", "עברית", "Hebrew", rtl=True),
    Language("hi", "Hindi", "हिन्दी", "Devanagari"),
    Language("hu", "Hungarian", "Magyar"),
    Language("id", "Indonesian", "Bahasa Indonesia"),
    Language("it", "Italian", "Italiano"),
    Language("ja", "Japanese", "日本語", "Japanese"),
    Language("kn", "Kannada", "ಕನ್ನಡ", "Kannada"),
    Language("ko", "Korean", "한국어", "Hangul"),
    Language("lv", "Latvian", "Latviešu"),
    Language("lt", "Lithuanian", "Lietuvių"),
    Language("ml", "Malayalam", "മലയാളം", "Malayalam"),
    Language("ms", "Malay", "Bahasa Melayu"),
    Language("mr", "Marathi", "मराठी", "Devanagari"),
    Language("nb", "Norwegian", "Norsk"),
    Language("pl", "Polish", "Polski"),
    Language("pt", "Portuguese", "Português"),
    Language("pt-BR", "Brazilian Portuguese", "Português do Brasil"),
    Language("pa", "Punjabi", "ਪੰਜਾਬੀ", "Gurmukhi"),
    Language("ro", "Romanian", "Română"),
    Language("ru", "Russian", "Русский", "Cyrillic"),
    Language("sr", "Serbian", "Српски", "Cyrillic"),
    Language("sk", "Slovak", "Slovenčina"),
    Language("sl", "Slovenian", "Slovenščina"),
    Language("es", "Spanish", "Español"),
    Language("sw", "Swahili", "Kiswahili"),
    Language("sv", "Swedish", "Svenska"),
    Language("ta", "Tamil", "தமிழ்", "Tamil"),
    Language("te", "Telugu", "తెలుగు", "Telugu"),
    Language("th", "Thai", "ไทย", "Thai"),
    Language("tr", "Turkish", "Türkçe"),
    Language("uk", "Ukrainian", "Українська", "Cyrillic"),
    Language("ur", "Urdu", "اردو", "Arabic", rtl=True),
    Language("vi", "Vietnamese", "Tiếng Việt"),
)

_BY_KEY: dict[str, Language] = {}
for _lang in _REGISTRY:
    _BY_KEY[_lang.code.lower()] = _lang
    _BY_KEY[_lang.name.lower()] = _lang
    _BY_KEY[_lang.endonym.lower()] = _lang
# Convenient aliases people actually type.
_BY_KEY["chinese"] = _BY_KEY["zh-hans"]
_BY_KEY["mandarin"] = _BY_KEY["zh-hans"]
_BY_KEY["zh"] = _BY_KEY["zh-hans"]
_BY_KEY["farsi"] = _BY_KEY["fa"]
_BY_KEY["brazilian"] = _BY_KEY["pt-br"]
_BY_KEY["no"] = _BY_KEY["nb"]


def catalog() -> tuple[Language, ...]:
    """Return the built-in language list, alphabetically by English name.

    Returns:
        Every registered :class:`Language`.
    """
    return tuple(sorted(_REGISTRY, key=lambda language: language.name))


def resolve(value: str) -> Language:
    """Resolve free-form user input to a :class:`Language`.

    Matching is case-insensitive against BCP-47 codes, English names and
    endonyms. Anything unrecognised is still accepted and returned as a custom
    language, so genuinely any target language can be requested.

    Args:
        value: A language code, English name, endonym, or any other description
            of the desired target language.

    Returns:
        The matching registry entry, or a custom :class:`Language` carrying the
        user's text as its name.

    Raises:
        ValueError: If ``value`` is blank.
    """
    text = " ".join(value.split())
    if not text:
        raise ValueError("target language must not be empty")
    found = _BY_KEY.get(text.lower())
    if found is not None:
        return found
    base = text.split("-")[0].lower()
    found = _BY_KEY.get(base)
    if found is not None:
        return found
    slug = "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")
    return Language(code=slug or "custom", name=text, endonym=text, script="Unknown")
