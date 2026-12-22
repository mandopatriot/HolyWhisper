"""Static language mapping used for language detection fallbacks."""

from __future__ import annotations

import json
import re

LANGUAGES = json.loads(
    '{"en": "English", "zh": "Chinese", "de": "German", "es": "Spanish", "ru": "Russian", "ko": "Korean", '
    '"fr": "French", "ja": "Japanese", "pt": "Portuguese", "tr": "Turkish", "pl": "Polish", "ca": "Catalan", '
    '"nl": "Dutch", "ar": "Arabic", "sv": "Swedish", "it": "Italian", "id": "Indonesian", "hi": "Hindi", '
    '"fi": "Finnish", "vi": "Vietnamese", "he": "Hebrew", "uk": "Ukrainian", "el": "Greek", "ms": "Malay", '
    '"cs": "Czech", "ro": "Romanian", "da": "Danish", "hu": "Hungarian", "ta": "Tamil", "no": "Norwegian", '
    '"th": "Thai", "ur": "Urdu", "hr": "Croatian", "bg": "Bulgarian", "lt": "Lithuanian", "la": "Latin", '
    '"mi": "Maori", "ml": "Malayalam", "cy": "Welsh", "sk": "Slovak", "te": "Telugu", "fa": "Persian", '
    '"lv": "Latvian", "bn": "Bengali", "sr": "Serbian", "az": "Azerbaijani", "sl": "Slovenian", "kn": "Kannada", '
    '"et": "Estonian", "mk": "Macedonian", "br": "Breton", "eu": "Basque", "is": "Icelandic", "hy": "Armenian", '
    '"ne": "Nepali", "mn": "Mongolian", "bs": "Bosnian", "kk": "Kazakh", "sq": "Albanian", "sw": "Swahili", '
    '"gl": "Galician", "mr": "Marathi", "pa": "Punjabi", "si": "Sinhala", "km": "Khmer", "sn": "Shona", '
    '"yo": "Yoruba", "so": "Somali", "af": "Afrikaans", "oc": "Occitan", "ka": "Georgian", "be": "Belarusian", '
    '"tg": "Tajik", "sd": "Sindhi", "gu": "Gujarati", "am": "Amharic", "yi": "Yiddish", "lo": "Lao", '
    '"uz": "Uzbek", "fo": "Faroese", "ht": "Haitian Creole", "ps": "Pashto", "tk": "Turkmen", "nn": "Nynorsk", '
    '"mt": "Maltese", "sa": "Sanskrit", "lb": "Luxembourgish", "my": "Myanmar", "bo": "Tibetan", "tl": "Tagalog", '
    '"mg": "Malagasy", "as": "Assamese", "tt": "Tatar", "haw": "Hawaiian", "ln": "Lingala", "ha": "Hausa", '
    '"ba": "Bashkir", "jw": "Javanese", "su": "Sundanese"}'
)

#: The other codes for a language Whisper has, to Whisper's own: every ISO 639-2 (three-letter) code, in both the
#: bibliographic and the terminological spelling where they differ (Bazarr sends "fre" and "fra" for the same
#: language), and "fil" for Tagalog. "nob" and "nb" are Bokmål, the usual written Norwegian, which Whisper calls "no".
#: Javanese is "jw" in Whisper and "jv" in ISO.
ISO_639_2_TO_1 = dict(
    pair.split(":")
    for pair in (
        "eng:en zho:zh chi:zh deu:de ger:de spa:es rus:ru kor:ko fra:fr fre:fr jpn:ja por:pt tur:tr pol:pl cat:ca nld:nl dut:nl "
        "ara:ar swe:sv ita:it ind:id hin:hi fin:fi vie:vi heb:he ukr:uk ell:el gre:el msa:ms may:ms ces:cs cze:cs ron:ro rum:ro "
        "dan:da hun:hu tam:ta nor:no nob:no nb:no tha:th urd:ur hrv:hr bul:bg lit:lt lat:la mri:mi mao:mi mal:ml cym:cy wel:cy "
        "slk:sk slo:sk tel:te fas:fa per:fa lav:lv ben:bn srp:sr aze:az slv:sl kan:kn est:et mkd:mk mac:mk bre:br eus:eu baq:eu "
        "isl:is ice:is hye:hy arm:hy nep:ne mon:mn bos:bs kaz:kk sqi:sq alb:sq swa:sw glg:gl mar:mr pan:pa sin:si khm:km sna:sn "
        "yor:yo som:so afr:af oci:oc kat:ka geo:ka bel:be tgk:tg snd:sd guj:gu amh:am yid:yi lao:lo uzb:uz fao:fo hat:ht pus:ps "
        "tuk:tk nno:nn mlt:mt san:sa ltz:lb mya:my bur:my bod:bo tib:bo tgl:tl fil:tl mlg:mg asm:as tat:tt lin:ln hau:ha bak:ba "
        "jav:jw jv:jw sun:su"
    ).split()
)


def supported_code(language: str) -> str | None:
    """The engine code ``language`` names, or None when unsupported. Never logs."""
    code = language.strip().lower()
    if code in LANGUAGES:
        return code
    # Split on either separator. A POSIX-style "en_US" reached the ISO 639-2 lookup whole,
    # matched nothing, and auto-detected -- while the identical "en-US" resolved to "en".
    primary_code = re.split(r"[-_]", code, maxsplit=1)[0]
    if primary_code in LANGUAGES:
        return primary_code
    mapped_code = ISO_639_2_TO_1.get(primary_code)
    return mapped_code if mapped_code in LANGUAGES else None
