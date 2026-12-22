"""Layout of scripts written without spaces (modules/core/unspaced_text.py)."""

import pytest

from modules.core import config_subtitles, subtitles, unspaced_text

JA = "今日はとても天気がいいですねと彼女は言ったけれど私はまだ昨日の夜に見た映画のことを考えていて何も答えることができなかったのでただ静かに窓の外を眺めていたのです"
JA_MIXED = "「ちょっと待って」とジョン・スミスは言った。彼のiPhone 15には、3件のメッセージが届いていた。お母さんからだった。"
ZH = "我昨天晚上跟朋友一起去看了一部很有意思的电影，讲的是一个年轻人离开家乡去大城市找工作的故事。你有没有听说过这部电影？"
TH = "วันนี้อากาศดีมากเลยนะครับเมื่อคืนคุณทำอะไรอยู่ผมไปดูหนังกับเพื่อนมาคงสนุกมากเลยใช่ไหม"
MY = "ဒီနေ့ရာသီဥတုအရမ်းကောင်းတယ်ကျွန်တော်သူငယ်ချင်းတွေနဲ့အတူရုပ်ရှင်သွားကြည့်ခဲ့တယ်"
KM = "ថ្ងៃនេះអាកាសធាតុល្អណាស់ខ្ញុំចង់ទៅដើរលេងជាមួយមិត្តភក្តិនៅឯមាត់ទន្លេហើយញ៉ាំបាយជុំគ្នា"
LO = "ມື້ນີ້ອາກາດດີຫຼາຍຂ້ອຍຢາກໄປຍ່າງຫຼິ້ນກັບໝູ່ເພື່ອນຢູ່ແຄມແມ່ນ້ຳແລ້ວກິນເຂົ້ານຳກັນ"
KO = "오늘은 날씨가 정말 좋네요 어제 밤에 친구와 함께 영화를 보러 갔는데 정말 재미있었어요 다음에 같이 가요"


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    values = {
        "DEFAULT_LAYOUT": True,
        "MAX_LINE_WIDTH": 42,
        "MAX_LINES": 2,
        "MIN_DURATION": 1.0,
        "MAX_CPS": 20.0,
        "MAX_DURATION": 5.0,
        "MIN_GAP": 0.084,
    }
    for name, value in values.items():
        monkeypatch.setattr(config_subtitles, f"SUBTITLE_{name}", value)


def _cues(text, writer=subtitles.generate_srt, **segment):
    """The laid-out cues of one 12 s segment, each a (times, lines) pair."""
    written = writer({"segments": [{"start": 10.0, "end": 22.0, "text": text, **segment}]}, default_layout=True)
    blocks = [block.split("\n") for block in written.removeprefix("WEBVTT\n\n").strip().split("\n\n")]
    return [(times, lines) for _, times, *lines in blocks]


def _words(pieces, start=10.0, step=0.4):
    return [{"word": piece, "start": start + index * step, "end": start + (index + 1) * step} for index, piece in enumerate(pieces)]


@pytest.mark.parametrize("writer", [subtitles.generate_srt, subtitles.generate_vtt])
@pytest.mark.parametrize("text, longest", [(JA, 16), (JA_MIXED, 21), (ZH, 16), (TH, 45), (LO, 45), (MY, 45), (KM, 45)])
def test_a_long_segment_becomes_cues_that_fit_and_keep_its_text(text, longest, writer):
    """At most two lines, none over the width, nothing lost and no space put in."""
    cues = _cues(text, writer)
    lines = [line for _, lines in cues for line in lines]
    assert all(len(lines) <= 2 for _, lines in cues)
    assert max(unspaced_text.width(line) for line in lines) <= 42
    assert 1 < len(lines) and max(len(line) for line in lines) <= longest
    assert "".join(lines).replace(" ", "") == text.replace(" ", "")


def test_a_japanese_segment_stays_up_while_it_is_spoken_and_breaks_between_phrases():
    """The 79-character segment was one line, gone after 5 s of 12."""
    cues = _cues(JA)
    assert cues[0][1] == ["今日はとても天気がいいですねと", "彼女は言ったけれど"]
    assert len(cues) == 3
    assert cues[-1][0].endswith("--> 00:00:22,000")


def test_cues_are_timed_from_the_engine_words_and_break_only_between_them():
    """Words that spell the text give the times, and "映画" and "iPhone" are never parted."""
    pieces = [
        "昨日",
        "の",
        "夜",
        "は",
        "i",
        "Phone",
        "で",
        "映画",
        "を",
        "見て",
        "いた。",
        "それ",
        "から",
        "朝",
        "まで",
        "ずっと",
        "寝て",
        "いま",
        "した。",
    ]
    assert _cues("".join(pieces), words=_words(pieces)) == [
        ("00:00:10,000 --> 00:00:14,316", ["昨日の夜はiPhoneで", "映画を見ていた。"]),
        ("00:00:14,400 --> 00:00:19,399", ["それから朝までずっと", "寝ていました。"]),
    ]
    tokens, times = unspaced_text.split("".join(pieces), 42, words=_words(pieces))
    assert tokens[4:8] == ["iPhone", "で", "映画", "を"]
    assert dict(zip(tokens, times))["iPhone"] == (11.6, 12.4)


@pytest.mark.parametrize("words", [_words(["今日", "も"]), [{"word": "今日は", "start": None, "end": 1.0}]])
def test_words_that_do_not_spell_the_text_are_not_used(words):
    """Nor are words without times; the text is then split by character."""
    assert unspaced_text.split("今日は", 42, words=words) == (["今", "日", "は"], None)


@pytest.mark.parametrize(
    "text, tokens",
    [
        ("「はい」と", ["「は", "い」", "と"]),
        ("ジョン・スミスだ。", ["ジョン・", "スミス", "だ。"]),
        ("ちょっと…え？", ["ちょっ", "と…", "え？"]),
        ("彼のiPhone 15が3件", ["彼", "の", "iPhone", "15が", "3件"]),
        ("说：“好。”", ["说：", "“好。”"]),
        ("ကောင်းတယ်" * 9, ["ကောင်း", "တယ်"] * 9),
    ],
)
def test_nothing_is_parted_that_belongs_together(text, tokens):
    """Closing marks and small kana don't start a token, opening ones don't end one, names and numbers stay whole."""
    assert unspaced_text.split(text, 42)[0] == tokens


def test_thai_that_fits_a_line_breaks_at_its_spaces_only():
    """Nothing in the text shows where a Thai word ends, so a break inside a run is the last resort."""
    text = "วันนี้อากาศดีมากเลยนะครับ เมื่อคืนคุณทำอะไรอยู่ ผมไปดูหนังกับเพื่อนมา"
    assert unspaced_text.split(text, 42)[0] == text.split()


@pytest.mark.parametrize(
    "text, width",
    [
        ("今日は、", 10.5),
        ("￥５", 5.25),
        ("iPhone", 6),
        ("é…", 2),
        ("ที่นี่", 2 * 19 / 16),
        ("한국", 2),
    ],
)
def test_width_counts_full_width_characters_as_wider_and_thai_marks_not_at_all(text, width):
    """16 full-width or 35 Thai characters make a line of 42; Korean and Latin count as before."""
    assert unspaced_text.width(text) == width


def test_korean_breaks_at_its_spaces_as_before():
    """Hangul keeps the text out of the unspaced path."""
    assert not unspaced_text.applies(KO)
    assert _cues(KO)[0][1] == ["오늘은 날씨가 정말 좋네요 어제 밤에 친구와 함께", "영화를 보러 갔는데 정말 재미있었어요 다음에 같이 가요"]


def test_a_client_width_wraps_in_characters_and_leaves_highlighting_alone():
    """max_line_width is the request's own count, so a full-width character is one."""
    wrapped = subtitles.wrap_text(JA, 20).split("\n")
    assert [len(line) for line in wrapped] == [20, 20, 20, 19]
    assert "".join(wrapped) == JA
    assert subtitles.wrap_text(JA, 20, 2).split("\n") == wrapped[:2]
    tagged = f'<font color="#E0E0E0">今日</font>{JA}'
    assert subtitles.wrap_text(tagged, 20) == tagged.replace(" ", "\n")
