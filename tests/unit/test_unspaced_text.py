"""Layout of scripts written without spaces (modules/core/unspaced_text.py)."""

import unicodedata

import pytest

from modules.core import config_subtitles, config_sung, subtitle_layout, subtitles, unspaced_text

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
        "READABILITY": frozenset({"pauses", "hold", "fragments"}),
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
    assert cues[-1][0].endswith("--> 00:00:22,300")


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
        ("♪夢を♪見た♫", ["♪夢", "を♪", "見", "た♫"]),
        ("お金は6つ目なんだ。", ["お金", "は", "6つ目", "なん", "だ。"]),
    ],
)
def test_nothing_is_parted_that_belongs_together(text, tokens):
    """Closing marks and small kana don't start a token, opening ones don't end one, names and numbers stay whole."""
    assert unspaced_text.split(text, 42)[0] == tokens


@pytest.mark.parametrize("text", ["昨日はがんばったけどだめだったのでまたがんばります", "㊙\ufe0f葛\U000e0100城市㊙\ufe0f葛\U000e0100城市"])
def test_a_mark_that_belongs_to_the_character_before_never_starts_a_line(text):
    """A voice mark written apart from its kana, and a selector of a character's form."""
    apart = unicodedata.normalize("NFD", text)
    tokens, _ = unspaced_text.split(apart, 10)
    assert len(tokens) > 3
    assert "".join(tokens) == apart
    assert not any(unicodedata.combining(token[0]) or unicodedata.name(token[0]).startswith("VARIATION") for token in tokens)


def test_a_piece_between_two_engine_words_that_is_wider_than_a_line_breaks_inside():
    """Long words, as an engine told another language gives them. One that fits stays whole."""
    long, short = (
        ["昨日の夜はとても寒かったので家でゆっくり映画を見ていました", "(笑いながら彼は部屋を出てそのまま駅まで歩いていったのです)"],
        ["そうだ", "ね"],
    )
    lines = [line for _, lines in _cues("".join(long), words=_words(long, step=3.6)) for line in lines]
    assert "".join(lines) == "".join(long)
    assert max(unspaced_text.width(line) for line in lines) <= 42
    tokens, _ = unspaced_text.split("".join(long + short), 42, words=_words(long + short))
    assert tokens[-2:] == short


@pytest.mark.parametrize(
    "lines",
    [
        ["ユバーバはセンが", "引き入れたっていうんだ"],
        ["千尋の元気が出るようにまじないを", "かけて作ったんだ"],
        ["それとも一番つらいきつい仕事を", "死ぬまでやらせてやろう"],
        ["ユバーバーがカンカンになって", "お前のこと探してるぞ!"],
    ],
)
def test_a_japanese_line_ends_with_a_phrase_not_inside_a_word(lines):
    """Not nearer to the middle: after "引き", inside "まじない" and "仕事", or before "なって"."""
    assert _cues("".join(lines))[0][1] == lines


@pytest.mark.parametrize(
    "text, tokens",
    [
        ("ア" * 16 + "だ。", ["ア" * 16, "だ。"]),
        ("ア" * 17 + "だ。", ["ア"] * 17 + ["だ。"]),
        ("ギャ" + "ー" * 17, ["ギャー", *"ー" * 16]),
        ("キャッ" * 8 + "とジョン・スミスは", ["キャッ"] * 8 + ["と", "ジョン・", "スミス", "は"]),
    ],
    ids=["as long as a line", "longer", "a long mark drawn out", "a laugh beside a name"],
)
def test_katakana_breaks_only_where_it_is_longer_than_a_line(text, tokens):
    """A name never is, a scream or a laugh can be. A small kana still doesn't start a line."""
    assert unspaced_text.split(text, 42)[0] == tokens


@pytest.mark.parametrize("words", [None, ["うわ", "ア" * 30, "と", "叫んだ。"]], ids=["no word times", "one engine word"])
def test_a_drawn_out_sound_is_shown_on_lines_that_fit(words):
    """It was one line of 30 characters, and the word before it was gone after a quarter of a second."""
    text = "うわ" + "ア" * 30 + "と叫んだ。"
    cues = _shown((10.0, 14.0, words or text))
    assert "".join(line for _, _, lines in cues for line in lines) == text
    assert max(len(line) for _, _, lines in cues for line in lines) <= 16
    assert min(end - start for start, end, _ in cues) >= 1.0


def test_a_client_width_breaks_katakana_longer_than_that_width():
    """Its own width counts, also for what is a name on a longer line."""
    assert subtitles.wrap_text("ア" * 30, 12).split("\n") == ["ア" * 12, "ア" * 12, "ア" * 6]
    assert subtitles.wrap_text("それはアレクサンドラだ", 9).split("\n") == ["それは", "アレクサンドラだ"]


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
    tagged = f'<font color="#E0E0E0">今日</font>{JA}'
    assert subtitles.wrap_text(tagged, 20) == tagged.replace(" ", "\n")


@pytest.mark.parametrize(
    "text",
    [
        JA,
        ZH,
        TH,
        "彼のiPhone 15には、John Smithからのメッセージが3件届いていた。",
        "We had 寿司 and then we walked all the way back to the hotel.",
    ],
    ids=["Japanese", "Chinese", "Thai", "Japanese with English names", "English with a Japanese word"],
)
@pytest.mark.parametrize("sung", [False, True])
def test_a_clients_line_count_cuts_nothing_in_a_text_without_spaces(monkeypatch, text, sung):
    """One such character is enough. The lines past the count would be lost."""
    monkeypatch.setattr(config_sung, "SUNG_LINES_MARKS", True)
    result = {"segments": [{"start": 10.0, "end": 14.0, "text": text, "sung": sung}]}
    for writer in (subtitles.generate_srt, subtitles.generate_vtt):
        lines = writer(result, max_line_width=12, max_line_count=2, default_layout=True).strip().split(" --> ")[1].split("\n")[1:]
        assert len(lines) > 2 and max(map(len, lines)) <= 12
        assert "".join(lines).replace(" ", "").strip("♪") == text.replace(" ", "")


@pytest.mark.parametrize("text", ["We walked all the way back to the hotel in the rain.", KO], ids=["English", "Korean"])
def test_a_clients_line_count_cuts_a_text_with_spaces_as_before(text):
    """Two lines are asked for, and two are kept."""
    assert subtitles.wrap_text(text, 12, 2) == "\n".join(subtitles.wrap_text(text, 12).split("\n")[:2])
    assert len(subtitles.wrap_text(text, 12).split("\n")) > 2


def _shown(*segments, speech_starts=()):
    """The cues of ``(start, end, text)``, each the same with its lines. A list of words instead of a text gives word times."""
    given = []
    for start, end, text in segments:
        timed = {} if isinstance(text, str) else {"words": _words(text, start, (end - start) / len(text))}
        given.append({"start": start, "end": end, "text": "".join(text)} | timed)
    cues = subtitle_layout.lay_out(given, max_line_width=42, max_lines=2, speech_starts=speech_starts)
    assert all(set(cue) <= {"start", "end", "text", "words"} for cue in cues)
    return [(cue["start"], cue["end"], cue["text"].split("\n")) for cue in cues]


@pytest.mark.parametrize(
    "first, second, lines",
    [
        ("うん。", "帰りは線路を歩いて来るからいいよ。", ["うん。帰りは線路を", "歩いて来るからいいよ。"]),
        (
            "ねえ!",
            ["帰り道", "で", "食べ物", "を", "New", " York", "で", "買った", "よ。"],
            ["ねえ!帰り道で食べ物を", "New Yorkで買ったよ。"],
        ),
        ("OK", "帰りは線路を歩いて来るからいいよ。", ["OK 帰りは線路を歩いて", "来るからいいよ。"]),
        ("ครับ", "เมื่อคืนคุณทำอะไรอยู่ ผมไปดูหนังกับเพื่อนมานะครับ", ["ครับ เมื่อคืนคุณทำอะไรอยู่", "ผมไปดูหนังกับเพื่อนมานะครับ"]),
    ],
    ids=["Japanese", "engine words", "Latin and Japanese", "Thai"],
)
def test_a_fragment_joins_the_next_line_with_no_space_put_in(first, second, lines):
    """Broken again as one text, between the engine's words. Only Thai gets a space there, and a name keeps its own."""
    assert _shown((10.0, 10.3, first), (10.4, 13.0, second)) == [(10.0, 13.3, lines)]


@pytest.mark.parametrize("start", [10.4, 10.7], ids=["fragment", "short line"])
def test_a_squeezed_line_does_not_join_one_that_is_too_wide(start):
    """A number can't be parted. Its 20 full-width digits are wider than a line, though fewer than 42."""
    assert len(_shown((10.0, 10.3, "うわ"), (start, 13.0, "７" * 20))) == 2


def test_a_word_parted_by_a_pause_in_its_times_is_one_line_again():
    """A pause makes more cues of a segment, and the two of a word that are joined again don't get a line each."""
    words = [{"word": word, "start": start, "end": start + 0.3} for word, start in (("え", 10.0), ("好", 21.0), ("可愛", 21.3))]
    cues = subtitle_layout.lay_out([{"start": 10.0, "end": 22.0, "text": "え好可愛", "words": words}], max_line_width=42, max_lines=2)
    assert [cue["text"] for cue in cues] == ["え", "好可愛"]


def test_a_japanese_line_stays_up_as_long_as_it_takes_to_read():
    """16 characters count as 42, so 2.1 s, and new speech doesn't cut that. A short line gets the hold."""
    line = "帰りは線路を歩いて来るからいい。"
    assert _shown((10.0, 11.0, line), (20.0, 21.0, "はい"), speech_starts=[11.2]) == [(10.0, 12.1, [line]), (20.0, 21.3, ["はい"])]


def test_the_cues_of_a_split_japanese_segment_each_get_their_tail():
    """0.3 s after their own last word, the second one's also where the segment ends before it."""
    words = _words(["昨日の", "夜は", "映画を", "見て", "いたの。"], 10.0) + _words(["それから", "朝まで", "寝て", "いました。"], 16.0)
    segment = {"start": 10.0, "end": 17.5, "text": "".join(word["word"] for word in words), "words": words}
    cues = subtitle_layout.lay_out([segment], max_line_width=42, max_lines=2)
    assert [(cue["start"], cue["end"], cue["text"]) for cue in cues] == [
        (10.0, 12.3, "昨日の夜は映画を見ていたの。"),
        (16.0, 17.9, "それから朝まで寝ていました。"),
    ]


def test_a_sung_japanese_line_leaves_room_for_its_notes(monkeypatch):
    """14 characters and the two notes fill a line, and 15 become two lines."""
    monkeypatch.setattr(config_sung, "SUNG_LINES_MARKS", True)
    song = "いつも心躍る夢を見たいのです"
    assert _cues(song, sung=True)[0][1] == [f"♪ {song} ♪"]
    assert _cues(f"{song}ね", sung=True)[0][1] == ["♪ いつも心躍る夢を", "見たいのですね ♪"]


def test_without_word_times_every_character_gets_the_same_share():
    """A space counts where the text has one, not at every place it may be broken."""
    assert _shown((10.0, 20.0, "彼のiPhone 15は昨日の夜に鳴った。それから朝まで誰もいない部屋で静かに待っていた。")) == [
        (10.0, 14.699, ["彼のiPhone 15は昨日の夜に鳴った。"]),
        (14.783, 19.783, ["それから朝まで誰もいない", "部屋で静かに待っていた。"]),
    ]
