"""Word search beyond English: accents, other scripts, other languages' commonest words."""
from engram import Mind
from engram._words import words


def test_accented_words_stay_whole_and_match_without_accents():
    assert words("Perché la città è così cara?") == ["citta", "cosi", "cara"]
    assert words("perche la citta e cosi cara") == words("Perché la città è così cara?")
    assert words("Café crème") == words("cafe creme")


def test_other_scripts_are_words_too():
    assert words("Москва зимой") == ["москва", "зимои"]
    assert words("Αθήνα") == ["αθηνα"]


def test_chinese_japanese_and_korean_runs_are_cut_into_pairs():
    assert words("我喜欢喝咖啡") == ["我喜", "喜欢", "欢喝", "喝咖", "咖啡"]
    assert words("咖啡 coffee") == ["咖啡", "coffe"]
    assert words("猫") == ["猫"]


def test_plain_english_reads_as_before():
    assert words("He was running late to the store") == ["he", "runn", "late", "stor"]
    # short names that are other languages' common words stay searchable
    for name in ("nas", "os", "ci", "est", "em", "die", "mit"):
        assert words(f"the {name} box") == [name, "box"]


def test_recall_finds_italian_notes_by_their_words():
    m = Mind(None)
    want = m.remember("La riunione con il fornitore è spostata a giovedì, in città.")
    m.remember("Ho comprato il latte e il pane.")
    m.remember("Il treno per Milano parte alle otto.")
    assert m.recall("quando è la riunione col fornitore?", limit=1)[0].id == want
    assert m.recall("giovedi citta", limit=1)[0].id == want  # typed without accents


def test_recall_finds_chinese_notes():
    m = Mind(None)
    want = m.remember("我每天早上喝咖啡")
    m.remember("周末去公园散步")
    assert m.recall("咖啡", limit=1)[0].id == want
