from uzlex.normalize import retrieval_key


def test_scripts_converge():
    assert (retrieval_key("Ўзбекистон Республикаси")
            == retrieval_key("Oʻzbekiston Respublikasi") == "ozbekiston respublikasi")


def test_ye_rule():
    assert retrieval_key("Ер") == "yer"
    assert retrieval_key("Президент") == "prezident"


def test_special_letters():
    assert retrieval_key("қонун ҳукумат шаҳар чорак юрист ёш") == \
        "qonun hukumat shahar chorak yurist yosh"


def test_apostrophe_variants_and_case():
    assert retrieval_key("oʻ o' o‘ gʻ") == "o o o g"
    assert retrieval_key("UChUN") == "uchun"


def test_loanword_rules():
    assert retrieval_key("сентябрдаги") == "sentabrdagi"
    assert retrieval_key("Октябр") == "oktabr"
    assert retrieval_key("бюджети") == "budjeti"
    assert retrieval_key("коррупция акциядорлик") == "korrupsiya aksiyadorlik"


def test_ts_after_vowel():
    assert retrieval_key("конституция ратификация инвестиция") == \
        "konstitutsiya ratifikatsiya investitsiya"
