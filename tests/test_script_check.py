from uzlex.answer import _foreign_list

CYR_Q, LAT_Q = "Қандай муддат?", "Qanday muddat?"


def test_whole_latin_word_in_cyrillic_answer():
    assert _foreign_list("ўртача hosildorlik асосида", CYR_Q) == ["hosildorlik"]


def test_word_mixing_scripts():
    assert _foreign_list("фермер паytдан бошлаб", CYR_Q) == ["паytдан"]


def test_cyrillic_word_in_latin_answer():
    assert _foreign_list("bu yerda слово bor", LAT_Q) == ["слово"]


def test_abbreviations_and_status_line_allowed():
    assert _foreign_list("STATUS: ANSWERED\nЛБҲ ва LBH [1]", CYR_Q) == []
