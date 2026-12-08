"""maru.ifeval's checks against responses that follow and that break each instruction, with the reference
implementation's edge cases: an empty response follows nothing, a separator at the edge is not an empty paragraph,
markdown fences around JSON are allowed."""

import pytest

from maru import ifeval


@pytest.mark.parametrize(
    ("instruction", "kwargs", "kept", "broken"),
    [
        ("punctuation:no_comma", {}, "No commas here.", "One, two."),
        ("startend:quotation", {}, '  "Quoted."  ', '"Only opened.'),
        ("startend:end_checker", {"end_phrase": "Is there anything else?"}, 'Done. is there anything else?"', "Done."),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "say hi. Hi!", "Hi! Say hi."),
        ("combination:two_responses", {}, "First.\n******\nSecond.", "First.\n******\nFirst."),
        ("detectable_format:title", {}, "<<A Title>>\nText", "<< >>\nText"),
        ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "{a: 1}"),
        ("detectable_format:constrained_response", {}, "Thinking... My answer is no.", "No."),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n- two", "* one\n* two\n* three"),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*a* and **b**", "*a* and **  **"),
        ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2},
         "Section 1\nx\nSection 2\ny", "Section 1\nx"),
        ("detectable_content:number_placeholders", {"num_placeholders": 2}, "[name] at [address]", "[name] only"),
        ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Body.\nP.S. More.", "Body. PS more"),
        ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "Body.\np.p.s. more", "Body."),
        ("keywords:existence", {"keywords": ["apple", "pie"]}, "Apple PIE.", "Apple tart."),
        ("keywords:forbidden_words", {"forbidden_words": ["cat"]}, "A category.", "A Cat."),
        ("keywords:frequency", {"keyword": "go", "frequency": 2, "relation": "at least"}, "go go", "go"),
        ("keywords:frequency", {"keyword": "go", "frequency": 2, "relation": "less than"}, "go", "go go"),
        ("keywords:letter_frequency", {"letter": "Z", "let_frequency": 2, "let_relation": "at least"}, "zZ", "z"),
        ("change_case:english_capital", {}, "ALL CAPS, 2 TIMES.", "Not all caps."),
        ("change_case:english_lowercase", {}, "all lower, 2 times.", "Some Upper."),
        ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"},
         "The NASA and FBI.", "The NASA only."),
        ("length_constraints:number_words", {"num_words": 3, "relation": "less than"}, "two words", "one two three"),
        ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"},
         "Dr. Smith came. He left!", "Dr. Smith came at 3.5 p.m. to the U.S. office."),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "***\nOne\n***\nTwo\n***", "One\n***\n***\nTwo"),
        ("length_constraints:nth_paragraph_first_word",
         {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "Then"}, "First.\n\n'Then, more.", "First.\n\nNow."),
    ],
)  # fmt: skip
def test_each_check_keeps_and_breaks(instruction, kwargs, kept, broken):
    assert ifeval.follows(kept, instruction, kwargs)
    assert not ifeval.follows(broken, instruction, kwargs)


def test_an_empty_response_follows_nothing():
    assert not ifeval.follows("   ", "punctuation:no_comma", {})


def test_unset_kwargs_are_dropped():
    assert ifeval.follows("a, b", "punctuation:no_comma", {"num_words": None}) is False
    assert ifeval.follows("ab", "punctuation:no_comma", {"num_words": None})


def test_the_sentence_splitter_keeps_abbreviations_decimals_and_sites():
    assert ifeval.split_into_sentences("Mr. Lee paid 3.50 at shop.com today. Then he left... Why?") == [
        "Mr. Lee paid 3.50 at shop.com today.",
        "Then he left...",
        "Why?",
    ]


def test_an_instruction_with_no_check_is_refused():
    assert "language:response_language" not in ifeval.CHECKS
    with pytest.raises(KeyError):
        ifeval.follows("Bonjour", "language:response_language", {"language": "fr"})
