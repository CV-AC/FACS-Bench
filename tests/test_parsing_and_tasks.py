"""Parsers, prompts and question construction."""

from facs_bench.constants import AU_DESCRIPTIONS, BENCHMARK_AUS
from facs_bench.parsing import parse_choice_first, parse_choice_last, parse_yes_no
from facs_bench.tasks import detection, grounding, knowledge


def test_parse_yes_no():
    assert parse_yes_no("Yes.") == 1
    assert parse_yes_no("no") == 0
    assert parse_yes_no("**No**, the brows are relaxed.") == 0
    assert parse_yes_no("<think>maybe yes?</think>\nno") == 0     # complete think span is removed
    assert parse_yes_no("maybe yes? no, wait.\n</think>\n\nyes") == 1   # trace with only the closing tag
    assert parse_yes_no("Unclear.") == 0                         # no decision token -> no
    assert parse_yes_no("") == 0
    # documented caveat of the substring fallback: "eyes" contains "yes"
    assert parse_yes_no("The eyes are open.") == 1


def test_parse_choice():
    assert parse_choice_first("B") == "B" == parse_choice_last("B")
    assert parse_choice_first("b) Lip Corner Puller") == "B"
    assert parse_choice_first("A. because ... not C") == "A"
    assert parse_choice_last("Region A is the brow ... the answer is C") == "C"
    assert parse_choice_first("") == "?" == parse_choice_last("")


def test_detection_prompts():
    p = detection.build_prompt("AU12", with_reference=False)
    assert p == ("You are given a face image.\n"
                 "Determine whether the face shows the following facial action:\n"
                 f"{AU_DESCRIPTIONS['AU12']}\n"
                 "Answer with a single word: yes or no.")
    p = detection.build_prompt("AU12", with_reference=True, use_def=False)
    assert "Determine whether the TARGET face shows AU12." in p
    assert p.startswith("You are given two face images: the first is a NEUTRAL reference face")
    msgs, images = detection.build_messages("AU1", True, "TARGET", "NEUTRAL")
    assert images == ["NEUTRAL", "TARGET"]                       # neutral precedes the target
    assert [c["type"] for c in msgs[0]["content"]] == ["image", "image", "text"]


def test_knowledge_rotations():
    for mode in ("description", "muscle", "region"):
        for au in BENCHMARK_AUS:
            answers = [knowledge.format_prompt(au, rot, mode)[1] for rot in range(4)]
            assert answers == ["A", "B", "C", "D"]              # answer visits every position once
            prompt, _ = knowledge.format_prompt(au, 0, mode)
            assert au in prompt and sum(f"\n  {l}. " in prompt for l in "ABCD") == 4
            table = knowledge.OPTION_SETS[mode][1][au]
            assert len({table["correct"], *table["distractors"]}) == 4
    assert len(knowledge.all_questions()) == 56
    # the correct option of the description vocabulary is the AU's own action name
    for au in BENCHMARK_AUS:
        assert knowledge.AU_DESC[au]["correct"] == au


def test_grounding_overlap_and_prompt():
    assert grounding.overlap([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0
    assert grounding.overlap([0, 0, 1, 1], [0.25, 0.25, 0.5, 0.5]) == 1.0    # containment
    assert abs(grounding.overlap([0, 0, 2, 1], [1, 0, 3, 1]) - 0.5) < 1e-9
    assert "most relevant to AU12?" in grounding.build_prompt("AU12", use_def=False)
    assert AU_DESCRIPTIONS["AU12"] in grounding.build_prompt("AU12")
