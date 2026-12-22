"""LaTeX formulas as plain text: what the reader sees and what the number check can read.

The number that matters most is a power of ten: a PDF's text loses the superscript, so 10^6 reads as 106.
"""

from __future__ import annotations

import time

import pytest

from paperwatch.pipeline.fulltext.formula_text import MAXIMUM_FORMULA_CHARACTERS, formula_as_text, script_as_text
from paperwatch.pipeline.fulltext.passages import clean_passage_text
from paperwatch.roles.evidence_checks import find_numbers_backed_by_passage

NUMBERS = [
    (r"10^{6}", "10^6"),
    (r"3\times 10^{-4}", "3 × 10^{-4}"),
    (r"2\cdot 10^{-4}", "2 × 10^{-4}"),  # "2·10" could be read as a decimal
    (r"\mathbf{94.2}", "94.2"),
    (r"90.72\%", "90.72%"),
    (r"1{,}024", "1,024"),
    (r"10,000", "10,000"),
    (r"\{100,200,500\}", "{100, 200, 500}"),
    (r"[1,100]", "[1, 100]"),
    (r"\mathbf{94.2}{\scriptstyle\,\pm\,0.3}", "94.2 ± 0.3"),
    (r"94.2\pm 0.3", "94.2 ± 0.3"),
    (r"\pm 0.3", "±0.3"),
    (r"94.2_{\pm 0.3}", "94.2 ± 0.3"),  # a deviation set as a subscript: "94.2_0.3" would be no number
    (r"94.2_{(0.3)}", "94.2 (0.3)"),
    (r"94.2^{*}", "94.2^*"),
    (r"x=-0.5", "x = -0.5"),
    (r"0.1-0.5", "0.1 - 0.5"),
    (r"p<.05", "p < .05"),
    (r"p<=0.05", "p ≤ 0.05"),
    (r"\geq 90\%", "≥ 90%"),
    (r"\sim 5", "~5"),
    (r"1\mathrm{e}{-4}", "1e-4"),
    (r"5\text{e-}4", "5e-4"),
    (r"2.5\times", "2.5×"),
    (r"224\times 224", "224 × 224"),
    (r"1.5\text{\,}\mathrm{cm}", "1.5 cm"),
    (r"45^{\circ}", "45°"),
    (r"37\,^{\circ}\mathrm{C}", "37 °C"),
]
LETTERS_AND_SIGNS = [
    (r"\alpha\leq\beta", "α ≤ β"),
    (r"x\approx y", "x ≈ y"),
    (r"x\not\in A", "x ∉ A"),
    (r"x_{i+1}^{2}y", "x_{i+1}^2 y"),
    (r"d_{\text{model}}=512", "d_model = 512"),
    (r"\hat{y}_{i}-y_{i}", "ŷ_i - y_i"),
    (r"\frac{1}{n}\sum_{i=1}^{n}x_{i}", "1/n ∑_{i=1}^n x_i"),
    (r"\frac{a+b}{2\sigma^{2}}", "(a + b)/(2σ^2)"),
    (r"\sqrt{x+1}", "√(x + 1)"),
    (r"O(n\log n)", "O(n log n)"),
    (r"\text{Top-1}", "Top-1"),
    (r"\text{FID}\downarrow", "FID ↓"),
    (r"\operatorname*{arg\,max}_{x}f(x)", "arg max_x f(x)"),
    (r"p(x\mid y)", "p(x|y)"),
    (r"<X,Y>=2", "< X, Y > = 2"),
    (r"f(x)=\begin{cases}1&\text{if }x>0\\ 0&\text{otherwise}\end{cases}", "f(x) = 1 if x > 0; 0 otherwise"),
    (r"\left[\begin{array}{cc}1&0\\ 0&1\end{array}\right]", "[1 0; 0 1]"),
    (r"\underbrace{a+b}_{\text{sum}}", "(a + b)_sum"),
    (r"\unknown{abc}", "unknown abc"),
]
ONLY_LOOK_AND_SPACE = [
    (r"\color[rgb]{1,0,0}5.2", "5.2"),  # the red, green and blue of a colour are no numbers of the paper
    (r"\textcolor{red}{5.2}", "5.2"),
    (r"\hskip 10.00002pt x\hspace{3em}y", "x y"),
    (r"\phantom{0}5.2", "5.2"),
    (r"\displaystyle\bf{2.4\pm 2.8}", "2.4 ± 2.8"),
    (r"\ref{eq:1}", ""),
]


@pytest.mark.parametrize(("latex", "text"), NUMBERS + LETTERS_AND_SIGNS + ONLY_LOOK_AND_SPACE)
def test_a_formula_reads_like_the_paper_prints_it(latex, text):
    assert clean_passage_text(formula_as_text(latex)) == text


@pytest.mark.parametrize("latex", [r"1\,000\,000", r"1~000~000", r"1{,}000{,}000", "1,000,000"])
def test_a_number_in_digit_groups_stays_one_number(latex):
    assert clean_passage_text(formula_as_text(latex)).replace(",", "") == "1000000"


@pytest.mark.parametrize("latex", [r"\mathbf{94.2}_{\pm 0.3}", r"94.2^{*}", r"94.2\%", r"\text{94.2}\pm 0.3"])
def test_the_number_check_finds_the_value_of_a_table_cell(latex):
    backed = find_numbers_backed_by_passage(formula_as_text(latex))
    assert backed & {"94.2", "94.2%"}


@pytest.mark.parametrize(
    ("mark", "script", "text_before", "text"),
    [
        ("^", "6", "10", "^6"),
        ("^", "-4", "10", "^{-4}"),
        ("_", "2", "H", "_2"),
        ("_", "0.3", "The score is 94.2", " (0.3)"),
        ("^", "∘", "45", "°"),
        ("^", " ", "x", ""),
    ],
)
def test_raised_and_lowered_text_keeps_its_mark(mark, script, text_before, text):
    assert script_as_text(mark, script, text_before) == text


def test_a_raised_number_typed_as_such_keeps_its_exponent():
    assert clean_passage_text("10⁶ steps, 3 × 10⁻⁴, 10¹² and 5 m²") == "10^6 steps, 3 × 10^{-4}, 10^12 and 5 m^2"


def test_a_hostile_formula_costs_little():
    started = time.perf_counter()
    for latex in ("{" * 100_000, r"\frac" * 20_000, r"\sqrt{" * 20_000, "^" * 100_000, "x_{" * 50_000, "\\" * 100_001):
        assert len(formula_as_text(latex)) < 10 * MAXIMUM_FORMULA_CHARACTERS
    assert time.perf_counter() - started < 20  # below a second when written


def test_a_formula_beyond_the_limit_is_cut_and_says_so():
    text = formula_as_text("x+" * MAXIMUM_FORMULA_CHARACTERS)
    assert text.startswith("x + x + x") and text.endswith(" ...")
    assert text.count("x") == MAXIMUM_FORMULA_CHARACTERS // 2
