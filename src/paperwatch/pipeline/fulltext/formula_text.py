"""A LaTeX formula as one line of plain text, for a reader and for the number check.

arXiv's HTML pages carry the LaTeX source of every formula. `formula_as_text` writes it out:

    3\\times 10^{-4}                    3 × 10^{-4}
    10^{6}                             10^6
    \\mathbf{94.2}{\\scriptstyle\\pm.3}\\%  94.2 ± .3%
    1{,}024                            1,024
    \\frac{a+b}{2}                      (a + b)/2

Symbols and Greek letters become Unicode. Superscripts and subscripts keep their mark, with braces around more than
one word (`x_{i+1}`), so 10^6 cannot turn into 106. Commands that only set the look or the spacing are dropped; an
unknown command leaves its name. The source is untrusted: only a bounded length and nesting are read, and nothing in
it is run or expanded.
"""

from __future__ import annotations

import re
import unicodedata

MAXIMUM_FORMULA_CHARACTERS = 4000  # the longest formula of a usual paper has some hundred
MAXIMUM_NESTING = 40

SUPERSCRIPT_MARK = "^"
SUBSCRIPT_MARK = "_"
THIN_SPACE = "\u2009"  # `\,` between digit groups; passages.clean_passage_text joins the groups
NO_BREAK_SPACE = "\u00a0"


def _table(pairs: str) -> dict[str, str]:
    return {command: text for command, text in (pair.split() for pair in pairs.split(","))}


# Written where they stand, without spaces.
SYMBOL_BY_COMMAND = _table(
    "alpha α, beta β, gamma γ, delta δ, epsilon ε, varepsilon ε, zeta ζ, eta η, theta θ, vartheta θ, iota ι, kappa κ,"
    "lambda λ, mu μ, nu ν, xi ξ, omicron ο, pi π, varpi π, rho ρ, varrho ρ, sigma σ, varsigma ς, tau τ, upsilon υ,"
    "phi φ, varphi φ, chi χ, psi ψ, omega ω, Gamma Γ, Delta Δ, Theta Θ, Lambda Λ, Xi Ξ, Pi Π, Sigma Σ, Upsilon Υ,"
    "Phi Φ, Psi Ψ, Omega Ω, ell l, hbar ħ, imath i, jmath j, infty ∞, partial ∂, nabla ∇, forall ∀, exists ∃,"
    "nexists ∄, emptyset ∅, varnothing ∅, neg ¬, lnot ¬, angle ∠, top ⊤, bot ⊥, prime ′, circ ∘, degree °, bullet •,"
    "star ⋆, ast *, dagger †, ddagger ‡, checkmark ✓, square □, Box □, triangle △, Diamond ◇, diamond ◇, S §,"
    "lx@sectionsign §, P ¶, langle ⟨, rangle ⟩, lfloor ⌊, rfloor ⌋, lceil ⌈, rceil ⌉, lbrace {, rbrace }, lbrack [,"
    "rbrack ], vert |, lvert |, rvert |, mid |, Vert ‖, lVert ‖, rVert ‖, backslash \\, setminus ∖, slash /, dots ...,"
    "ldots ..., dotsc ..., dotsb ..., vdots ..., ddots ..., aleph ℵ, wp ℘, AA Å, euro €, pounds £"
)
# Written with a space on both sides (not inside a superscript or subscript).
OPERATOR_BY_COMMAND = _table(
    "times ×, div ÷, cdot ·, leq ≤, le ≤, leqslant ≤, geq ≥, ge ≥, geqslant ≥, lesssim ≲, gtrsim ≳, ll ≪, gg ≫, lt <,"
    "gt >, neq ≠, ne ≠, approx ≈, simeq ≃, cong ≅, equiv ≡, propto ∝, doteq ≐, triangleq ≜, coloneqq :=, in ∈, ni ∋,"
    "notin ∉, subset ⊂, subseteq ⊆, supset ⊃, supseteq ⊇, subsetneq ⊊, cup ∪, cap ∩, wedge ∧, land ∧, vee ∨, lor ∨,"
    "oplus ⊕, ominus ⊖, otimes ⊗, odot ⊙, perp ⊥, parallel ∥, prec ≺, succ ≻, preceq ⪯, succeq ⪰, to →, rightarrow →,"
    "longrightarrow →, leftarrow ←, longleftarrow ←, gets ←, leftrightarrow ↔, longleftrightarrow ↔, mapsto ↦,"
    "longmapsto ↦, Rightarrow ⇒, Longrightarrow ⇒, implies ⇒, Leftarrow ⇐, impliedby ⇐, Leftrightarrow ⇔,"
    "Longleftrightarrow ⇔, iff ⇔, uparrow ↑, downarrow ↓, nearrow ↗, searrow ↘, hookrightarrow ↪, leadsto ⇝,"
    "rightsquigarrow ⇝, models ⊨, vdash ⊢, asymp ≍, colon :, bmod mod"
)
# Spaced between two values, attached to the value that follows otherwise ("-4", "±0.3", "~5").
SIGN_BY_COMMAND = _table("pm ±, mp ∓, sim ~")
LARGE_OPERATOR_BY_COMMAND = _table(
    "sum ∑, prod ∏, coprod ∐, int ∫, iint ∬, iiint ∭, oint ∮, bigcup ⋃, bigcap ⋂, bigoplus ⊕, bigotimes ⊗,"
    "bigvee ⋁, bigwedge ⋀, bigsqcup ⊔, cdots ..., dotsm ..."
)
COMBINING_ACCENT_BY_COMMAND = {
    "hat": "\u0302",
    "widehat": "\u0302",
    "tilde": "\u0303",
    "widetilde": "\u0303",
    "bar": "\u0304",
    "overline": "\u0304",
    "vec": "\u20d7",
    "dot": "\u0307",
    "ddot": "\u0308",
    "check": "\u030c",
    "breve": "\u0306",
    "mathring": "\u030a",
}
TEXT_COMMANDS = frozenset(
    ["text", "textrm", "textbf", "textit", "textsf", "texttt", "textsc", "textup", "textnormal", "textmd", "emph"]
    + ["mbox", "hbox"]
)
FRACTION_COMMANDS = frozenset(["frac", "dfrac", "tfrac", "cfrac", "nicefrac", "sfrac"])
BINOMIAL_COMMANDS = frozenset(["binom", "dbinom", "tbinom"])
STACKING_COMMANDS = {"overset": SUPERSCRIPT_MARK, "stackrel": SUPERSCRIPT_MARK, "underset": SUBSCRIPT_MARK}
# A delimiter follows; a dot stands for none.
DELIMITER_SIZE_PATTERN = re.compile(r"left|right|middle|[bB]igg?[lrm]?")
# Only the look, or nothing at all: the argument, if there is one, is read like the rest.
STYLE_COMMANDS = frozenset(
    ["displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle", "limits", "nolimits", "displaylimits"]
    + ["rm", "bf", "it", "sf", "tt", "sc", "sl", "em", "cal", "boldmath", "unboldmath", "bfseries", "itshape"]
    + ["mathrm", "mathbf", "mathit", "mathsf", "mathtt", "mathbb", "mathcal", "mathfrak", "mathscr", "mathnormal"]
    + ["boldsymbol", "bm", "bold", "pmb", "operatorname", "mathop", "mathord", "mathbin", "mathrel", "mathopen"]
    + ["mathclose", "mathpunct", "mathinner", "ensuremath", "smash", "underbrace", "overbrace", "underline", "boxed"]
    + ["tiny", "scriptsize", "footnotesize", "small", "normalsize", "large", "Large", "LARGE", "huge", "Huge"]
    + ["cancel", "nonumber", "notag", "hfil", "hfill", "hline", "null", "relax", "strut", "mathstrut", "centering"]
    + ["protect", "leavevmode", "nobreak", "allowbreak"]
)
# How many arguments in front of the text (or altogether) say nothing to a reader: colours, widths, labels.
IGNORED_ARGUMENTS_BY_COMMAND = {
    **dict.fromkeys(["color", "textcolor", "colorbox", "raisebox", "scalebox", "href", "label", "ref"], 1),
    **dict.fromkeys(["eqref", "cite", "tag", "hspace", "vspace", "phantom", "hphantom", "vphantom", "end"], 1),
    **dict.fromkeys(["fcolorbox", "resizebox", "multirow", "multicolumn", "rule"], 2),
}
ENVIRONMENTS_WITH_A_COLUMN_ARGUMENT = frozenset(["array", "tabular", "alignedat", "subarray"])
TEXT_BY_ESCAPED_CHARACTER = {
    **{character: character for character in "{}%$#&_"},
    "|": "‖",
    ",": THIN_SPACE,
    "\\": "; ",  # the next row of a matrix or of a case distinction
    **dict.fromkeys(" :;>\n\t", " "),
}
SIGN_CHARACTERS = frozenset("+-−")
OPERATOR_CHARACTERS = frozenset("=<>≤≥≈≠×÷∈→←·")

SYMBOL_PATTERN = re.compile(
    r"\\(?:[hv]skip|m?kern|mskip)\s*[-+]?[\d.]*\s*(?:pt|em|ex|mu|cm|mm|in|pc|bp|sp)?(?![A-Za-z])"  # a width
    r"|\\[A-Za-z@]+\*?|\\.|\s+|.",
    re.DOTALL,
)
WIDTH_COMMAND_PATTERN = re.compile(r"\\(?:[hv]skip|m?kern|mskip)(?![A-Za-z])")
GROUPED_NUMBER_PATTERN = re.compile(r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3})+(?![\d,])")
START_OF_A_LIST = ("(", "[", "\\{", "\\lbrace")
TYPED_RELATION_PATTERN = re.compile(r"<=(?!>)|>=|!=|:=")
COMMAND_BY_TYPED_RELATION = {"<=": "\\leq ", ">=": "\\geq ", "!=": "\\neq ", ":=": "\\coloneqq "}
# One word, one sign, or one thing in parentheses needs no braces as a superscript or subscript.
SINGLE_SCRIPT_PATTERN = re.compile(r"[^\W_]+|[-+*†‡⋆⊤⊥∘′□]|\([^()\s]*\)")
END_OF_A_VALUE_PATTERN = re.compile(r"[\w)\]}%°′'!∞\u0300-\u036f\u20d7]$")
END_OF_A_NUMBER_PATTERN = re.compile(r"(?<![\w.^{])\d[\d.,]*%?$")
END_OF_A_NAME_PATTERN = re.compile(r"(?<![\w^{])[^\W\d_][^\W_]{1,30}$")
WORD_START_PATTERN = re.compile(r"[^\W\d_]{2}")
WORD_END_PATTERN = re.compile(r"[^\W\d_]{2}$")
SINGLE_DENOMINATOR_PATTERN = re.compile(r"[\d.,]+|[^\W\d_]+(?:[_^](?:[^\W_]+|\{[^{}]*\}))*")
BRACED_PATTERN = re.compile(r"\{[^{}]*\}")
COMPOUND_PATTERN = re.compile(r"[\s+±/-]")
OPERATION_PATTERN = re.compile(r"[+±×÷/=-]")

DOT_BETWEEN_NUMBERS_PATTERN = re.compile(r"(?<=\d)(\s?)·(\s?)(?=\d)")
SPACED_EXPONENT_PATTERN = re.compile(r"(?<=\d)([eE]) ?([-+]) ?(?=\d)")
PLUS_MINUS_AFTER_VALUE_PATTERN = re.compile(r"(?<=[\w)%\]])\s*±\s*(?=[\w(.])")
REPEATED_ROW_END_PATTERN = re.compile(r"(?:; *){2,}")
FACTOR_AFTER_NUMBER_PATTERN = re.compile(r"(?<=\d) ×(?=\s*(?:$|[),;\]]))")  # "2.5×"
SPACE_OUTSIDE_DIGIT_GROUPS_PATTERN = re.compile(
    rf"(?<!\d)[{THIN_SPACE}{NO_BREAK_SPACE}]|"
    rf"[{THIN_SPACE}{NO_BREAK_SPACE}](?!\d{{3}}(?!\d))"
)
SPACE_BEFORE_CLOSING_PATTERN = re.compile(r" +(?=[)\],;!]|\.(?![\d.]))")
SPACE_AFTER_OPENING_PATTERN = re.compile(r"(?<=[(\[]) +")


def formula_as_text(latex: str) -> str:
    """The formula on one line, as the module docstring shows. A longer source than MAXIMUM_FORMULA_CHARACTERS is
    cut there, and the text then ends with "..."."""
    source = _bind_digit_groups(_read_typed_relations(latex[:MAXIMUM_FORMULA_CHARACTERS]))
    symbols = SYMBOL_PATTERN.findall(source)
    if _deepest_nesting(symbols) > MAXIMUM_NESTING:
        symbols = [symbol for symbol in symbols if symbol not in ("{", "}")]
    text = _tidy(_FormulaReader(symbols).read())
    return f"{text} ..." if len(latex) > MAXIMUM_FORMULA_CHARACTERS else text


def script_as_text(mark: str, script: str, text_before: str) -> str:
    """What to write for a superscript (`^`) or subscript (`_`) behind `text_before`: "^6", "^{-4}", "_{i+1}", and
    "°" for a raised ring. A subscript of a number is a remark on it, such as its deviation: "94.2 ± 0.3",
    "94.2 (0.3)"; "94.2_0.3" would be no number any more."""
    script = script.strip()
    if not script:
        return ""
    if mark == SUBSCRIPT_MARK and END_OF_A_NUMBER_PATTERN.search(text_before[-32:]):
        return f" {script}" if script.startswith(("±", "(")) else f" ({script})"
    if mark == SUPERSCRIPT_MARK and script in ("∘", "°"):
        return "°"
    if mark == SUPERSCRIPT_MARK and set(script) == {"′"}:
        return script
    return mark + (script if SINGLE_SCRIPT_PATTERN.fullmatch(script) else f"{{{script}}}")


class _FormulaReader:
    """Writes the symbols of a formula, or of one argument in it, as text."""

    def __init__(self, symbols: list[str], *, is_script: bool = False) -> None:
        self.symbols = symbols
        self.position = 0
        self.is_script = is_script  # inside a superscript or subscript no space stands around a sign
        self.text = ""
        self.word_ended = False  # a word or a script ended here: a letter or digit that follows needs a space
        self.next_operator_is_negated = False

    def read(self) -> str:
        while self.position < len(self.symbols):
            symbol = self.symbols[self.position]
            self.position += 1
            if symbol == "{":
                self._write_group(self._take_until("}"))
            elif symbol in (SUPERSCRIPT_MARK, SUBSCRIPT_MARK):
                self._write_script(symbol, self._take_argument())
            elif len(symbol) > 1 and symbol.startswith("\\"):
                self._write_command(symbol)
            elif symbol in SIGN_CHARACTERS:
                self._write_sign("-" if symbol == "−" else symbol)
            elif symbol in OPERATOR_CHARACTERS:
                self._write_operator(symbol)
            elif symbol in ",;":
                self._write(symbol if self.is_script else f"{symbol} ")
            elif symbol == "~":
                self._write(NO_BREAK_SPACE)
            elif symbol == "&":
                self._write(" ")
            elif symbol != "}" and not symbol.isspace():  # LaTeX ignores spaces in a formula
                self._write(symbol)
        return self.text

    # ---- the arguments that follow ----------------------------------------------------------------------------------

    def _take_until(self, closing_symbol: str) -> list[str]:
        """The symbols up to the matching closing brace or bracket, which is taken too."""
        depth = 0
        start = self.position
        while self.position < len(self.symbols):
            symbol = self.symbols[self.position]
            self.position += 1
            if symbol == closing_symbol and depth == 0:
                return self.symbols[start : self.position - 1]
            depth += (symbol == "{") - (symbol == "}")
        return self.symbols[start:]

    def _take_argument(self) -> list[str]:
        """The next group without its braces, or the next symbol (a command with the groups that follow it)."""
        self._skip_spaces()
        if self.position >= len(self.symbols):
            return []
        start = self.position
        self.position += 1
        if self.symbols[start] == "{":
            return self._take_until("}")
        if self.symbols[start][1:].isalpha():
            while self.position < len(self.symbols) and self.symbols[self.position] == "{":
                self.position += 1
                self._take_until("}")
        return self.symbols[start : self.position]

    def _take_optional_argument(self) -> list[str]:
        self._skip_spaces()
        if self.position < len(self.symbols) and self.symbols[self.position] == "[":
            self.position += 1
            return self._take_until("]")
        return []

    def _skip_spaces(self) -> None:
        while self.position < len(self.symbols) and self.symbols[self.position].isspace():
            self.position += 1

    def _read_argument(self) -> str:
        return _FormulaReader(self._take_argument(), is_script=self.is_script).read().strip()

    # ---- writing ----------------------------------------------------------------------------------------------------

    def _write(self, piece: str) -> None:
        if self.word_ended and piece[:1].isalnum():
            self.text += " "
        self.word_ended = False
        self.text += piece

    def _write_text(self, piece: str) -> None:
        """A piece that may begin or end with a word: "2 log n", "1.5 cm", but "5e-4" and "dx"."""
        if WORD_START_PATTERN.match(piece) and self._follows_a_value():
            self.text += " "
        self._write(piece)
        self.word_ended = WORD_END_PATTERN.search(piece) is not None

    def _follows_a_value(self) -> bool:
        return END_OF_A_VALUE_PATTERN.search(self.text[-1:]) is not None

    def _write_group(self, group: list[str]) -> None:
        if group in ([","], ["-"], ["+"]):  # braces around a sign keep it close: 1{,}024
            self._write(group[0])
            return
        text = _FormulaReader(group, is_script=self.is_script).read()
        has_a_script = self.symbols[self.position : self.position + 1] in ([SUPERSCRIPT_MARK], [SUBSCRIPT_MARK])
        if has_a_script and OPERATION_PATTERN.search(BRACED_PATTERN.sub("", text)):
            text = f"({text.strip()})"
        self._write_text(text)

    def _write_script(self, mark: str, script: list[str]) -> None:
        base = self.text.rstrip(" ")
        space_after_base = self.text[len(base) :]
        script_text = script_as_text(mark, _tidy(_FormulaReader(script, is_script=True).read()), base)
        self.text = base + script_text + space_after_base
        self.word_ended = script_text != "°"

    def _write_operator(self, operator: str) -> None:
        if self.next_operator_is_negated:
            operator = unicodedata.normalize("NFC", f"{operator}\u0338")
            self.next_operator_is_negated = False
        if self.is_script:
            self._write(operator)
        else:
            self.text = f"{self.text.rstrip(' ')} {operator} "
            self.word_ended = False

    def _write_sign(self, sign: str) -> None:
        text_before = self.text.rstrip()
        is_between_values = self.word_ended or END_OF_A_VALUE_PATTERN.search(text_before[-1:]) is not None
        is_part_of_a_name = (  # "Top-1", "log-likelihood"
            sign == "-"
            and "".join(self.symbols[self.position : self.position + 1]).isalnum()
            and END_OF_A_NAME_PATTERN.search(self.text[-32:]) is not None
        )
        if is_between_values and not is_part_of_a_name:
            self._write_operator(sign)
        else:
            self._write(sign)

    def _write_command(self, command: str) -> None:
        name = command[1:].rstrip("*")
        if name in TEXT_BY_ESCAPED_CHARACTER:
            if name == "\\":
                self._take_optional_argument()  # the space between two rows
            self._write(TEXT_BY_ESCAPED_CHARACTER[name])
        elif name in STYLE_COMMANDS:
            return
        elif DELIMITER_SIZE_PATTERN.fullmatch(name):
            self._skip_spaces()
            if self.position < len(self.symbols) and self.symbols[self.position] == ".":
                self.position += 1
        elif name in OPERATOR_BY_COMMAND:
            self._write_operator(OPERATOR_BY_COMMAND[name])
        elif name in SIGN_BY_COMMAND:
            self._write_sign(SIGN_BY_COMMAND[name])
        elif name == "not":
            self.next_operator_is_negated = True
        elif name in SYMBOL_BY_COMMAND:
            self._write(SYMBOL_BY_COMMAND[name])
        elif name in COMBINING_ACCENT_BY_COMMAND:
            self._write_text(_with_accent(self._read_argument(), COMBINING_ACCENT_BY_COMMAND[name]))
        elif name in TEXT_COMMANDS:
            self._write_text(_words_of(self._take_argument()))
        elif name in FRACTION_COMMANDS:
            self._write_fraction(self._read_argument(), self._read_argument())
        elif name == "sqrt":
            self._write_root(
                _FormulaReader(self._take_optional_argument(), is_script=True).read(), self._read_argument()
            )
        elif name in BINOMIAL_COMMANDS:
            self._write(f"({self._read_argument()} choose {self._read_argument()})")
        elif name in STACKING_COMMANDS:
            script = self._take_argument()
            self._write_text(_FormulaReader(self._take_argument(), is_script=self.is_script).read())
            self._write_script(STACKING_COMMANDS[name], script)
        elif name in IGNORED_ARGUMENTS_BY_COMMAND:
            self._take_optional_argument()
            for _argument in range(IGNORED_ARGUMENTS_BY_COMMAND[name]):
                self._take_argument()
            if name.endswith(("space", "phantom")):
                self._write(" ")
        elif name == "begin":
            if "".join(self._take_argument()).rstrip("*") in ENVIRONMENTS_WITH_A_COLUMN_ARGUMENT:
                self._take_optional_argument()
                self._take_argument()
        elif name in ("quad", "qquad", "enspace", "thinspace", "space") or WIDTH_COMMAND_PATTERN.match(command):
            self._write(" ")
        elif name.isalpha():  # a large operator, a function name, or an unknown command
            if self._follows_a_value():
                self.text += " "
            self._write(LARGE_OPERATOR_BY_COMMAND.get(name, name))
            self.word_ended = True

    def _write_fraction(self, numerator: str, denominator: str) -> None:
        if COMPOUND_PATTERN.search(BRACED_PATTERN.sub("", numerator)):
            numerator = f"({numerator})"
        if SINGLE_DENOMINATOR_PATTERN.fullmatch(denominator) is None:
            denominator = f"({denominator})"
        space_before = " " if self._follows_a_value() else ""
        self._write(f"{space_before}{numerator}/{denominator} ")

    def _write_root(self, degree: str, radicand: str) -> None:
        is_compound = SINGLE_DENOMINATOR_PATTERN.fullmatch(radicand) is None
        radicand = f"({radicand})" if is_compound else radicand
        self._write(f"{radicand}^{{1/{degree}}}" if degree else f"√{radicand}")
        self.word_ended = True


def _with_accent(base: str, combining_accent: str) -> str:
    """The accent on a base of one letter ("x̂", "x̂_i"); a longer base is written without it."""
    if base[:1].isalpha() and (len(base) == 1 or base[1] in (SUPERSCRIPT_MARK, SUBSCRIPT_MARK)):
        return base[0] + combining_accent + base[1:]
    return base


def _words_of(text_argument: list[str]) -> str:
    """The argument of a `\\text{...}` command: ordinary words, in which spaces count."""
    pieces: list[str] = []
    for symbol in text_argument:
        name = symbol[1:].rstrip("*")
        if symbol in ("{", "}", "$"):
            continue
        if not name:
            pieces.append(" " if symbol == "~" else symbol)
        elif symbol.startswith("\\"):
            for table in (TEXT_BY_ESCAPED_CHARACTER, SYMBOL_BY_COMMAND, OPERATOR_BY_COMMAND, SIGN_BY_COMMAND):
                if name in table:
                    pieces.append(table[name])
                    break
        else:
            pieces.append(" ")  # a run of spaces
    return "".join(pieces).replace("--", "–")


def _read_typed_relations(latex: str) -> str:
    """The source with `<=`, `!=` ... as one sign. A `>=` after a `<` stays: `<X,Y>=2` is a product."""

    def read(match: re.Match[str]) -> str:
        relation = match.group()
        return relation if relation == ">=" and "<" in latex else COMMAND_BY_TYPED_RELATION[relation]

    return TYPED_RELATION_PATTERN.sub(read, latex)


def _bind_digit_groups(latex: str) -> str:
    """The source with `10,000` as `10{,}000`: one number, although LaTeX would set a space after the comma. Numbers
    in a list stay apart: `\\{100,200,500\\}`, `[1,100]`."""

    def bind(match: re.Match[str]) -> str:
        number = match.group()
        starts_a_list = latex[: match.start()].rstrip()[-7:].endswith(START_OF_A_LIST)
        if ",000" in number or (number.count(",") == 1 and not starts_a_list):
            return number.replace(",", "{,}")
        return number

    return GROUPED_NUMBER_PATTERN.sub(bind, latex)


def _deepest_nesting(symbols: list[str]) -> int:
    depth = deepest = 0
    for symbol in symbols:
        depth = max(0, depth + (symbol == "{") - (symbol == "}"))
        deepest = max(deepest, depth)
    return deepest


def _tidy(text: str) -> str:
    text = SPACE_OUTSIDE_DIGIT_GROUPS_PATTERN.sub(" ", text)
    text = re.sub(r"[ \t\r\n]+", " ", text)
    text = DOT_BETWEEN_NUMBERS_PATTERN.sub(r"\1×\2", text)  # "2·10" could be read as a decimal
    text = SPACED_EXPONENT_PATTERN.sub(r"\1\2", text)
    text = PLUS_MINUS_AFTER_VALUE_PATTERN.sub(" ± ", text)
    text = REPEATED_ROW_END_PATTERN.sub("; ", text)
    text = FACTOR_AFTER_NUMBER_PATTERN.sub("×", text)
    text = SPACE_AFTER_OPENING_PATTERN.sub("", SPACE_BEFORE_CLOSING_PATTERN.sub("", text))
    return unicodedata.normalize("NFC", text.strip(" ;"))
