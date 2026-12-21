"""Map Python and C-family source to the text used by content_identity.

Keep the lexical work here. Rule versions, JSON and the choice of files to
hash live in content_identity. Build tools still consume the original bytes.
"""

import ast
import codecs
import io
import tokenize
from bisect import bisect_right
from operator import itemgetter

_BOM = b'\xef\xbb\xbf'
_TRIGRAPH_TAILS = '=/\'()!<>-'
_RAW_STRING_PREFIXES = ('R', 'LR', 'uR', 'UR', 'u8R')
_HEADER_DIRECTIVES = ('include', 'include_next', 'import', 'embed')
_HEADER_OPERATORS = ('__has_include', '__has_include_next', '__has_embed')
_C_BLANK = ' \t\f\v'
_PY_BLANK = ' \t\f'


def identity_error(name, reason):
    return ValueError(f'E_IDENTITY_SOURCE: {name}: {reason}')


def utf8(raw, name):
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError(f'identity input must be bytes, got {type(raw).__name__}')
    raw = bytes(raw)
    if raw.startswith(_BOM):
        raise identity_error(name, 'byte order mark')
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise identity_error(name, f'not UTF-8 ({exc.reason} at byte {exc.start})') from None


def _source_text(raw, name):
    """UTF-8 text with '\\n' line ends. A carriage return that is not part of '\\r\\n' is refused."""
    text = utf8(raw, name).replace('\r\n', '\n')
    if '\r' in text:
        raise identity_error(name, 'carriage return without line feed')
    return text


def _docstring(node):
    if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
        return None
    first = node.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return first
    return None


class _PythonOffsets:
    """Convert token (character) and AST (UTF-8 byte) columns to offsets in the same text."""

    def __init__(self, text, name):
        self.text = text
        self.name = name
        self.lines = text.split('\n')
        self.starts = [0]
        for line in self.lines[:-1]:
            self.starts.append(self.starts[-1] + len(line) + 1)

    def token(self, position):
        row, column = position
        if not 1 <= row <= len(self.lines) or not 0 <= column <= len(self.lines[row - 1]):
            raise identity_error(self.name, f'token position {position} outside the source')
        return self.starts[row - 1] + column

    def node(self, row, column):
        line = self.lines[row - 1]
        if not line.isascii():
            try:
                column = len(line.encode('utf-8')[:column].decode('utf-8'))
            except UnicodeDecodeError:
                raise identity_error(self.name, f'node offset inside a character at line {row}') from None
        return self.token((row, column))


def _parse_python(raw, name):
    text = _source_text(raw, name)
    try:
        encoding = tokenize.detect_encoding(io.BytesIO(bytes(raw)).readline)[0]
        codec = codecs.lookup(encoding).name
    except (SyntaxError, LookupError) as exc:
        raise identity_error(name, f'encoding declaration: {exc}') from None
    if codec != 'utf-8':
        raise identity_error(name, f'encoding declaration {encoding!r} is not utf-8')
    try:
        tree = ast.parse(text)
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (SyntaxError, ValueError, tokenize.TokenError, RecursionError) as exc:
        raise identity_error(name, f'{type(exc).__name__}: {exc}') from None
    return _PythonOffsets(text, name), tree, tokens


def _token_spans(offsets, tokens):
    """Keep each literal as one span, including any nested f-string or t-string fields."""
    text, name = offsets.text, offsets.name
    at = offsets.token
    strings = []
    comments = []
    open_starts = []
    for token in tokens:
        kind = tokenize.tok_name[token.type]
        if token.type == tokenize.COMMENT:
            a, b = at(token.start), at(token.end)
            if text[a:b] != token.string or not token.string.startswith('#') or text[b : b + 1] not in ('', '\n'):
                raise identity_error(name, f'comment token at {token.start} does not match the source')
            comments.append((a, b))
        elif token.type == tokenize.STRING:
            if not open_starts:
                strings.append((at(token.start), at(token.end)))
        elif kind.endswith('STRING_START'):
            open_starts.append(at(token.start))
        elif kind.endswith('STRING_END'):
            if not open_starts:
                raise identity_error(name, f'string end without start at {token.start}')
            a = open_starts.pop()
            if not open_starts:
                strings.append((a, at(token.end)))
    if open_starts:
        raise identity_error(name, 'string start without end')
    for a, b in strings:
        if b - a < 2 or text[b - 1] not in '"\'' or not (text[a] in '"\'' or text[a].isalpha()):
            raise identity_error(name, f'string token at offset {a} does not match the source')
    return strings, comments


def _docstring_spans(offsets, tree):
    """Check each AST range against the exact substring we are about to remove."""
    removed = []
    for node in ast.walk(tree):
        first = _docstring(node)
        if first is None:
            continue
        a = offsets.node(first.lineno, first.col_offset)
        b = offsets.node(first.end_lineno, first.end_col_offset)
        try:
            again = ast.parse(offsets.text[a:b], mode='eval').body
        except (SyntaxError, ValueError):
            again = None
        if not isinstance(again, ast.Constant) or again.value != first.value.value:
            raise identity_error(offsets.name, f'docstring span at line {first.lineno} does not match the source')
        removed.append((a, b))
    return sorted(removed)


def _inside(spans, offset):
    """Is offset in any of the sorted, disjoint, half-open ranges?"""
    i = bisect_right(spans, offset, key=itemgetter(0)) - 1
    return i >= 0 and offset < spans[i][1]


def _python_spans(offsets, tree, tokens):
    strings, comments = _token_spans(offsets, tokens)
    docs = _docstring_spans(offsets, tree)
    literals = [span for span in strings if not _inside(docs, span[0])]
    # A comment within a string belongs to it, whether the string is kept
    # (a replacement field) or removed (a parenthesized docstring).
    standalone = [(a, b) for a, b in comments if not _inside(literals, a) and not _inside(docs, a)]
    return sorted([(a, b, False) for a, b in docs + standalone] + [(a, b, True) for a, b in literals])


def _join_python(text, name, spans):
    """Strip trailing blanks and empty lines only in the code between spans."""
    out = []
    current = []

    def end_line():
        line = ''.join(current).rstrip(_PY_BLANK)
        current.clear()
        if line:
            out.append(line)
        elif out and out[-1].endswith('\\'):
            out.append('')  # the empty line ends the logical line that the backslash continued

    def code(piece):
        parts = piece.split('\n')
        current.append(parts[0])
        for part in parts[1:]:
            end_line()
            current.append(part)

    position = 0
    for a, b, keep in spans:
        if a < position:
            raise identity_error(name, f'overlapping spans at offset {a}')
        code(text[position:a])
        if keep:
            current.append(text[a:b])  # a string literal: its own newlines do not end a line here
        position = b
    code(text[position:])
    end_line()
    return '\n'.join(out) + '\n'


def python_text(raw, name='<python>'):
    """Normalize Python for identity. Removing a sole docstring can leave an empty body."""
    offsets, tree, tokens = _parse_python(raw, name)
    spans = _python_spans(offsets, tree, tokens)
    return _join_python(offsets.text, name, spans)


def _splice_c_lines(text, name):
    """Reject ambiguous escapes before removing backslash-newline pairs."""
    k = text.find('??')
    while k >= 0:
        if text[k + 2 : k + 3] and text[k + 2] in _TRIGRAPH_TAILS:
            raise identity_error(name, f'trigraph {text[k : k + 3]!r}')
        k = text.find('??', k + 1)
    k = text.find('\\')
    while k >= 0:
        j = k + 1
        while text[j : j + 1] and text[j] in _C_BLANK:
            j += 1
        if j > k + 1 and text[j : j + 1] in ('\n', ''):
            raise identity_error(name, 'backslash separated from the line end by blanks')
        k = text.find('\\', k + 1)
    return text.replace('\\\n', '')


def _c_literal_end(text, i):
    """Index after the literal that opens at text[i], or the end of the line when the closing quote is missing."""
    quote = text[i]
    n = len(text)
    j = i + 1
    while j < n:
        c = text[j]
        if c == '\n':
            return j
        if c == '\\' and j + 1 < n and text[j + 1] != '\n':
            j += 2
            continue
        j += 1
        if c == quote:
            return j
    return n


def _c_word(c):
    return c == '_' or c.isalnum() or ord(c) > 127


def _c_number_end(text, i):
    """Skip a preprocessing number, including digit separators and exponent signs."""
    j = i + 1
    while j < len(text):
        c = text[j]
        if c in 'eEpP' and text[j + 1 : j + 2] in ('+', '-'):
            j += 2
        elif c == "'" and j + 1 < len(text) and _c_word(text[j + 1]):
            j += 2
        elif c == '.' or _c_word(c):
            j += 1
        else:
            break
    return j


def _c_word_end(text, i, name):
    j = i + 1
    while j < len(text) and _c_word(text[j]):
        j += 1
    word = text[i:j]
    if word in _RAW_STRING_PREFIXES and text[j : j + 1] == '"':
        raise identity_error(name, 'raw string literal')
    if word in _HEADER_OPERATORS:
        raise identity_error(name, f'{word} is not supported')
    return j


_START, _HASH, _HEADER, _BODY = range(4)


def _c_token(text, i, state, name):
    """Return the end and new line state for one token outside comments."""
    c = text[i]
    if c == '\n':
        return i + 1, _START
    if c in _C_BLANK:
        return i + 1, state
    if c == '<' and state == _HEADER:
        end = text.find('>', i)
        line_end = text.find('\n', i)
        if end < 0 or 0 <= line_end < end:
            raise identity_error(name, 'unterminated header name')
        return end + 1, _BODY
    if c in '"\'':
        return _c_literal_end(text, i), _BODY
    if c.isdigit() or (c == '.' and text[i + 1 : i + 2].isdigit()):
        return _c_number_end(text, i), _BODY
    if _c_word(c):
        end = _c_word_end(text, i, name)
        directive = state == _HASH and text[i:end] in _HEADER_DIRECTIVES
        return end, _HEADER if directive else _BODY
    if state == _START and text.startswith('%:', i):
        raise identity_error(name, 'directive spelled with a digraph')
    return i + 1, _HASH if state == _START and c == '#' else _BODY


def _c_without_comments(text, name):
    """A comment contributes one space and leaves the directive state alone."""
    out = []
    i, state = 0, _START
    while i < len(text):
        if text[i] == '/' and text.startswith('//', i):
            end = text.find('\n', i)
            i = len(text) if end < 0 else end
            out.append(' ')
        elif text[i] == '/' and text.startswith('/*', i):
            end = text.find('*/', i + 2)
            if end < 0:
                raise identity_error(name, 'unterminated block comment')
            i = end + 2
            out.append(' ')
        else:
            end, state = _c_token(text, i, state, name)
            out.append(text[i:end])
            i = end
    return ''.join(out)


def c_text(raw, name='<c>'):
    """Normalize C, C++, CUDA and Metal. Refuse unsupported forms instead of hashing raw bytes."""
    spliced = _splice_c_lines(_source_text(raw, name), name)
    text = _c_without_comments(spliced, name)
    lines = (line.rstrip(_C_BLANK) for line in text.split('\n'))
    return '\n'.join(line for line in lines if line) + '\n'
