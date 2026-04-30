"""
TinyLang Mini Compiler Front-End
=================================
A complete compiler pipeline implementing:
  - Lexical Analysis (Scanner/Tokenizer)
  - Recursive Descent Parser
  - Abstract Syntax Tree (AST)
  - Symbol Table & Scope Handling
  - Semantic Analysis
  - Intermediate Representation (Three-Address Code)

Supports: variable declarations, assignment, arithmetic/relational
          expressions, if-else, while loops, and block scope.
"""

import sys
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import List, Optional, Any


# =============================================================================
#  LEXER + TOKEN SYSTEM
# =============================================================================

class TokenType(Enum):
    # Literals
    INTEGER     = auto()
    FLOAT       = auto()
    IDENTIFIER  = auto()

    # Keywords
    KW_INT      = auto()
    KW_FLOAT    = auto()
    KW_IF       = auto()
    KW_ELSE     = auto()
    KW_WHILE    = auto()
    KW_PRINT    = auto()

    # Arithmetic operators
    PLUS        = auto()
    MINUS       = auto()
    STAR        = auto()
    SLASH       = auto()

    # Relational operators
    LT          = auto()
    GT          = auto()
    EQ_EQ       = auto()
    NEQ         = auto()
    LTE         = auto()
    GTE         = auto()

    # Assignment
    EQUALS      = auto()

    # Delimiters
    LPAREN      = auto()
    RPAREN      = auto()
    LBRACE      = auto()
    RBRACE      = auto()
    SEMICOLON   = auto()

    # Special
    EOF         = auto()


KEYWORDS = {
    'int':   TokenType.KW_INT,
    'float': TokenType.KW_FLOAT,
    'if':    TokenType.KW_IF,
    'else':  TokenType.KW_ELSE,
    'while': TokenType.KW_WHILE,
    'print': TokenType.KW_PRINT,
}


@dataclass
class Token:
    type:    TokenType
    lexeme:  str
    line:    int

    def __repr__(self):
        return f"Token({self.type.name}, '{self.lexeme}', line={self.line})"


class LexerError(Exception):
    pass


class Lexer:
    """
    Student 1 — Scans source text and produces a token stream.
    """

    def __init__(self, source: str):
        self.source  = source
        self.pos     = 0
        self.line    = 1
        self.tokens: List[Token] = []

    # ------------------------------------------------------------------ helpers

    def _current(self) -> str:
        return self.source[self.pos] if self.pos < len(self.source) else '\0'

    def _peek(self) -> str:
        nxt = self.pos + 1
        return self.source[nxt] if nxt < len(self.source) else '\0'

    def _advance(self) -> str:
        ch = self.source[self.pos]
        self.pos += 1
        if ch == '\n':
            self.line += 1
        return ch

    def _match(self, expected: str) -> bool:
        if self.pos < len(self.source) and self.source[self.pos] == expected:
            self.pos += 1
            return True
        return False

    def _add(self, ttype: TokenType, lexeme: str):
        self.tokens.append(Token(ttype, lexeme, self.line))

    # ------------------------------------------------------------------ public

    def tokenize(self) -> List[Token]:
        while self.pos < len(self.source):
            self._scan_token()
        self._add(TokenType.EOF, '')
        return self.tokens

    def _scan_token(self):
        ch = self._advance()

        # Skip whitespace
        if ch in (' ', '\t', '\r', '\n'):
            return

        # Skip single-line comments
        if ch == '/' and self._current() == '/':
            while self._current() not in ('\n', '\0'):
                self._advance()
            return

        simple = {
            '+': TokenType.PLUS,
            '-': TokenType.MINUS,
            '*': TokenType.STAR,
            '/': TokenType.SLASH,
            '(': TokenType.LPAREN,
            ')': TokenType.RPAREN,
            '{': TokenType.LBRACE,
            '}': TokenType.RBRACE,
            ';': TokenType.SEMICOLON,
        }
        if ch in simple:
            self._add(simple[ch], ch)
            return

        # Two-char operators
        if ch == '<':
            if self._match('='):
                self._add(TokenType.LTE, '<=')
            else:
                self._add(TokenType.LT, '<')
            return
        if ch == '>':
            if self._match('='):
                self._add(TokenType.GTE, '>=')
            else:
                self._add(TokenType.GT, '>')
            return
        if ch == '=':
            if self._match('='):
                self._add(TokenType.EQ_EQ, '==')
            else:
                self._add(TokenType.EQUALS, '=')
            return
        if ch == '!':
            if self._match('='):
                self._add(TokenType.NEQ, '!=')
                return
            raise LexerError(f"Line {self.line}: unexpected character '!'")

        # Numbers (int or float)
        if ch.isdigit():
            start = self.pos - 1
            while self._current().isdigit():
                self._advance()
            if self._current() == '.' and self._peek().isdigit():
                self._advance()  # consume '.'
                while self._current().isdigit():
                    self._advance()
                lexeme = self.source[start:self.pos]
                self._add(TokenType.FLOAT, lexeme)
            else:
                lexeme = self.source[start:self.pos]
                self._add(TokenType.INTEGER, lexeme)
            return

        # Identifiers / keywords
        if ch.isalpha() or ch == '_':
            start = self.pos - 1
            while self._current().isalnum() or self._current() == '_':
                self._advance()
            lexeme = self.source[start:self.pos]
            ttype  = KEYWORDS.get(lexeme, TokenType.IDENTIFIER)
            self._add(ttype, lexeme)
            return

        raise LexerError(f"Line {self.line}: unknown character '{ch}'")


# =============================================================================
#  PARSER + AST
# =============================================================================

# ------------------------------------------------------------------ AST Nodes

class ASTNode:
    pass


@dataclass
class ProgramNode(ASTNode):
    statements: List[ASTNode]


@dataclass
class VarDeclNode(ASTNode):
    var_type: str
    name:     str
    line:     int


@dataclass
class AssignNode(ASTNode):
    name:  str
    value: ASTNode
    line:  int


@dataclass
class BinOpNode(ASTNode):
    op:    str
    left:  ASTNode
    right: ASTNode


@dataclass
class UnaryOpNode(ASTNode):
    op:      str
    operand: ASTNode


@dataclass
class NumberNode(ASTNode):
    value: Any          # int or float


@dataclass
class IdentNode(ASTNode):
    name: str
    line: int


@dataclass
class IfNode(ASTNode):
    condition:  ASTNode
    then_block: ASTNode
    else_block: Optional[ASTNode]


@dataclass
class WhileNode(ASTNode):
    condition: ASTNode
    body:      ASTNode


@dataclass
class BlockNode(ASTNode):
    statements: List[ASTNode]


@dataclass
class PrintNode(ASTNode):
    value: ASTNode


# ------------------------------------------------------------------ Parser

class ParseError(Exception):
    pass


class Parser:
    """
    Student 2 — Recursive descent parser; builds an AST.

    Grammar (simplified):
      program     -> statement* EOF
      statement   -> decl | assign | if_stmt | while_stmt | print_stmt | block
      decl        -> ('int'|'float') IDENT ';'
      assign      -> IDENT '=' expr ';'
      if_stmt     -> 'if' '(' expr ')' block ( 'else' block )?
      while_stmt  -> 'while' '(' expr ')' block
      print_stmt  -> 'print' '(' expr ')' ';'
      block       -> '{' statement* '}'
      expr        -> rel_expr
      rel_expr    -> add_expr ( ('<'|'>'|'=='|'!='|'<='|'>=') add_expr )?
      add_expr    -> mul_expr ( ('+'|'-') mul_expr )*
      mul_expr    -> unary   ( ('*'|'/') unary   )*
      unary       -> '-' unary | primary
      primary     -> NUMBER | IDENT | '(' expr ')'
    """

    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos    = 0

    # ---------------------------------------------------------------- helpers

    def _current(self) -> Token:
        return self.tokens[self.pos]

    def _peek(self, offset=1) -> Token:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else self.tokens[-1]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if tok.type != TokenType.EOF:
            self.pos += 1
        return tok

    def _check(self, *types: TokenType) -> bool:
        return self._current().type in types

    def _match(self, *types: TokenType) -> Optional[Token]:
        if self._check(*types):
            return self._advance()
        return None

    def _expect(self, ttype: TokenType, msg: str) -> Token:
        if self._current().type == ttype:
            return self._advance()
        tok = self._current()
        raise ParseError(f"Line {tok.line}: {msg} (got '{tok.lexeme}')")

    # --------------------------------------------------------------- grammar

    def parse(self) -> ProgramNode:
        stmts = []
        while not self._check(TokenType.EOF):
            stmts.append(self._statement())
        return ProgramNode(stmts)

    def _statement(self) -> ASTNode:
        if self._check(TokenType.KW_INT, TokenType.KW_FLOAT):
            return self._decl()
        if self._check(TokenType.IDENTIFIER):
            # lookahead: IDENT '=' is an assignment
            if self._peek().type == TokenType.EQUALS:
                return self._assign()
            raise ParseError(
                f"Line {self._current().line}: expected '=' after identifier")
        if self._check(TokenType.KW_IF):
            return self._if_stmt()
        if self._check(TokenType.KW_WHILE):
            return self._while_stmt()
        if self._check(TokenType.KW_PRINT):
            return self._print_stmt()
        if self._check(TokenType.LBRACE):
            return self._block()
        tok = self._current()
        raise ParseError(f"Line {tok.line}: unexpected token '{tok.lexeme}'")

    def _decl(self) -> VarDeclNode:
        type_tok = self._advance()
        name_tok = self._expect(TokenType.IDENTIFIER, "expected variable name")
        self._expect(TokenType.SEMICOLON, "expected ';' after declaration")
        return VarDeclNode(type_tok.lexeme, name_tok.lexeme, type_tok.line)

    def _assign(self) -> AssignNode:
        name_tok = self._advance()
        self._expect(TokenType.EQUALS, "expected '='")
        value = self._expr()
        self._expect(TokenType.SEMICOLON, "expected ';' after assignment")
        return AssignNode(name_tok.lexeme, value, name_tok.line)

    def _if_stmt(self) -> IfNode:
        self._advance()  # consume 'if'
        self._expect(TokenType.LPAREN, "expected '(' after 'if'")
        cond = self._expr()
        self._expect(TokenType.RPAREN, "expected ')' after condition")
        then_block = self._block()
        else_block = None
        if self._match(TokenType.KW_ELSE):
            else_block = self._block()
        return IfNode(cond, then_block, else_block)

    def _while_stmt(self) -> WhileNode:
        self._advance()  # consume 'while'
        self._expect(TokenType.LPAREN, "expected '(' after 'while'")
        cond = self._expr()
        self._expect(TokenType.RPAREN, "expected ')' after condition")
        body = self._block()
        return WhileNode(cond, body)

    def _print_stmt(self) -> PrintNode:
        self._advance()  # consume 'print'
        self._expect(TokenType.LPAREN, "expected '(' after 'print'")
        val = self._expr()
        self._expect(TokenType.RPAREN, "expected ')'")
        self._expect(TokenType.SEMICOLON, "expected ';'")
        return PrintNode(val)

    def _block(self) -> BlockNode:
        self._expect(TokenType.LBRACE, "expected '{'")
        stmts = []
        while not self._check(TokenType.RBRACE, TokenType.EOF):
            stmts.append(self._statement())
        self._expect(TokenType.RBRACE, "expected '}'")
        return BlockNode(stmts)

    def _expr(self) -> ASTNode:
        return self._rel_expr()

    def _rel_expr(self) -> ASTNode:
        left = self._add_expr()
        rel_ops = (TokenType.LT, TokenType.GT, TokenType.EQ_EQ,
                   TokenType.NEQ, TokenType.LTE, TokenType.GTE)
        op_tok = self._match(*rel_ops)
        if op_tok:
            right = self._add_expr()
            return BinOpNode(op_tok.lexeme, left, right)
        return left

    def _add_expr(self) -> ASTNode:
        node = self._mul_expr()
        while self._check(TokenType.PLUS, TokenType.MINUS):
            op   = self._advance().lexeme
            right = self._mul_expr()
            node  = BinOpNode(op, node, right)
        return node

    def _mul_expr(self) -> ASTNode:
        node = self._unary()
        while self._check(TokenType.STAR, TokenType.SLASH):
            op    = self._advance().lexeme
            right = self._unary()
            node  = BinOpNode(op, node, right)
        return node

    def _unary(self) -> ASTNode:
        if self._check(TokenType.MINUS):
            op = self._advance().lexeme
            return UnaryOpNode(op, self._unary())
        return self._primary()

    def _primary(self) -> ASTNode:
        tok = self._current()
        if tok.type == TokenType.INTEGER:
            self._advance()
            return NumberNode(int(tok.lexeme))
        if tok.type == TokenType.FLOAT:
            self._advance()
            return NumberNode(float(tok.lexeme))
        if tok.type == TokenType.IDENTIFIER:
            self._advance()
            return IdentNode(tok.lexeme, tok.line)
        if tok.type == TokenType.LPAREN:
            self._advance()
            node = self._expr()
            self._expect(TokenType.RPAREN, "expected ')'")
            return node
        raise ParseError(f"Line {tok.line}: unexpected token '{tok.lexeme}'")


# =============================================================================
# SYMBOL TABLE + SEMANTIC ANALYSIS + IR GENERATION
# =============================================================================

# ---------------------------------------------------------------- Symbol Table

class SemanticError(Exception):
    pass


class SymbolTable:
    """
    Scoped symbol table using a stack of dicts.
    Each dict maps name -> type_str.
    """

    def __init__(self):
        self.scopes: List[dict] = [{}]   # global scope

    def push_scope(self):
        self.scopes.append({})

    def pop_scope(self):
        if len(self.scopes) > 1:
            self.scopes.pop()

    def declare(self, name: str, var_type: str, line: int):
        if name in self.scopes[-1]:
            raise SemanticError(
                f"Line {line}: duplicate declaration of '{name}'")
        self.scopes[-1][name] = var_type

    def lookup(self, name: str, line: int) -> str:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        raise SemanticError(f"Line {line}: undeclared variable '{name}'")

    def is_declared_in_current_scope(self, name: str) -> bool:
        return name in self.scopes[-1]


# ---------------------------------------------------------------- Semantic Analyzer

class SemanticAnalyzer:
    """
    Student 3 — Walks the AST, checks semantics, annotates types.
    Returns a dict: node id -> inferred type string.
    """

    def __init__(self):
        self.symbols  = SymbolTable()
        self.types: dict = {}          # id(node) -> 'int' | 'float'

    def analyze(self, node: ASTNode) -> str:
        method = getattr(self, f'_visit_{type(node).__name__}', None)
        if method is None:
            raise SemanticError(f"No visitor for {type(node).__name__}")
        return method(node)

    # ---- visitors

    def _visit_ProgramNode(self, node: ProgramNode):
        for stmt in node.statements:
            self.analyze(stmt)

    def _visit_BlockNode(self, node: BlockNode):
        self.symbols.push_scope()
        for stmt in node.statements:
            self.analyze(stmt)
        self.symbols.pop_scope()

    def _visit_VarDeclNode(self, node: VarDeclNode):
        self.symbols.declare(node.name, node.var_type, node.line)

    def _visit_AssignNode(self, node: AssignNode):
        lhs_type = self.symbols.lookup(node.name, node.line)
        rhs_type = self.analyze(node.value)
        # Basic type-mismatch check: int = float is an error
        if lhs_type == 'int' and rhs_type == 'float':
            raise SemanticError(
                f"Line {node.line}: type mismatch — cannot assign float to int '{node.name}'")
        self.types[id(node)] = lhs_type

    def _visit_BinOpNode(self, node: BinOpNode) -> str:
        lt = self.analyze(node.left)
        rt = self.analyze(node.right)
        # Promote to float if either operand is float
        result = 'float' if 'float' in (lt, rt) else 'int'
        self.types[id(node)] = result
        return result

    def _visit_UnaryOpNode(self, node: UnaryOpNode) -> str:
        t = self.analyze(node.operand)
        self.types[id(node)] = t
        return t

    def _visit_NumberNode(self, node: NumberNode) -> str:
        t = 'float' if isinstance(node.value, float) else 'int'
        self.types[id(node)] = t
        return t

    def _visit_IdentNode(self, node: IdentNode) -> str:
        t = self.symbols.lookup(node.name, node.line)
        self.types[id(node)] = t
        return t

    def _visit_IfNode(self, node: IfNode):
        self.analyze(node.condition)
        self.analyze(node.then_block)
        if node.else_block:
            self.analyze(node.else_block)

    def _visit_WhileNode(self, node: WhileNode):
        self.analyze(node.condition)
        self.analyze(node.body)

    def _visit_PrintNode(self, node: PrintNode):
        self.analyze(node.value)


# ---------------------------------------------------------------- IR Generator

class IRGenerator:
    """
    Student 3 — Generates Three-Address Code (TAC) from the AST.
    """

    def __init__(self):
        self._temp_count  = 0
        self._label_count = 0
        self.instructions: List[str] = []

    # ---- helpers

    def _new_temp(self) -> str:
        self._temp_count += 1
        return f"t{self._temp_count}"

    def _new_label(self) -> str:
        self._label_count += 1
        return f"L{self._label_count}"

    def _emit(self, instr: str):
        self.instructions.append(instr)

    # ---- public

    def generate(self, node: ASTNode) -> List[str]:
        self._visit(node)
        return self.instructions

    def _visit(self, node: ASTNode) -> Optional[str]:
        method = getattr(self, f'_ir_{type(node).__name__}', None)
        if method is None:
            raise Exception(f"No IR visitor for {type(node).__name__}")
        return method(node)

    # ---- IR visitors

    def _ir_ProgramNode(self, node: ProgramNode):
        for stmt in node.statements:
            self._visit(stmt)

    def _ir_BlockNode(self, node: BlockNode):
        for stmt in node.statements:
            self._visit(stmt)

    def _ir_VarDeclNode(self, node: VarDeclNode):
        self._emit(f"decl {node.var_type} {node.name}")

    def _ir_AssignNode(self, node: AssignNode) -> None:
        val = self._visit(node.value)
        self._emit(f"{node.name} = {val}")

    def _ir_BinOpNode(self, node: BinOpNode) -> str:
        l = self._visit(node.left)
        r = self._visit(node.right)
        t = self._new_temp()
        self._emit(f"{t} = {l} {node.op} {r}")
        return t

    def _ir_UnaryOpNode(self, node: UnaryOpNode) -> str:
        operand = self._visit(node.operand)
        t = self._new_temp()
        self._emit(f"{t} = {node.op}{operand}")
        return t

    def _ir_NumberNode(self, node: NumberNode) -> str:
        return str(node.value)

    def _ir_IdentNode(self, node: IdentNode) -> str:
        return node.name

    def _ir_IfNode(self, node: IfNode):
        cond = self._visit(node.condition)
        l_then  = self._new_label()
        l_after = self._new_label()

        if node.else_block:
            l_else = self._new_label()
            self._emit(f"if {cond} goto {l_then}")
            self._emit(f"goto {l_else}")
        else:
            self._emit(f"if {cond} goto {l_then}")
            self._emit(f"goto {l_after}")

        self._emit(f"{l_then}:")
        self._visit(node.then_block)
        self._emit(f"goto {l_after}")

        if node.else_block:
            self._emit(f"{l_else}:")
            self._visit(node.else_block)
            self._emit(f"goto {l_after}")

        self._emit(f"{l_after}:")

    def _ir_WhileNode(self, node: WhileNode):
        l_start = self._new_label()
        l_body  = self._new_label()
        l_after = self._new_label()

        self._emit(f"{l_start}:")
        cond = self._visit(node.condition)
        self._emit(f"if {cond} goto {l_body}")
        self._emit(f"goto {l_after}")
        self._emit(f"{l_body}:")
        self._visit(node.body)
        self._emit(f"goto {l_start}")
        self._emit(f"{l_after}:")

    def _ir_PrintNode(self, node: PrintNode):
        val = self._visit(node.value)
        self._emit(f"print {val}")


# =============================================================================
# PIPELINE  —  putting it all together
# =============================================================================

def print_tokens(tokens: List[Token]):
    print("\n" + "="*60)
    print("  TOKEN STREAM")
    print("="*60)
    for tok in tokens:
        if tok.type != TokenType.EOF:
            print(f"  {tok}")

def print_ast(node: ASTNode, indent: int = 0):
    prefix = "  " * indent
    name   = type(node).__name__

    if isinstance(node, ProgramNode):
        print(f"{prefix}Program")
        for s in node.statements:
            print_ast(s, indent + 1)
    elif isinstance(node, BlockNode):
        print(f"{prefix}Block")
        for s in node.statements:
            print_ast(s, indent + 1)
    elif isinstance(node, VarDeclNode):
        print(f"{prefix}VarDecl({node.var_type} {node.name})")
    elif isinstance(node, AssignNode):
        print(f"{prefix}Assign({node.name})")
        print_ast(node.value, indent + 1)
    elif isinstance(node, BinOpNode):
        print(f"{prefix}BinOp({node.op})")
        print_ast(node.left,  indent + 1)
        print_ast(node.right, indent + 1)
    elif isinstance(node, UnaryOpNode):
        print(f"{prefix}UnaryOp({node.op})")
        print_ast(node.operand, indent + 1)
    elif isinstance(node, NumberNode):
        print(f"{prefix}Number({node.value})")
    elif isinstance(node, IdentNode):
        print(f"{prefix}Ident({node.name})")
    elif isinstance(node, IfNode):
        print(f"{prefix}If")
        print(f"{prefix}  [condition]")
        print_ast(node.condition, indent + 2)
        print(f"{prefix}  [then]")
        print_ast(node.then_block, indent + 2)
        if node.else_block:
            print(f"{prefix}  [else]")
            print_ast(node.else_block, indent + 2)
    elif isinstance(node, WhileNode):
        print(f"{prefix}While")
        print(f"{prefix}  [condition]")
        print_ast(node.condition, indent + 2)
        print(f"{prefix}  [body]")
        print_ast(node.body, indent + 2)
    elif isinstance(node, PrintNode):
        print(f"{prefix}Print")
        print_ast(node.value, indent + 1)
    else:
        print(f"{prefix}{name}")


def run_pipeline(source: str, label: str = "Program"):
    print(f"\n{'#'*60}")
    print(f"  COMPILING: {label}")
    print(f"{'#'*60}")
    print("\n--- Source Code ---")
    for i, line in enumerate(source.strip().splitlines(), 1):
        print(f"  {i:3}: {line}")

    # --- Stage 1: Lexer
    try:
        lexer  = Lexer(source)
        tokens = lexer.tokenize()
    except LexerError as e:
        print(f"\n[LEXER ERROR] {e}")
        return

    print_tokens(tokens)

    # --- Stage 2: Parser
    print("\n" + "="*60)
    print("  ABSTRACT SYNTAX TREE")
    print("="*60)
    try:
        parser = Parser(tokens)
        ast    = parser.parse()
        print_ast(ast)
    except ParseError as e:
        print(f"\n[PARSE ERROR] {e}")
        return

    # --- Stage 3: Semantic Analysis
    print("\n" + "="*60)
    print("  SEMANTIC ANALYSIS")
    print("="*60)
    try:
        analyzer = SemanticAnalyzer()
        analyzer.analyze(ast)
        print("  No semantic errors found.")
    except SemanticError as e:
        print(f"\n[SEMANTIC ERROR] {e}")
        return

    # --- Stage 4: IR Generation
    print("\n" + "="*60)
    print("  THREE-ADDRESS CODE (IR)")
    print("="*60)
    ir_gen = IRGenerator()
    ir     = ir_gen.generate(ast)
    for instr in ir:
        print(f"  {instr}")


# =============================================================================
# TEST PROGRAMS
# =============================================================================

def run_tests():

    # ---- Test 1: Basic arithmetic + assignment
    run_pipeline("""
int x;
int y;
int z;
x = 10;
y = 3;
z = x + y * 2;
print(z);
""", label="Test 1 — Arithmetic & Assignment")

    # ---- Test 2: if-else
    run_pipeline("""
int a;
int b;
a = 5;
b = 10;
if (a < b) {
    a = a + 1;
} else {
    b = b - 1;
}
print(a);
print(b);
""", label="Test 2 — If-Else")

    # ---- Test 3: while loop
    run_pipeline("""
int i;
int sum;
i = 0;
sum = 0;
while (i < 5) {
    sum = sum + i;
    i = i + 1;
}
print(sum);
""", label="Test 3 — While Loop")

    # ---- Test 4: nested scopes
    run_pipeline("""
int x;
x = 1;
{
    int x;
    x = 99;
    print(x);
}
print(x);
""", label="Test 4 — Nested Scope (shadow variable)")

    # ---- Test 5: float arithmetic
    run_pipeline("""
float pi;
float r;
float area;
pi = 3.14;
r = 5.0;
area = pi * r * r;
print(area);
""", label="Test 5 — Float Arithmetic")

    # ---- Test 6: Semantic error — undeclared variable
    print(f"\n{'#'*60}")
    print("  TEST 6 — Expected Error: Undeclared Variable")
    print(f"{'#'*60}")
    run_pipeline("""
int x;
x = y + 1;
""", label="Test 6 — Undeclared Variable")

    # ---- Test 7: Semantic error — duplicate declaration
    run_pipeline("""
int x;
int x;
""", label="Test 7 — Duplicate Declaration")

    # ---- Test 8: Semantic error — type mismatch
    run_pipeline("""
int result;
float val;
val = 3.14;
result = val;
""", label="Test 8 — Type Mismatch (float -> int)")

    # ---- Test 9: Complex program
    run_pipeline("""
// Collatz-style loop
int n;
int steps;
n = 27;
steps = 0;
while (n > 1) {
    if (n == 1) {
        n = n - 1;
    } else {
        n = n - 1;
        steps = steps + 1;
    }
}
print(steps);
""", label="Test 9 — Complex Nested Control Flow")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Run a source file passed as argument
        with open(sys.argv[1]) as f:
            source = f.read()
        run_pipeline(source, label=sys.argv[1])
    else:
        run_tests()