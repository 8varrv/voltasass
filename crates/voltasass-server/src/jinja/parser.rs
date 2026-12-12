use super::lexer::{lex_expr, Block, Tok};
use super::{JinjaError, JinjaValue};

// 3. AST & Parsers
// ============================================================================

#[derive(Debug, Clone)]
pub(super) enum Stmt {
    Text(String),
    Output(Expr),
    If {
        branches: Vec<(Expr, Vec<Stmt>)>,
        else_body: Vec<Stmt>,
    },
    For {
        var: String,
        second_var: Option<String>,
        iter: Expr,
        body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    Set {
        target: SetTarget,
        expr: Expr,
    },
    Macro {
        name: String,
        params: Vec<(String, Option<Expr>)>,
        body: Vec<Stmt>,
    },
    Generation(Vec<Stmt>),
}

#[derive(Debug, Clone)]
pub(super) enum SetTarget {
    Var(String),
    Attr(String, String),
}

#[derive(Debug, Clone)]
pub(super) enum Expr {
    Literal(JinjaValue),
    Var(String),
    List(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Test {
        expr: Box<Expr>,
        test_name: String,
        negated: bool,
    },
    Filter {
        expr: Box<Expr>,
        name: String,
        args: Vec<CallArg>,
    },
    Attr {
        obj: Box<Expr>,
        name: String,
    },
    Index {
        obj: Box<Expr>,
        index: Box<Expr>,
    },
    Slice {
        obj: Box<Expr>,
        start: Option<Box<Expr>>,
        end: Option<Box<Expr>>,
        step: Option<Box<Expr>>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<CallArg>,
    },
}

#[derive(Debug, Clone)]
pub(super) enum CallArg {
    Pos(Expr),
    Kw(String, Expr),
}

#[derive(Debug, Clone, Copy)]
pub(super) enum UnaryOp {
    Not,
    Neg,
    Pos,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum BinOp {
    Or,
    And,
    Eq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Tilde,
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
}

pub(super) fn parse_blocks(blocks: &[Block]) -> Result<Vec<Stmt>, JinjaError> {
    let mut idx = 0;
    let stmts = parse_stmt_list(blocks, &mut idx, &[])?;
    if idx != blocks.len() {
        return Err(JinjaError::Parse("unexpected trailing block".into()));
    }
    Ok(stmts)
}

fn stmt_keyword(s: &str) -> &str {
    s.split_whitespace().next().unwrap_or("")
}

fn parse_stmt_list(
    blocks: &[Block],
    idx: &mut usize,
    stop_keywords: &[&str],
) -> Result<Vec<Stmt>, JinjaError> {
    let mut out = Vec::new();
    while *idx < blocks.len() {
        match &blocks[*idx] {
            Block::Text(t) => {
                out.push(Stmt::Text(t.clone()));
                *idx += 1;
            }
            Block::Expr(e) => {
                let expr = parse_expr_str(e)?;
                out.push(Stmt::Output(expr));
                *idx += 1;
            }
            Block::Stmt(raw) => {
                let kw = stmt_keyword(raw);
                if stop_keywords.contains(&kw) {
                    return Ok(out);
                }
                match kw {
                    "if" => {
                        let cond_src = raw[2..].trim();
                        let mut branches = Vec::new();
                        let cond = parse_expr_str(cond_src)?;
                        *idx += 1;
                        let body = parse_stmt_list(blocks, idx, &["elif", "else", "endif"])?;
                        branches.push((cond, body));

                        let mut else_body = Vec::new();
                        loop {
                            if *idx >= blocks.len() {
                                return Err(JinjaError::Parse("unclosed {% if %} block".into()));
                            }
                            let Block::Stmt(next_raw) = &blocks[*idx] else {
                                unreachable!()
                            };
                            match stmt_keyword(next_raw) {
                                "elif" => {
                                    let c = parse_expr_str(next_raw[4..].trim())?;
                                    *idx += 1;
                                    let b =
                                        parse_stmt_list(blocks, idx, &["elif", "else", "endif"])?;
                                    branches.push((c, b));
                                }
                                "else" => {
                                    *idx += 1;
                                    else_body = parse_stmt_list(blocks, idx, &["endif"])?;
                                }
                                "endif" => {
                                    *idx += 1;
                                    break;
                                }
                                other => {
                                    return Err(JinjaError::Parse(format!(
                                        "unexpected tag '{other}' inside if block"
                                    )));
                                }
                            }
                        }
                        out.push(Stmt::If {
                            branches,
                            else_body,
                        });
                    }
                    "for" => {
                        let rest = raw[3..].trim();
                        let (var, second_var, iter) = parse_for_header(rest)?;
                        *idx += 1;
                        let body = parse_stmt_list(blocks, idx, &["else", "endfor"])?;
                        let mut else_body = Vec::new();
                        if *idx < blocks.len() {
                            if let Block::Stmt(next_raw) = &blocks[*idx] {
                                if stmt_keyword(next_raw) == "else" {
                                    *idx += 1;
                                    else_body = parse_stmt_list(blocks, idx, &["endfor"])?;
                                }
                            }
                        }
                        if *idx >= blocks.len() {
                            return Err(JinjaError::Parse("unclosed {% for %} block".into()));
                        }
                        if let Block::Stmt(end_raw) = &blocks[*idx] {
                            if stmt_keyword(end_raw) != "endfor" {
                                return Err(JinjaError::Parse(format!(
                                    "expected endfor, got '{end_raw}'"
                                )));
                            }
                        }
                        *idx += 1;
                        out.push(Stmt::For {
                            var,
                            second_var,
                            iter,
                            body,
                            else_body,
                        });
                    }
                    "set" => {
                        let rest = raw[3..].trim();
                        let (target, expr) = parse_set_stmt(rest)?;
                        out.push(Stmt::Set { target, expr });
                        *idx += 1;
                    }
                    "macro" => {
                        let rest = raw[5..].trim();
                        let (name, params) = parse_macro_header(rest)?;
                        *idx += 1;
                        let body = parse_stmt_list(blocks, idx, &["endmacro"])?;
                        if *idx >= blocks.len() {
                            return Err(JinjaError::Parse("unclosed {% macro %} block".into()));
                        }
                        if let Block::Stmt(end_raw) = &blocks[*idx] {
                            if stmt_keyword(end_raw) != "endmacro" {
                                return Err(JinjaError::Parse(format!(
                                    "expected endmacro, got '{end_raw}'"
                                )));
                            }
                        }
                        *idx += 1;
                        out.push(Stmt::Macro { name, params, body });
                    }
                    "generation" => {
                        *idx += 1;
                        let body = parse_stmt_list(blocks, idx, &["endgeneration"])?;
                        if *idx >= blocks.len() {
                            return Err(JinjaError::Parse(
                                "unclosed {% generation %} block".into(),
                            ));
                        }
                        if let Block::Stmt(end_raw) = &blocks[*idx] {
                            if stmt_keyword(end_raw) != "endgeneration" {
                                return Err(JinjaError::Parse(format!(
                                    "expected endgeneration, got '{end_raw}'"
                                )));
                            }
                        }
                        *idx += 1;
                        out.push(Stmt::Generation(body));
                    }
                    other => {
                        return Err(JinjaError::Parse(format!(
                            "unsupported statement tag '{{% {other} %}}'"
                        )));
                    }
                }
            }
        }
    }
    Ok(out)
}

fn parse_for_header(src: &str) -> Result<(String, Option<String>, Expr), JinjaError> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(&toks);
    let var = p.expect_ident()?;
    let second_var = if p.eat(&Tok::Comma) {
        Some(p.expect_ident()?)
    } else {
        None
    };
    if !p.eat_ident("in") {
        return Err(JinjaError::Parse("expected 'in' in for loop".into()));
    }
    let iter = p.parse_expr()?;
    if !p.at_end() {
        return Err(JinjaError::Parse("trailing tokens in for loop".into()));
    }
    Ok((var, second_var, iter))
}

fn parse_macro_header(src: &str) -> Result<(String, Vec<(String, Option<Expr>)>), JinjaError> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(&toks);
    let name = p.expect_ident()?;
    if !p.eat(&Tok::LParen) {
        return Err(JinjaError::Parse("expected '(' in macro definition".into()));
    }
    let mut params = Vec::new();
    if !p.eat(&Tok::RParen) {
        loop {
            let param = p.expect_ident()?;
            let default = if p.eat(&Tok::Eq) {
                Some(p.parse_expr()?)
            } else {
                None
            };
            params.push((param, default));
            if p.eat(&Tok::Comma) {
                if p.eat(&Tok::RParen) {
                    break;
                }
                continue;
            }
            if p.eat(&Tok::RParen) {
                break;
            }
            return Err(JinjaError::Parse(
                "expected ',' or ')' in macro parameter list".into(),
            ));
        }
    }
    if !p.at_end() {
        return Err(JinjaError::Parse(
            "trailing tokens in macro definition".into(),
        ));
    }
    Ok((name, params))
}

fn parse_set_stmt(src: &str) -> Result<(SetTarget, Expr), JinjaError> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(&toks);
    let name = p.expect_ident()?;
    let target = if p.eat(&Tok::Dot) {
        let attr = p.expect_ident()?;
        SetTarget::Attr(name, attr)
    } else {
        SetTarget::Var(name)
    };
    if !p.eat(&Tok::Eq) {
        return Err(JinjaError::Parse("expected '=' in set statement".into()));
    }
    let expr = p.parse_expr()?;
    if !p.at_end() {
        return Err(JinjaError::Parse("trailing tokens in set statement".into()));
    }
    Ok((target, expr))
}

fn parse_expr_str(src: &str) -> Result<Expr, JinjaError> {
    let toks = lex_expr(src)?;
    let mut p = ExprParser::new(&toks);
    let expr = p.parse_expr()?;
    if !p.at_end() {
        return Err(JinjaError::Parse(format!(
            "unexpected trailing token {:?} in expression '{src}'",
            p.peek()
        )));
    }
    Ok(expr)
}

struct ExprParser<'a> {
    toks: &'a [Tok],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(toks: &'a [Tok]) -> Self {
        Self { toks, pos: 0 }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.toks.len()
    }

    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }

    fn peek_n(&self, n: usize) -> Option<&'a Tok> {
        self.toks.get(self.pos + n)
    }

    fn next(&mut self) -> Option<&'a Tok> {
        let t = self.toks.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, target: &Tok) -> bool {
        if self.peek() == Some(target) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn is_ident(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(s)) if s == kw)
    }

    fn eat_ident(&mut self, kw: &str) -> bool {
        if self.is_ident(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_ident(&mut self) -> Result<String, JinjaError> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s.clone()),
            other => Err(JinjaError::Parse(format!(
                "expected identifier, got {:?}",
                other
            ))),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, JinjaError> {
        let expr = self.parse_or()?;
        if self.eat_ident("if") {
            let cond = self.parse_or()?;
            let else_expr = if self.eat_ident("else") {
                self.parse_expr()?
            } else {
                Expr::Literal(JinjaValue::Str(String::new()))
            };
            return Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_expr: Box::new(expr),
                else_expr: Box::new(else_expr),
            });
        }
        Ok(expr)
    }

    fn parse_or(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_and()?;
        while self.eat_ident("or") {
            let right = self.parse_and()?;
            left = Expr::Binary {
                op: BinOp::Or,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_not()?;
        while self.eat_ident("and") {
            let right = self.parse_not()?;
            left = Expr::Binary {
                op: BinOp::And,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Expr, JinjaError> {
        if self.eat_ident("not") {
            let expr = self.parse_not()?;
            return Ok(Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(expr),
            });
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_concat()?;
        loop {
            if self.eat(&Tok::EqEq) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Eq,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::NotEq) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::NotEq,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Lt) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Lt,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Le) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Le,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Gt) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Gt,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Ge) {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::Ge,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat_ident("in") {
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::In,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.is_ident("not")
                && matches!(self.peek_n(1), Some(Tok::Ident(s)) if s == "in")
            {
                self.pos += 2;
                let right = self.parse_concat()?;
                left = Expr::Binary {
                    op: BinOp::NotIn,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat_ident("is") {
                let negated = self.eat_ident("not");
                let test_name = self.expect_ident()?;
                left = Expr::Test {
                    expr: Box::new(left),
                    test_name,
                    negated,
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_concat(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_add()?;
        while self.eat(&Tok::Tilde) {
            let right = self.parse_add()?;
            left = Expr::Binary {
                op: BinOp::Tilde,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_add(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_mul()?;
        loop {
            if self.eat(&Tok::Plus) {
                let right = self.parse_mul()?;
                left = Expr::Binary {
                    op: BinOp::Add,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Minus) {
                let right = self.parse_mul()?;
                left = Expr::Binary {
                    op: BinOp::Sub,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Expr, JinjaError> {
        let mut left = self.parse_unary()?;
        loop {
            if self.eat(&Tok::Star) {
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    op: BinOp::Mul,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Slash) {
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    op: BinOp::Div,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::DoubleSlash) {
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    op: BinOp::FloorDiv,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else if self.eat(&Tok::Percent) {
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    op: BinOp::Mod,
                    left: Box::new(left),
                    right: Box::new(right),
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, JinjaError> {
        if self.eat(&Tok::Minus) {
            let expr = self.parse_unary()?;
            return Ok(Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(expr),
            });
        }
        if self.eat(&Tok::Plus) {
            let expr = self.parse_unary()?;
            return Ok(Expr::Unary {
                op: UnaryOp::Pos,
                expr: Box::new(expr),
            });
        }
        self.parse_filter()
    }

    fn parse_filter(&mut self) -> Result<Expr, JinjaError> {
        let mut expr = self.parse_postfix()?;
        while self.eat(&Tok::Pipe) {
            let name = self.expect_ident()?;
            let args = if self.eat(&Tok::LParen) {
                self.parse_call_args()?
            } else {
                Vec::new()
            };
            expr = Expr::Filter {
                expr: Box::new(expr),
                name,
                args,
            };
        }
        Ok(expr)
    }

    fn parse_postfix(&mut self) -> Result<Expr, JinjaError> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&Tok::Dot) {
                let name = self.expect_ident()?;
                expr = Expr::Attr {
                    obj: Box::new(expr),
                    name,
                };
            } else if self.eat(&Tok::LParen) {
                let args = self.parse_call_args()?;
                expr = Expr::Call {
                    callee: Box::new(expr),
                    args,
                };
            } else if self.eat(&Tok::LBracket) {
                expr = self.parse_index_or_slice(expr)?;
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_index_or_slice(&mut self, obj: Expr) -> Result<Expr, JinjaError> {
        let first = if self.peek() == Some(&Tok::Colon) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        if self.eat(&Tok::Colon) {
            let second = if matches!(self.peek(), Some(Tok::Colon | Tok::RBracket)) {
                None
            } else {
                Some(self.parse_expr()?)
            };
            let third = if self.eat(&Tok::Colon) {
                if self.peek() == Some(&Tok::RBracket) {
                    None
                } else {
                    Some(self.parse_expr()?)
                }
            } else {
                None
            };
            if !self.eat(&Tok::RBracket) {
                return Err(JinjaError::Parse("expected ']' after slice".into()));
            }
            Ok(Expr::Slice {
                obj: Box::new(obj),
                start: first.map(Box::new),
                end: second.map(Box::new),
                step: third.map(Box::new),
            })
        } else {
            if !self.eat(&Tok::RBracket) {
                return Err(JinjaError::Parse("expected ']' after index".into()));
            }
            let idx = first.ok_or_else(|| JinjaError::Parse("empty index".into()))?;
            Ok(Expr::Index {
                obj: Box::new(obj),
                index: Box::new(idx),
            })
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, JinjaError> {
        let mut args = Vec::new();
        if self.eat(&Tok::RParen) {
            return Ok(args);
        }
        loop {
            if let (Some(Tok::Ident(k)), Some(Tok::Eq)) = (self.peek(), self.peek_n(1)) {
                let key = k.clone();
                self.pos += 2;
                let val = self.parse_expr()?;
                args.push(CallArg::Kw(key, val));
            } else {
                args.push(CallArg::Pos(self.parse_expr()?));
            }
            if self.eat(&Tok::Comma) {
                if self.eat(&Tok::RParen) {
                    break;
                }
                continue;
            }
            if self.eat(&Tok::RParen) {
                break;
            }
            return Err(JinjaError::Parse("expected ',' or ')' in call args".into()));
        }
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, JinjaError> {
        match self.next() {
            Some(Tok::Int(n)) => Ok(Expr::Literal(JinjaValue::Int(*n))),
            Some(Tok::Float(f)) => Ok(Expr::Literal(JinjaValue::Float(*f))),
            Some(Tok::Str(s)) => Ok(Expr::Literal(JinjaValue::Str(s.clone()))),
            Some(Tok::Ident(s)) => match s.as_str() {
                "true" | "True" => Ok(Expr::Literal(JinjaValue::Bool(true))),
                "false" | "False" => Ok(Expr::Literal(JinjaValue::Bool(false))),
                "none" | "None" => Ok(Expr::Literal(JinjaValue::None)),
                _ => Ok(Expr::Var(s.clone())),
            },
            Some(Tok::LParen) => {
                if self.eat(&Tok::RParen) {
                    return Ok(Expr::List(Vec::new()));
                }
                let first = self.parse_expr()?;
                if self.eat(&Tok::Comma) {
                    let mut items = vec![first];
                    if !self.eat(&Tok::RParen) {
                        loop {
                            items.push(self.parse_expr()?);
                            if self.eat(&Tok::Comma) {
                                if self.eat(&Tok::RParen) {
                                    break;
                                }
                                continue;
                            }
                            if self.eat(&Tok::RParen) {
                                break;
                            }
                            return Err(JinjaError::Parse("expected ',' or ')' in tuple".into()));
                        }
                    }
                    Ok(Expr::List(items))
                } else {
                    if !self.eat(&Tok::RParen) {
                        return Err(JinjaError::Parse("expected ')'".into()));
                    }
                    Ok(first)
                }
            }
            Some(Tok::LBracket) => {
                let mut items = Vec::new();
                if !self.eat(&Tok::RBracket) {
                    loop {
                        items.push(self.parse_expr()?);
                        if self.eat(&Tok::Comma) {
                            if self.eat(&Tok::RBracket) {
                                break;
                            }
                            continue;
                        }
                        if self.eat(&Tok::RBracket) {
                            break;
                        }
                        return Err(JinjaError::Parse("expected ',' or ']' in list".into()));
                    }
                }
                Ok(Expr::List(items))
            }
            Some(Tok::LBrace) => {
                let mut entries = Vec::new();
                if !self.eat(&Tok::RBrace) {
                    loop {
                        let k = self.parse_expr()?;
                        if !self.eat(&Tok::Colon) {
                            return Err(JinjaError::Parse("expected ':' in dict".into()));
                        }
                        let v = self.parse_expr()?;
                        entries.push((k, v));
                        if self.eat(&Tok::Comma) {
                            if self.eat(&Tok::RBrace) {
                                break;
                            }
                            continue;
                        }
                        if self.eat(&Tok::RBrace) {
                            break;
                        }
                        return Err(JinjaError::Parse("expected ',' or '}' in dict".into()));
                    }
                }
                Ok(Expr::Dict(entries))
            }
            other => Err(JinjaError::Parse(format!(
                "unexpected token {:?} in expression",
                other
            ))),
        }
    }
}

// ============================================================================
