use std::collections::BTreeMap;

use super::parser::{BinOp, CallArg, Expr, SetTarget, Stmt, UnaryOp};
use super::{JinjaError, JinjaValue};

// 4. Evaluator
// ============================================================================

#[derive(Clone)]
struct MacroDef {
    params: Vec<(String, Option<Expr>)>,
    body: Vec<Stmt>,
}

pub(super) struct Env {
    scopes: Vec<BTreeMap<String, JinjaValue>>,
    macros: BTreeMap<String, MacroDef>,
}

impl Env {
    pub(super) fn new(globals: BTreeMap<String, JinjaValue>) -> Self {
        Self {
            scopes: vec![globals],
            macros: BTreeMap::new(),
        }
    }

    fn define_macro(&mut self, name: String, def: MacroDef) {
        self.macros.insert(name, def);
    }

    fn get_macro(&self, name: &str) -> Option<MacroDef> {
        self.macros.get(name).cloned()
    }

    fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn get(&self, name: &str) -> JinjaValue {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return v.clone();
            }
        }
        JinjaValue::Undefined
    }

    fn set_var(&mut self, name: String, val: JinjaValue) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, val);
        }
    }

    fn set_attr(&mut self, obj_name: &str, attr: String, val: JinjaValue) -> Result<(), JinjaError> {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(target) = scope.get_mut(obj_name) {
                if let JinjaValue::Map(map) = target {
                    map.insert(attr, val);
                    return Ok(());
                }
                return Err(JinjaError::Eval(format!(
                    "cannot set attribute '{attr}' on non-namespace '{obj_name}'"
                )));
            }
        }
        Err(JinjaError::Eval(format!("undefined variable '{obj_name}'")))
    }
}

pub(super) fn eval_stmts(stmts: &[Stmt], env: &mut Env, out: &mut String) -> Result<(), JinjaError> {
    for stmt in stmts {
        match stmt {
            Stmt::Text(t) => out.push_str(t),
            Stmt::Output(expr) => {
                let v = eval_expr(expr, env)?;
                out.push_str(&v.to_render_string());
            }
            Stmt::Set { target, expr } => {
                let val = eval_expr(expr, env)?;
                match target {
                    SetTarget::Var(name) => env.set_var(name.clone(), val),
                    SetTarget::Attr(obj, attr) => env.set_attr(obj, attr.clone(), val)?,
                }
            }
            Stmt::If {
                branches,
                else_body,
            } => {
                let mut matched = false;
                for (cond, body) in branches {
                    if eval_expr(cond, env)?.is_truthy() {
                        eval_stmts(body, env, out)?;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    eval_stmts(else_body, env, out)?;
                }
            }
            Stmt::For {
                var,
                second_var,
                iter,
                body,
                else_body,
            } => {
                let seq = eval_expr(iter, env)?;
                let items: Vec<JinjaValue> = match seq {
                    JinjaValue::List(v) => v,
                    JinjaValue::Map(m) => m.into_keys().map(JinjaValue::Str).collect(),
                    JinjaValue::Str(s) => s.chars().map(|c| JinjaValue::Str(c.to_string())).collect(),
                    JinjaValue::Undefined | JinjaValue::None => Vec::new(),
                    other => {
                        return Err(JinjaError::Eval(format!(
                            "cannot iterate over {:?}",
                            other
                        )))
                    }
                };
                if items.is_empty() {
                    eval_stmts(else_body, env, out)?;
                    continue;
                }
                let total = items.len();
                env.push_scope();
                for idx in 0..total {
                    let item = items[idx].clone();
                    let mut loop_obj = BTreeMap::new();
                    loop_obj.insert("index0".to_string(), JinjaValue::Int(idx as i64));
                    loop_obj.insert("index".to_string(), JinjaValue::Int((idx + 1) as i64));
                    loop_obj.insert("first".to_string(), JinjaValue::Bool(idx == 0));
                    loop_obj.insert("last".to_string(), JinjaValue::Bool(idx + 1 == total));
                    loop_obj.insert("length".to_string(), JinjaValue::Int(total as i64));
                    loop_obj.insert(
                        "revindex0".to_string(),
                        JinjaValue::Int((total - 1 - idx) as i64),
                    );
                    loop_obj.insert(
                        "revindex".to_string(),
                        JinjaValue::Int((total - idx) as i64),
                    );
                    loop_obj.insert(
                        "previtem".to_string(),
                        if idx > 0 {
                            items[idx - 1].clone()
                        } else {
                            JinjaValue::Undefined
                        },
                    );
                    loop_obj.insert(
                        "nextitem".to_string(),
                        if idx + 1 < total {
                            items[idx + 1].clone()
                        } else {
                            JinjaValue::Undefined
                        },
                    );
                    env.set_var("loop".to_string(), JinjaValue::Map(loop_obj));
                    if let Some(second) = second_var {
                        match item {
                            JinjaValue::List(pair) if pair.len() == 2 => {
                                env.set_var(var.clone(), pair[0].clone());
                                env.set_var(second.clone(), pair[1].clone());
                            }
                            _ => {
                                env.pop_scope();
                                return Err(JinjaError::Eval(
                                    "for-loop unpacking expects 2-element sequence".into(),
                                ));
                            }
                        }
                    } else {
                        env.set_var(var.clone(), item);
                    }
                    eval_stmts(body, env, out)?;
                }
                env.pop_scope();
            }
            Stmt::Macro { name, params, body } => {
                env.define_macro(
                    name.clone(),
                    MacroDef {
                        params: params.clone(),
                        body: body.clone(),
                    },
                );
            }
            Stmt::Generation(body) => {
                eval_stmts(body, env, out)?;
            }
        }
    }
    Ok(())
}

fn eval_call_args(
    args: &[CallArg],
    env: &mut Env,
) -> Result<(Vec<JinjaValue>, BTreeMap<String, JinjaValue>), JinjaError> {
    let mut pos = Vec::new();
    let mut kw = BTreeMap::new();
    for a in args {
        match a {
            CallArg::Pos(e) => pos.push(eval_expr(e, env)?),
            CallArg::Kw(k, e) => {
                kw.insert(k.clone(), eval_expr(e, env)?);
            }
        }
    }
    Ok((pos, kw))
}

fn eval_expr(expr: &Expr, env: &mut Env) -> Result<JinjaValue, JinjaError> {
    match expr {
        Expr::Literal(v) => Ok(v.clone()),
        Expr::Var(name) => Ok(env.get(name)),
        Expr::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(eval_expr(item, env)?);
            }
            Ok(JinjaValue::List(out))
        }
        Expr::Dict(entries) => {
            let mut map = BTreeMap::new();
            for (k, v) in entries {
                let key = eval_expr(k, env)?.to_render_string();
                let val = eval_expr(v, env)?;
                map.insert(key, val);
            }
            Ok(JinjaValue::Map(map))
        }
        Expr::Unary { op, expr } => {
            let v = eval_expr(expr, env)?;
            match op {
                UnaryOp::Not => Ok(JinjaValue::Bool(!v.is_truthy())),
                UnaryOp::Neg => match v {
                    JinjaValue::Int(n) => Ok(JinjaValue::Int(-n)),
                    JinjaValue::Float(f) => Ok(JinjaValue::Float(-f)),
                    _ => Err(JinjaError::Eval("unary '-' expects number".into())),
                },
                UnaryOp::Pos => match v {
                    JinjaValue::Int(n) => Ok(JinjaValue::Int(n)),
                    JinjaValue::Float(f) => Ok(JinjaValue::Float(f)),
                    _ => Err(JinjaError::Eval("unary '+' expects number".into())),
                },
            }
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            if eval_expr(cond, env)?.is_truthy() {
                eval_expr(then_expr, env)
            } else {
                eval_expr(else_expr, env)
            }
        }
        Expr::Binary { op, left, right } => {
            // Short-circuit logical operators
            match op {
                BinOp::And => {
                    let l = eval_expr(left, env)?;
                    return if !l.is_truthy() {
                        Ok(l)
                    } else {
                        eval_expr(right, env)
                    };
                }
                BinOp::Or => {
                    let l = eval_expr(left, env)?;
                    return if l.is_truthy() {
                        Ok(l)
                    } else {
                        eval_expr(right, env)
                    };
                }
                _ => {}
            }
            let l = eval_expr(left, env)?;
            let r = eval_expr(right, env)?;
            match op {
                BinOp::Eq => Ok(JinjaValue::Bool(l.eq_val(&r))),
                BinOp::NotEq => Ok(JinjaValue::Bool(!l.eq_val(&r))),
                BinOp::Lt => Ok(JinjaValue::Bool(l.cmp_val(&r)?.is_lt())),
                BinOp::Le => Ok(JinjaValue::Bool(l.cmp_val(&r)?.is_le())),
                BinOp::Gt => Ok(JinjaValue::Bool(l.cmp_val(&r)?.is_gt())),
                BinOp::Ge => Ok(JinjaValue::Bool(l.cmp_val(&r)?.is_ge())),
                BinOp::In => Ok(JinjaValue::Bool(contains_val(&l, &r)?)),
                BinOp::NotIn => Ok(JinjaValue::Bool(!contains_val(&l, &r)?)),
                BinOp::Tilde => Ok(JinjaValue::Str(format!(
                    "{}{}",
                    l.to_render_string(),
                    r.to_render_string()
                ))),
                BinOp::Add => match (l, r) {
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => Ok(JinjaValue::Int(a + b)),
                    (JinjaValue::Str(a), JinjaValue::Str(b)) => Ok(JinjaValue::Str(a + &b)),
                    (JinjaValue::List(mut a), JinjaValue::List(b)) => {
                        a.extend(b);
                        Ok(JinjaValue::List(a))
                    }
                    (a, b) => match (a.as_f64(), b.as_f64()) {
                        (Some(x), Some(y)) => Ok(JinjaValue::Float(x + y)),
                        _ => Err(JinjaError::Eval(format!(
                            "cannot add {:?} and {:?}",
                            a, b
                        ))),
                    },
                },
                BinOp::Sub => match (l, r) {
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => Ok(JinjaValue::Int(a - b)),
                    (a, b) => match (a.as_f64(), b.as_f64()) {
                        (Some(x), Some(y)) => Ok(JinjaValue::Float(x - y)),
                        _ => Err(JinjaError::Eval("cannot subtract values".into())),
                    },
                },
                BinOp::Mul => match (l, r) {
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => Ok(JinjaValue::Int(a * b)),
                    (JinjaValue::Str(s), JinjaValue::Int(n))
                    | (JinjaValue::Int(n), JinjaValue::Str(s)) => {
                        Ok(JinjaValue::Str(s.repeat(n.max(0) as usize)))
                    }
                    (a, b) => match (a.as_f64(), b.as_f64()) {
                        (Some(x), Some(y)) => Ok(JinjaValue::Float(x * y)),
                        _ => Err(JinjaError::Eval("cannot multiply values".into())),
                    },
                },
                BinOp::Div => match (l.as_f64(), r.as_f64()) {
                    (Some(_), Some(y)) if y == 0.0 => Err(JinjaError::Eval("division by zero".into())),
                    (Some(x), Some(y)) => Ok(JinjaValue::Float(x / y)),
                    _ => Err(JinjaError::Eval("cannot divide values".into())),
                },
                BinOp::FloorDiv => match (l, r) {
                    (JinjaValue::Int(_), JinjaValue::Int(0)) => {
                        Err(JinjaError::Eval("division by zero".into()))
                    }
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => {
                        Ok(JinjaValue::Int(a.div_euclid(b)))
                    }
                    _ => Err(JinjaError::Eval("floor division expects integers".into())),
                },
                BinOp::Mod => match (l, r) {
                    (JinjaValue::Int(_), JinjaValue::Int(0)) => {
                        Err(JinjaError::Eval("modulo by zero".into()))
                    }
                    (JinjaValue::Int(a), JinjaValue::Int(b)) => {
                        Ok(JinjaValue::Int(a.rem_euclid(b)))
                    }
                    _ => Err(JinjaError::Eval("modulo expects integers".into())),
                },
                BinOp::And | BinOp::Or => unreachable!(),
            }
        }
        Expr::Test {
            expr,
            test_name,
            negated,
        } => {
            let v = eval_expr(expr, env)?;
            let matched = match test_name.as_str() {
                "defined" => v.is_defined(),
                "undefined" => !v.is_defined(),
                "none" => matches!(v, JinjaValue::None),
                "string" => matches!(v, JinjaValue::Str(_)),
                "mapping" => matches!(v, JinjaValue::Map(_)),
                "iterable" => matches!(
                    v,
                    JinjaValue::List(_) | JinjaValue::Map(_) | JinjaValue::Str(_)
                ),
                "sequence" => matches!(v, JinjaValue::List(_) | JinjaValue::Str(_)),
                "boolean" => matches!(v, JinjaValue::Bool(_)),
                "number" => matches!(v, JinjaValue::Int(_) | JinjaValue::Float(_)),
                "true" => matches!(v, JinjaValue::Bool(true)),
                "false" => matches!(v, JinjaValue::Bool(false)),
                other => return Err(JinjaError::Eval(format!("unknown test '{other}'"))),
            };
            Ok(JinjaValue::Bool(if *negated { !matched } else { matched }))
        }
        Expr::Filter { expr, name, args } => {
            let v = eval_expr(expr, env)?;
            let (pos, kw) = eval_call_args(args, env)?;
            apply_filter(v, name, &pos, &kw)
        }
        Expr::Attr { obj, name } => {
            let target = eval_expr(obj, env)?;
            match target {
                JinjaValue::Map(map) => Ok(map.get(name).cloned().unwrap_or(JinjaValue::Undefined)),
                JinjaValue::Undefined | JinjaValue::None => Ok(JinjaValue::Undefined),
                _ => Err(JinjaError::Eval(format!(
                    "cannot access attribute '.{name}' on {:?}",
                    target
                ))),
            }
        }
        Expr::Index { obj, index } => {
            let target = eval_expr(obj, env)?;
            let idx = eval_expr(index, env)?;
            eval_index(target, idx)
        }
        Expr::Slice {
            obj,
            start,
            end,
            step,
        } => {
            let target = eval_expr(obj, env)?;
            let s = match start {
                Some(e) => Some(as_isize(&eval_expr(e, env)?)?),
                None => None,
            };
            let en = match end {
                Some(e) => Some(as_isize(&eval_expr(e, env)?)?),
                None => None,
            };
            let st = match step {
                Some(e) => as_isize(&eval_expr(e, env)?)?,
                None => 1,
            };
            eval_slice(target, s, en, st)
        }
        Expr::Call { callee, args } => {
            let (pos, kw) = eval_call_args(args, env)?;
            match callee.as_ref() {
                Expr::Attr { obj, name } => {
                    let receiver = eval_expr(obj, env)?;
                    eval_method(receiver, name, &pos, &kw)
                }
                Expr::Var(fn_name) => {
                    if let Some(macro_def) = env.get_macro(fn_name) {
                        let mut bound = Vec::with_capacity(macro_def.params.len());
                        for (idx, (param_name, default_expr)) in macro_def.params.iter().enumerate()
                        {
                            let val = if idx < pos.len() {
                                pos[idx].clone()
                            } else if let Some(v) = kw.get(param_name) {
                                v.clone()
                            } else if let Some(def) = default_expr {
                                eval_expr(def, env)?
                            } else {
                                JinjaValue::Undefined
                            };
                            bound.push((param_name.clone(), val));
                        }
                        env.push_scope();
                        for (k, v) in bound {
                            env.set_var(k, v);
                        }
                        let mut rendered = String::new();
                        let res = eval_stmts(&macro_def.body, env, &mut rendered);
                        env.pop_scope();
                        res?;
                        Ok(JinjaValue::Str(rendered))
                    } else {
                        eval_builtin(fn_name, &pos, &kw)
                    }
                }
                _ => Err(JinjaError::Eval("callee is not callable".into())),
            }
        }
    }
}

fn contains_val(needle: &JinjaValue, haystack: &JinjaValue) -> Result<bool, JinjaError> {
    match haystack {
        JinjaValue::List(items) => Ok(items.iter().any(|x| x.eq_val(needle))),
        JinjaValue::Map(map) => match needle {
            JinjaValue::Str(k) => Ok(map.contains_key(k)),
            _ => Ok(false),
        },
        JinjaValue::Str(s) => match needle {
            JinjaValue::Str(sub) => Ok(s.contains(sub.as_str())),
            _ => Ok(false),
        },
        JinjaValue::Undefined | JinjaValue::None => Ok(false),
        _ => Err(JinjaError::Eval(
            "right-hand side of 'in' must be a sequence, mapping, or string".into(),
        )),
    }
}

fn as_isize(v: &JinjaValue) -> Result<isize, JinjaError> {
    match v {
        JinjaValue::Int(n) => Ok(*n as isize),
        _ => Err(JinjaError::Eval(format!(
            "expected integer index, got {:?}",
            v
        ))),
    }
}

fn eval_index(target: JinjaValue, idx: JinjaValue) -> Result<JinjaValue, JinjaError> {
    match (target, idx) {
        (JinjaValue::Map(map), JinjaValue::Str(k)) => {
            Ok(map.get(&k).cloned().unwrap_or(JinjaValue::Undefined))
        }
        (JinjaValue::List(items), JinjaValue::Int(n)) => {
            let len = items.len() as i64;
            let resolved = if n < 0 { len + n } else { n };
            if resolved < 0 || resolved >= len {
                Ok(JinjaValue::Undefined)
            } else {
                Ok(items[resolved as usize].clone())
            }
        }
        (JinjaValue::Str(s), JinjaValue::Int(n)) => {
            let chars: Vec<char> = s.chars().collect();
            let len = chars.len() as i64;
            let resolved = if n < 0 { len + n } else { n };
            if resolved < 0 || resolved >= len {
                Ok(JinjaValue::Undefined)
            } else {
                Ok(JinjaValue::Str(chars[resolved as usize].to_string()))
            }
        }
        (JinjaValue::Undefined | JinjaValue::None, _) => Ok(JinjaValue::Undefined),
        (t, i) => Err(JinjaError::Eval(format!(
            "cannot index {:?} with {:?}",
            t, i
        ))),
    }
}

fn slice_indices(len: isize, start: Option<isize>, end: Option<isize>, step: isize) -> Vec<usize> {
    if step == 0 || len == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if step > 0 {
        let mut s = start.unwrap_or(0);
        if s < 0 {
            s += len;
        }
        s = s.clamp(0, len);
        let mut e = end.unwrap_or(len);
        if e < 0 {
            e += len;
        }
        e = e.clamp(0, len);
        let mut i = s;
        while i < e {
            out.push(i as usize);
            i += step;
        }
    } else {
        let mut s = start.unwrap_or(len - 1);
        if s < 0 {
            s += len;
        }
        s = s.clamp(-1, len - 1);
        let mut e = end.unwrap_or(-len - 1);
        if e < 0 {
            e += len;
        }
        e = e.clamp(-1, len - 1);
        let mut i = s;
        while i > e {
            if i >= 0 && i < len {
                out.push(i as usize);
            }
            i += step;
        }
    }
    out
}

fn eval_slice(
    target: JinjaValue,
    start: Option<isize>,
    end: Option<isize>,
    step: isize,
) -> Result<JinjaValue, JinjaError> {
    if step == 0 {
        return Err(JinjaError::Eval("slice step cannot be zero".into()));
    }
    match target {
        JinjaValue::List(items) => {
            let idxs = slice_indices(items.len() as isize, start, end, step);
            Ok(JinjaValue::List(
                idxs.into_iter().map(|i| items[i].clone()).collect(),
            ))
        }
        JinjaValue::Str(s) => {
            let chars: Vec<char> = s.chars().collect();
            let idxs = slice_indices(chars.len() as isize, start, end, step);
            let res: String = idxs.into_iter().map(|i| chars[i]).collect();
            Ok(JinjaValue::Str(res))
        }
        _ => Err(JinjaError::Eval("slicing requires list or string".into())),
    }
}

fn eval_builtin(
    name: &str,
    pos: &[JinjaValue],
    kw: &BTreeMap<String, JinjaValue>,
) -> Result<JinjaValue, JinjaError> {
    match name {
        "namespace" => Ok(JinjaValue::Map(kw.clone())),
        "raise_exception" => {
            let msg = pos
                .first()
                .map(JinjaValue::to_render_string)
                .unwrap_or_else(|| "template error".to_string());
            Err(JinjaError::Raised(msg))
        }
        "range" => {
            let (start, stop, step) = match pos.len() {
                1 => (0, as_isize(&pos[0])?, 1),
                2 => (as_isize(&pos[0])?, as_isize(&pos[1])?, 1),
                3 => (as_isize(&pos[0])?, as_isize(&pos[1])?, as_isize(&pos[2])?),
                _ => return Err(JinjaError::Eval("range() expects 1..=3 args".into())),
            };
            if step == 0 {
                return Err(JinjaError::Eval("range() step cannot be 0".into()));
            }
            let mut out = Vec::new();
            let mut cur = start;
            if step > 0 {
                while cur < stop {
                    out.push(JinjaValue::Int(cur as i64));
                    cur += step;
                }
            } else {
                while cur > stop {
                    out.push(JinjaValue::Int(cur as i64));
                    cur += step;
                }
            }
            Ok(JinjaValue::List(out))
        }
        "len" | "length" => {
            let v = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("len() expects 1 argument".into()))?;
            apply_filter(v.clone(), "length", &[], kw)
        }
        other => Err(JinjaError::Eval(format!("unknown function '{other}'"))),
    }
}

fn eval_method(
    receiver: JinjaValue,
    method: &str,
    pos: &[JinjaValue],
    _kw: &BTreeMap<String, JinjaValue>,
) -> Result<JinjaValue, JinjaError> {
    match (receiver, method) {
        (JinjaValue::Str(s), "strip" | "trim") => {
            if let Some(JinjaValue::Str(chars)) = pos.first() {
                let cs: Vec<char> = chars.chars().collect();
                Ok(JinjaValue::Str(s.trim_matches(cs.as_slice()).to_string()))
            } else {
                Ok(JinjaValue::Str(s.trim().to_string()))
            }
        }
        (JinjaValue::Str(s), "lstrip") => {
            if let Some(JinjaValue::Str(chars)) = pos.first() {
                let cs: Vec<char> = chars.chars().collect();
                Ok(JinjaValue::Str(
                    s.trim_start_matches(cs.as_slice()).to_string(),
                ))
            } else {
                Ok(JinjaValue::Str(s.trim_start().to_string()))
            }
        }
        (JinjaValue::Str(s), "rstrip") => {
            if let Some(JinjaValue::Str(chars)) = pos.first() {
                let cs: Vec<char> = chars.chars().collect();
                Ok(JinjaValue::Str(
                    s.trim_end_matches(cs.as_slice()).to_string(),
                ))
            } else {
                Ok(JinjaValue::Str(s.trim_end().to_string()))
            }
        }
        (JinjaValue::Str(s), "lower") => Ok(JinjaValue::Str(s.to_lowercase())),
        (JinjaValue::Str(s), "upper") => Ok(JinjaValue::Str(s.to_uppercase())),
        (JinjaValue::Str(s), "startswith") => {
            let pref = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("startswith expects 1 arg".into()))?
                .to_render_string();
            Ok(JinjaValue::Bool(s.starts_with(&pref)))
        }
        (JinjaValue::Str(s), "endswith") => {
            let suf = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("endswith expects 1 arg".into()))?
                .to_render_string();
            Ok(JinjaValue::Bool(s.ends_with(&suf)))
        }
        (JinjaValue::Str(s), "split") => {
            let parts: Vec<JinjaValue> = if let Some(sep_val) = pos.first() {
                let sep = sep_val.to_render_string();
                if let Some(JinjaValue::Int(maxsplit)) = pos.get(1) {
                    s.splitn((*maxsplit).max(0) as usize + 1, &sep)
                        .map(|p| JinjaValue::Str(p.to_string()))
                        .collect()
                } else {
                    s.split(&sep)
                        .map(|p| JinjaValue::Str(p.to_string()))
                        .collect()
                }
            } else {
                s.split_whitespace()
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            };
            Ok(JinjaValue::List(parts))
        }
        (JinjaValue::Str(s), "rsplit") => {
            let sep = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("rsplit expects separator".into()))?
                .to_render_string();
            let mut parts: Vec<JinjaValue> = if let Some(JinjaValue::Int(maxsplit)) = pos.get(1) {
                s.rsplitn((*maxsplit).max(0) as usize + 1, &sep)
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            } else {
                s.rsplit(&sep)
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            };
            parts.reverse();
            Ok(JinjaValue::List(parts))
        }
        (JinjaValue::Str(s), "replace") => {
            if pos.len() < 2 {
                return Err(JinjaError::Eval("replace expects 2 args".into()));
            }
            let old = pos[0].to_render_string();
            let new = pos[1].to_render_string();
            Ok(JinjaValue::Str(s.replace(&old, &new)))
        }
        (JinjaValue::Str(sep), "join") => {
            let Some(JinjaValue::List(items)) = pos.first() else {
                return Err(JinjaError::Eval("str.join expects a list".into()));
            };
            let parts: Vec<String> = items.iter().map(JinjaValue::to_render_string).collect();
            Ok(JinjaValue::Str(parts.join(&sep)))
        }
        (JinjaValue::Map(map), "get") => {
            let key = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("dict.get expects key".into()))?
                .to_render_string();
            let default = pos.get(1).cloned().unwrap_or(JinjaValue::None);
            Ok(map.get(&key).cloned().unwrap_or(default))
        }
        (JinjaValue::Map(map), "keys") => Ok(JinjaValue::List(
            map.into_keys().map(JinjaValue::Str).collect(),
        )),
        (JinjaValue::Map(map), "values") => Ok(JinjaValue::List(map.into_values().collect())),
        (JinjaValue::Map(map), "items") => Ok(JinjaValue::List(
            map.into_iter()
                .map(|(k, v)| JinjaValue::List(vec![JinjaValue::Str(k), v]))
                .collect(),
        )),
        (recv, m) => Err(JinjaError::Eval(format!(
            "unsupported method '.{m}' on {:?}",
            recv
        ))),
    }
}

fn apply_filter(
    val: JinjaValue,
    name: &str,
    pos: &[JinjaValue],
    kw: &BTreeMap<String, JinjaValue>,
) -> Result<JinjaValue, JinjaError> {
    match name {
        "trim" => Ok(JinjaValue::Str(val.to_render_string().trim().to_string())),
        "lower" => Ok(JinjaValue::Str(val.to_render_string().to_lowercase())),
        "upper" => Ok(JinjaValue::Str(val.to_render_string().to_uppercase())),
        "tojson" => Ok(JinjaValue::Str(val.to_json_string())),
        "safe" => Ok(val),
        "items" => match val {
            JinjaValue::Map(m) => Ok(JinjaValue::List(
                m.into_iter()
                    .map(|(k, v)| JinjaValue::List(vec![JinjaValue::Str(k), v]))
                    .collect(),
            )),
            JinjaValue::Undefined | JinjaValue::None => Ok(JinjaValue::List(Vec::new())),
            _ => Err(JinjaError::Eval("items filter expects mapping".into())),
        },
        "sort" => match val {
            JinjaValue::List(mut items) => {
                let reverse = kw.get("reverse").is_some_and(JinjaValue::is_truthy)
                    || pos.first().is_some_and(JinjaValue::is_truthy);
                let attr = kw.get("attribute").and_then(|v| match v {
                    JinjaValue::Str(s) => Some(s.as_str()),
                    _ => None,
                });
                items.sort_by(|a, b| {
                    let ka = match (attr, a) {
                        (Some(k), JinjaValue::Map(m)) => m.get(k).unwrap_or(&JinjaValue::Undefined),
                        _ => a,
                    };
                    let kb = match (attr, b) {
                        (Some(k), JinjaValue::Map(m)) => m.get(k).unwrap_or(&JinjaValue::Undefined),
                        _ => b,
                    };
                    let ord = ka.cmp_val(kb).unwrap_or(std::cmp::Ordering::Equal);
                    if reverse {
                        ord.reverse()
                    } else {
                        ord
                    }
                });
                Ok(JinjaValue::List(items))
            }
            JinjaValue::Undefined | JinjaValue::None => Ok(JinjaValue::List(Vec::new())),
            _ => Err(JinjaError::Eval("sort filter expects list".into())),
        },
        "string" => Ok(JinjaValue::Str(val.to_render_string())),
        "bool" => Ok(JinjaValue::Bool(val.is_truthy())),
        "int" => match val {
            JinjaValue::Int(n) => Ok(JinjaValue::Int(n)),
            JinjaValue::Float(f) => Ok(JinjaValue::Int(f as i64)),
            JinjaValue::Bool(b) => Ok(JinjaValue::Int(if b { 1 } else { 0 })),
            JinjaValue::Str(s) => Ok(JinjaValue::Int(s.trim().parse::<i64>().unwrap_or(0))),
            _ => Ok(JinjaValue::Int(0)),
        },
        "length" => {
            let n = match val {
                JinjaValue::Str(s) => s.chars().count(),
                JinjaValue::List(v) => v.len(),
                JinjaValue::Map(m) => m.len(),
                JinjaValue::Undefined | JinjaValue::None => 0,
                _ => return Err(JinjaError::Eval("length filter expects collection or string".into())),
            };
            Ok(JinjaValue::Int(n as i64))
        }
        "first" => match val {
            JinjaValue::List(v) => Ok(v.into_iter().next().unwrap_or(JinjaValue::Undefined)),
            JinjaValue::Str(s) => Ok(s
                .chars()
                .next()
                .map(|c| JinjaValue::Str(c.to_string()))
                .unwrap_or(JinjaValue::Undefined)),
            _ => Ok(JinjaValue::Undefined),
        },
        "last" => match val {
            JinjaValue::List(v) => Ok(v.into_iter().last().unwrap_or(JinjaValue::Undefined)),
            JinjaValue::Str(s) => Ok(s
                .chars()
                .last()
                .map(|c| JinjaValue::Str(c.to_string()))
                .unwrap_or(JinjaValue::Undefined)),
            _ => Ok(JinjaValue::Undefined),
        },
        "reverse" => match val {
            JinjaValue::List(mut v) => {
                v.reverse();
                Ok(JinjaValue::List(v))
            }
            JinjaValue::Str(s) => Ok(JinjaValue::Str(s.chars().rev().collect())),
            _ => Err(JinjaError::Eval("reverse expects list or string".into())),
        },
        "join" => {
            let sep = pos
                .first()
                .map(JinjaValue::to_render_string)
                .unwrap_or_default();
            match val {
                JinjaValue::List(items) => {
                    let parts: Vec<String> =
                        items.iter().map(JinjaValue::to_render_string).collect();
                    Ok(JinjaValue::Str(parts.join(&sep)))
                }
                _ => Err(JinjaError::Eval("join filter expects list".into())),
            }
        }
        "default" | "d" => {
            let fallback = pos
                .first()
                .cloned()
                .unwrap_or_else(|| JinjaValue::Str(String::new()));
            let boolean = pos.get(1).is_some_and(JinjaValue::is_truthy);
            if !val.is_defined() || (boolean && !val.is_truthy()) {
                Ok(fallback)
            } else {
                Ok(val)
            }
        }
        "replace" => {
            if pos.len() < 2 {
                return Err(JinjaError::Eval("replace filter expects 2 args".into()));
            }
            let old = pos[0].to_render_string();
            let new = pos[1].to_render_string();
            Ok(JinjaValue::Str(val.to_render_string().replace(&old, &new)))
        }
        "startswith" => {
            let pref = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("startswith filter expects 1 arg".into()))?
                .to_render_string();
            Ok(JinjaValue::Bool(val.to_render_string().starts_with(&pref)))
        }
        "endswith" => {
            let suf = pos
                .first()
                .ok_or_else(|| JinjaError::Eval("endswith filter expects 1 arg".into()))?
                .to_render_string();
            Ok(JinjaValue::Bool(val.to_render_string().ends_with(&suf)))
        }
        "split" => {
            let s = val.to_render_string();
            let parts: Vec<JinjaValue> = if let Some(sep_val) = pos.first() {
                let sep = sep_val.to_render_string();
                s.split(&sep)
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            } else {
                s.split_whitespace()
                    .map(|p| JinjaValue::Str(p.to_string()))
                    .collect()
            };
            Ok(JinjaValue::List(parts))
        }
        "list" => match val {
            JinjaValue::List(v) => Ok(JinjaValue::List(v)),
            JinjaValue::Str(s) => Ok(JinjaValue::List(
                s.chars().map(|c| JinjaValue::Str(c.to_string())).collect(),
            )),
            JinjaValue::Map(m) => Ok(JinjaValue::List(
                m.into_keys().map(JinjaValue::Str).collect(),
            )),
            _ => Err(JinjaError::Eval("list filter expects iterable".into())),
        },
        other => Err(JinjaError::Eval(format!("unknown filter '| {other}'"))),
    }
}
