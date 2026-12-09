//! Bounded request parsing and persistent response framing.
use crate::json::quote;
use std::io::{self, BufRead, Read, Write};

const HEADER_LIMIT: usize = 16 * 1024;
const BODY_LIMIT: usize = 1024 * 1024;
pub struct Request {
    pub http11: bool,
    pub keep_alive: bool,
    pub method: String,
    pub path: String,
    pub body: String,
    pub json_metrics: bool,
    pub headers: Vec<(String, String)>,
}
impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn header_pairs(&self) -> Vec<(&str, &str)> {
        self.headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect()
    }
}
fn bad(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn line<'a>(r: &mut impl BufRead, budget: &mut usize, b: &'a mut Vec<u8>) -> io::Result<&'a str> {
    b.clear();
    r.take(*budget as u64).read_until(b'\n', b)?;
    *budget -= b.len();
    if !b.ends_with(b"\r\n") {
        return Err(bad("incomplete or oversized headers"));
    }
    b.truncate(b.len() - 2);
    if b.iter().any(|&x| (x < 32 && x != 9) || x == 127) {
        return Err(bad("invalid header character"));
    }
    std::str::from_utf8(b).map_err(|_| bad("invalid header encoding"))
}
fn token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}
#[cfg(test)]
pub fn read(r: &mut impl BufRead) -> io::Result<Request> {
    read_with_buffer(r, &mut Vec::new(), &mut io::sink())
}
pub fn read_with_buffer(
    r: &mut impl BufRead,
    scratch: &mut Vec<u8>,
    w: &mut impl Write,
) -> io::Result<Request> {
    let mut budget = HEADER_LIMIT;
    let first = line(r, &mut budget, scratch)?;
    let mut parts = first.split(' ');
    let method = parts
        .next()
        .filter(|s| token(s))
        .ok_or_else(|| bad("invalid method"))?;
    let target = parts
        .next()
        .filter(|s| s.starts_with('/') && !s.contains('\t'))
        .ok_or_else(|| bad("invalid target"))?;
    let version = parts.next();
    if !matches!(version, Some("HTTP/1.1" | "HTTP/1.0")) || parts.next().is_some() {
        return Err(bad("invalid HTTP request line"));
    }
    let http11 = version == Some("HTTP/1.1");
    let method = method.to_owned();
    let path = target.split('?').next().unwrap().to_owned();
    let mut expect_continue = false;
    let mut close = false;
    let mut length = None;
    let mut chunked = false;
    let mut accepts = None;
    let mut json_body = false;
    let mut headers = Vec::new();
    loop {
        let h = line(r, &mut budget, scratch)?;
        if h.is_empty() {
            break;
        }
        let (k, v) = h
            .split_once(':')
            .filter(|(k, _)| token(k))
            .ok_or_else(|| bad("invalid header"))?;
        let v = v.trim_matches([' ', '\t']);
        headers.push((k.to_owned(), v.to_owned()));
        if k.eq_ignore_ascii_case("Accept") {
            accepts = Some(v.split(',').any(|mime| {
                mime.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            }));
        }
        if k.eq_ignore_ascii_case("Content-Type") {
            json_body = v
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/json");
        }
        if k.eq_ignore_ascii_case("Expect") {
            expect_continue |= v.eq_ignore_ascii_case("100-continue");
        }
        if k.eq_ignore_ascii_case("Connection") {
            close |= v.split(',').any(|v| v.trim().eq_ignore_ascii_case("close"));
        }
        if k.eq_ignore_ascii_case("Content-Length") {
            if length.is_some() || !v.bytes().all(|x| x.is_ascii_digit()) {
                return Err(bad("invalid Content-Length"));
            }
            length = Some(
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= BODY_LIMIT)
                    .ok_or_else(|| bad("invalid or excessive body length"))?,
            );
        }
        if k.eq_ignore_ascii_case("Transfer-Encoding") {
            if chunked || !v.eq_ignore_ascii_case("chunked") {
                return Err(bad("unsupported Transfer-Encoding"));
            }
            chunked = true;
        }
    }
    if chunked && length.is_some() {
        return Err(bad("ambiguous body framing"));
    }
    if http11 && expect_continue && (chunked || length.unwrap_or(0) > 0) {
        w.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        w.flush()?;
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            let size = line(r, &mut budget, scratch)?;
            let n = size.split(';').next().unwrap();
            if !n.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(bad("invalid chunk size"));
            }
            let n = usize::from_str_radix(n, 16)
                .ok()
                .filter(|&n| n <= BODY_LIMIT - body.len())
                .ok_or_else(|| bad("invalid or excessive chunk size"))?;
            if n == 0 {
                while !line(r, &mut budget, scratch)?.is_empty() {}
                break;
            }
            let start = body.len();
            body.resize(start + n, 0);
            r.read_exact(&mut body[start..])?;
            let mut end = [0; 2];
            r.read_exact(&mut end)?;
            if &end != b"\r\n" {
                return Err(bad("invalid chunk delimiter"));
            }
        }
    } else {
        body.resize(length.unwrap_or(0), 0);
        r.read_exact(&mut body)?;
    }
    Ok(Request {
        http11,
        keep_alive: http11 && !close,
        method,
        path,
        json_metrics: accepts.unwrap_or(json_body),
        body: String::from_utf8(body).map_err(|_| bad("body is not UTF-8"))?,
        headers,
    })
}
pub struct Connection {
    pub socket: std::net::TcpStream,
    pub keep_alive: bool,
    pub http11: bool,
}
impl Connection {
    fn persistence(&self) -> &'static str {
        if self.keep_alive {
            "keep-alive"
        } else {
            "close"
        }
    }
}
pub fn json(w: &mut Connection, status: &str, body: &str, extra: &str) -> io::Result<()> {
    reply(w, status, body, extra, "application/json")
}
pub fn reply(
    w: &mut Connection,
    status: &str,
    body: &str,
    extra: &str,
    mime: &str,
) -> io::Result<()> {
    let persist = w.persistence();
    let reply = format!("HTTP/1.1 {status}\r\nConnection: {persist}\r\n{extra}Content-Type: {mime}\r\nContent-Length: {}\r\n\r\n{body}",body.len());
    w.socket.write_all(reply.as_bytes())
}
pub fn write_preflight(
    w: &mut Connection,
    status_line: &str,
    headers: &[(String, String)],
) -> io::Result<()> {
    let persist = w.persistence();
    let mut out = format!("HTTP/1.1 {status_line}\r\nConnection: {persist}\r\n");
    for (k, v) in headers {
        out.push_str(k);
        out.push_str(": ");
        out.push_str(v);
        out.push_str("\r\n");
    }
    out.push_str("Content-Length: 0\r\n\r\n");
    w.socket.write_all(out.as_bytes())
}
pub fn error_body(msg: &str, kind: &str) -> String {
    format!(
        r#"{{"error":{{"message":{},"type":{},"param":null,"code":null}}}}"#,
        quote(msg),
        quote(kind)
    )
}
pub fn error(w: &mut Connection, status: &str, msg: &str) -> io::Result<()> {
    error_with_headers(w, status, msg, "")
}
pub fn error_with_headers(
    w: &mut Connection,
    status: &str,
    msg: &str,
    extra: &str,
) -> io::Result<()> {
    json(
        w,
        status,
        &error_body(
            msg,
            if status.starts_with('5') {
                "server_error"
            } else {
                "invalid_request_error"
            },
        ),
        extra,
    )
}
pub fn begin_sse(w: &mut Connection) -> io::Result<()> {
    begin_sse_with_headers(w, "")
}
pub fn begin_sse_with_headers(w: &mut Connection, extra: &str) -> io::Result<()> {
    let framing = if w.http11 {
        "Transfer-Encoding: chunked\r\n"
    } else {
        ""
    };
    let persist = w.persistence();
    let headers = format!("HTTP/1.1 200 OK\r\nConnection: {persist}\r\n{extra}{framing}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\n");
    w.socket.write_all(headers.as_bytes())
}
pub fn raw_sse_frame(w: &mut Connection, frame: &str) -> io::Result<()> {
    if w.http11 {
        let mut buf = Vec::with_capacity(frame.len() + 16);
        write!(&mut buf, "{:x}\r\n", frame.len())?;
        buf.extend_from_slice(frame.as_bytes());
        buf.extend_from_slice(b"\r\n");
        w.socket.write_all(&buf)?;
    } else {
        w.socket.write_all(frame.as_bytes())?;
    }
    w.socket.flush()
}
pub fn finish_sse(w: &mut Connection) -> io::Result<()> {
    if w.http11 {
        w.socket.write_all(b"0\r\n\r\n")?;
    }
    w.socket.flush()
}
fn write_event(w: &mut impl Write, data: &str, chunked: bool) -> io::Result<()> {
    event_buffered(w, data, chunked, &mut Vec::new())
}

pub fn event_buffered(
    w: &mut impl Write,
    data: &str,
    chunked: bool,
    frame: &mut Vec<u8>,
) -> io::Result<()> {
    frame.clear();
    if chunked {
        write!(frame, "{:x}\r\n", data.len() + 8)?;
    }
    frame.extend_from_slice(b"data: ");
    frame.extend_from_slice(data.as_bytes());
    frame.extend_from_slice(b"\n\n");
    if chunked {
        frame.extend_from_slice(b"\r\n");
    }
    w.write_all(frame)?;
    w.flush()
}
pub fn event(w: &mut Connection, data: &str) -> io::Result<()> {
    write_event(&mut w.socket, data, w.http11)
}
pub fn done(w: &mut Connection) -> io::Result<()> {
    event(w, "[DONE]")?;
    if w.http11 {
        w.socket.write_all(b"0\r\n\r\n")?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_and_chunked() {
        for tail in [
            "cONtent-Length: 2\r\n\r\n{}",
            "Transfer-Encoding: chunked\r\n\r\n1\r\n{\r\n1\r\n}\r\n0\r\n\r\n",
        ] {
            let s = format!("POST /v1/completions?x HTTP/1.1\r\n{tail}");
            let q = read(&mut s.as_bytes()).unwrap();
            assert_eq!(q.path, "/v1/completions");
            assert_eq!(q.body, "{}");
        }
    }
    #[test]
    fn bounded_and_unambiguous() {
        for h in [
            "Content-Length: 1\r\nContent-Length: 1",
            "Content-Length: 2\r\nTransfer-Encoding: chunked",
            "Content-Length: 300000000",
            "Content-Length: 4",
            "bad name: x",
            &"X".repeat(HEADER_LIMIT),
        ] {
            assert!(read(&mut format!("POST / HTTP/1.1\r\n{h}\r\n\r\nx").as_bytes()).is_err());
        }
    }
    #[test]
    fn expect_continue_precedes_body_reads() {
        for (framing, valid) in [
            ("Content-Length: 2", true),
            ("Transfer-Encoding: chunked", true),
            ("Content-Length: 2\r\nTransfer-Encoding: chunked", false),
        ] {
            let head = format!("POST / HTTP/1.1\r\nExpect: 100-ConTinue\r\n{framing}\r\n\r\n");
            let mut output = Vec::new();
            assert!(read_with_buffer(&mut head.as_bytes(), &mut Vec::new(), &mut output).is_err());
            assert_eq!(
                output,
                if valid {
                    &b"HTTP/1.1 100 Continue\r\n\r\n"[..]
                } else {
                    &[]
                }
            );
        }
    }
    #[test]
    fn sse_framing() {
        let mut b = Vec::new();
        write_event(&mut b, &quote("a\nb"), false).unwrap();
        write_event(&mut b, "[DONE]", false).unwrap();
        assert_eq!(b, b"data: \"a\\nb\"\n\ndata: [DONE]\n\n");
    }
}
