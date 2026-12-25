//! 한글 산술: 음절을 자모로 풀기, 철자 평탄화(scripts/genre_reuse.py `flat`을 그대로 옮김).

/// 한글 음절이면 (초성, 중성, 종성) 번호.
pub fn split(c: char) -> Option<(u32, u32, u32)> {
    let o = (c as u32).wrapping_sub(0xAC00);
    if o < 11172 { Some((o / 588, o % 588 / 28, o % 28)) } else { None }
}

/// 음절을 조합형 자모(U+1100…)로 푼다. 그 밖의 글자는 그대로. 각 자모가 몇 번째 글자에서 왔는지도 돌려준다.
pub fn decompose(text: &str) -> (String, Vec<u32>) {
    let mut out = String::with_capacity(text.len() * 3);
    let mut from = Vec::with_capacity(text.len());
    for (k, c) in text.chars().enumerate() {
        match split(c) {
            Some((a, b, t)) => {
                out.push(char::from_u32(0x1100 + a).unwrap());
                out.push(char::from_u32(0x1161 + b).unwrap());
                from.push(k as u32);
                from.push(k as u32);
                if t > 0 {
                    out.push(char::from_u32(0x11A7 + t).unwrap());
                    from.push(k as u32);
                }
            }
            None => {
                out.push(c);
                from.push(k as u32);
            }
        }
    }
    (out, from)
}

/// genre_reuse.flat(text, ready=True)와 같다: 음절만 남기고 표기를 납작하게 한다.
pub fn flat(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        let Some((mut a, mut b, mut t)) = split(c) else { continue };
        let iot = matches!(b, 2 | 3 | 6 | 7 | 12 | 17 | 20);
        if iot && (a == 3 || a == 4) { a = 12; }
        if iot && a == 16 { a = 14; }
        a = match a { 1 => 0, 4 => 3, 8 => 7, 10 => 9, 13 => 12, x => x };
        b = match b { 2 => 0, 3 => 1, 6 => 4, 7 => 5, 12 => 8, 17 => 13, x => x };
        b = match b { 5 => 1, 10 => 11, 15 => 11, 18 => 13, 19 => 20, x => x };
        if (a == 2 || a == 5) && (iot || b == 20) { a = 11; }
        if a == 5 { a = 2; }
        t = match t { 2 | 3 => 1, 9 => 8, 5 | 6 => 4, 7 => 19, 18 => 17, 20 | 22 | 23 | 25 => 19, x => x };
        out.push(char::from_u32(0xAC00 + a * 588 + b * 28 + t).unwrap());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flat_known() {
        assert_eq!(flat("경찰"), "겅찰");
        assert_eq!(flat("의사"), "이사");
        assert_eq!(flat("됴흔"), "조훈");
        assert_eq!(flat("텬하"), "천하");
    }
}
