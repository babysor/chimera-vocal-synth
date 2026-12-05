//! Greedy averaged-perceptron POS tagger for spoken English.
//!
//! The weights live in [`MODEL`] (`pos_model.bin`), produced by
//! `tools/train_pos_perceptron.py`: FNV-1a 64-bit feature hashes, one `i8` weight per tag,
//! a single global scale. Argmax does not need the scale. No heap besides the returned tags,
//! no external crate, and the table is searched in place so nothing is initialised lazily.

/// Tag order is the column order of the weight table. Do not reorder.
pub const TAGS: [&str; 16] = [
    "NOUN",
    "VERB_BASE",
    "VERB_PAST",
    "VERB_3SG",
    "VERB_ING",
    "AUX",
    "ADJ",
    "ADV",
    "DET",
    "ADP",
    "RP",
    "PRON",
    "CONJ",
    "NUM",
    "EX",
    "PUNCT",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Pos {
    Noun = 0,
    VerbBase = 1,
    VerbPast = 2,
    Verb3sg = 3,
    VerbIng = 4,
    Aux = 5,
    Adj = 6,
    Adv = 7,
    Det = 8,
    Adp = 9,
    Rp = 10,
    Pron = 11,
    Conj = 12,
    Num = 13,
    Ex = 14,
    Punct = 15,
}

impl Pos {
    fn from_index(i: usize) -> Pos {
        match i {
            0 => Pos::Noun,
            1 => Pos::VerbBase,
            2 => Pos::VerbPast,
            3 => Pos::Verb3sg,
            4 => Pos::VerbIng,
            5 => Pos::Aux,
            6 => Pos::Adj,
            7 => Pos::Adv,
            8 => Pos::Det,
            9 => Pos::Adp,
            10 => Pos::Rp,
            11 => Pos::Pron,
            12 => Pos::Conj,
            13 => Pos::Num,
            14 => Pos::Ex,
            _ => Pos::Punct,
        }
    }

    pub fn name(self) -> &'static str {
        TAGS[self as usize]
    }
}

const FNV_OFFSET: u64 = 14695981039346656037;
const FNV_PRIME: u64 = 1099511628211;
const HEADER: usize = 12;
const RECORD: usize = 24;

static MODEL: &[u8] = include_bytes!("pos_model.bin");

pub fn model_bytes() -> &'static [u8] {
    MODEL
}

pub fn model_scale() -> f32 {
    f32::from_le_bytes([MODEL[8], MODEL[9], MODEL[10], MODEL[11]])
}

pub fn model_features() -> usize {
    u16::from_le_bytes([MODEL[6], MODEL[7]]) as usize
}

/// FNV-1a 64 of `s`, the same function the trainer hashes feature strings with.
pub fn fnv_hash(s: &str) -> u64 {
    fnv_feed(FNV_OFFSET, s.as_bytes())
}

fn fnv_feed(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn hash_kv(key: &[u8], val: &str) -> u64 {
    fnv_feed(fnv_feed(FNV_OFFSET, key), val.as_bytes())
}

fn hash_pair(prefix: &[u8], a: &str, b: &str) -> u64 {
    let mut h = fnv_feed(FNV_OFFSET, prefix);
    h = fnv_feed(h, a.as_bytes());
    h = fnv_feed(h, b"|");
    h = fnv_feed(h, b.as_bytes());
    h
}

fn prefix(w: &str, n: usize) -> &str {
    match w.char_indices().nth(n) {
        Some((i, _)) => &w[..i],
        None => w,
    }
}

fn suffix(w: &str, n: usize) -> &str {
    let count = w.chars().count();
    if count <= n {
        return w;
    }
    match w.char_indices().nth(count - n) {
        Some((i, _)) => &w[i..],
        None => w,
    }
}

fn shape_of(w: &str) -> &'static str {
    if w.is_empty() {
        return "empty";
    }
    let mut has_d = false;
    let mut has_a = false;
    let mut all_d = true;
    for c in w.chars() {
        if c.is_ascii_digit() {
            has_d = true;
        } else {
            all_d = false;
        }
        if c.is_alphabetic() {
            has_a = true;
        }
    }
    if all_d && has_d {
        return "D";
    }
    if has_d && has_a {
        return "M";
    }
    if has_d {
        return "D";
    }
    if w.contains('\'') || w.contains('\u{2019}') {
        return "A";
    }
    if w.contains('-') {
        return "H";
    }
    "L"
}

fn lookup(hash: u64) -> Option<&'static [u8]> {
    let n = model_features();
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = (lo + hi) / 2;
        let off = HEADER + mid * RECORD;
        let h = u64::from_le_bytes(MODEL[off..off + 8].try_into().unwrap());
        match h.cmp(&hash) {
            std::cmp::Ordering::Equal => return Some(&MODEL[off + 8..off + RECORD]),
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
        }
    }
    None
}

fn add(scores: &mut [i32; 16], hash: u64) {
    let Some(w) = lookup(hash) else { return };
    for t in 0..16 {
        scores[t] += w[t] as i8 as i32;
    }
}

fn decode(words: &[&str]) -> Vec<Pos> {
    let mut tags = Vec::with_capacity(words.len());
    let mut prev = "NONE";
    let mut prev2 = "NONE";
    for i in 0..words.len() {
        let w = words[i];
        let pw = if i > 0 { words[i - 1] } else { "<s>" };
        let nw = if i + 1 < words.len() { words[i + 1] } else { "</s>" };
        let mut scores = [0i32; 16];
        add(&mut scores, fnv_feed(FNV_OFFSET, b"bias"));
        add(&mut scores, hash_kv(b"w=", w));
        add(&mut scores, hash_kv(b"s1=", suffix(w, 1)));
        add(&mut scores, hash_kv(b"s2=", suffix(w, 2)));
        add(&mut scores, hash_kv(b"s3=", suffix(w, 3)));
        add(&mut scores, hash_kv(b"s4=", suffix(w, 4)));
        add(&mut scores, hash_kv(b"p1=", prefix(w, 1)));
        add(&mut scores, hash_kv(b"p2=", prefix(w, 2)));
        add(&mut scores, hash_kv(b"p3=", prefix(w, 3)));
        add(&mut scores, hash_kv(b"sh=", shape_of(w)));
        add(&mut scores, hash_kv(b"pw=", pw));
        add(&mut scores, hash_kv(b"nw=", nw));
        add(&mut scores, hash_pair(b"ww=", pw, w));
        add(&mut scores, hash_pair(b"wn=", w, nw));
        add(&mut scores, hash_kv(b"pt=", prev));
        add(&mut scores, hash_kv(b"pt2=", prev2));
        add(&mut scores, hash_pair(b"pwt=", pw, prev));
        let mut best = 0usize;
        let mut bv = scores[0];
        for t in 1..16 {
            if scores[t] > bv {
                best = t;
                bv = scores[t];
            }
        }
        let pos = Pos::from_index(best);
        tags.push(pos);
        prev2 = prev;
        prev = pos.name();
    }
    tags
}

fn verb_like(pos: Pos) -> bool {
    matches!(pos, Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::VerbIng)
}

/// Particles that are crushed when the lexicon treats them as unstressed prepositions.
const FORCED_PARTICLE: &[&str] = &["up", "off", "out", "down", "away", "back"];

fn post_pass(words: &[&str], tags: &mut [Pos]) {
    for i in 0..words.len() {
        if words[i] == "there" {
            let prev = if i > 0 { words[i - 1] } else { "" };
            let next = tags.get(i + 1).copied();
            if !matches!(prev, "over" | "out" | "from" | "near" | "right" | "up")
                && matches!(next, Some(Pos::Aux | Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::VerbIng))
            {
                tags[i] = Pos::Ex;
            }
        }
        if i == 0 || !FORCED_PARTICLE.contains(&words[i]) {
            continue;
        }
        let prev_verb = verb_like(tags[i - 1]);
        let verb_pron = i >= 2 && tags[i - 1] == Pos::Pron && verb_like(tags[i - 2]);
        if prev_verb || verb_pron {
            tags[i] = Pos::Rp;
        }
    }
}

/// Tags one punctuation chunk. Words are already lowercased, as `to_phrases` splits them.
pub fn tag_sentence(words: &[&str]) -> Vec<Pos> {
    let mut tags = decode(words);
    post_pass(words, &mut tags);
    tags
}
