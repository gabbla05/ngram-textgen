"""
ngram_lm.py — własna implementacja modeli n-gramowych do Laboratorium 5.

Zawiera:
  * wczytywanie i czyszczenie tekstów (Project Gutenberg, Wolne Lektury),
  * podział na zdania / wersy i tokenizację (lowercase, interpunkcja jako osobne tokeny),
  * model NgramLM z trzema metodami estymacji: MLE, Laplace (add-one), Kneser-Ney (interpolowany),
  * perplexity, generowanie tekstu (temperatura, top-k), generowanie wersów,
  * model znakowy (ten sam NgramLM, tylko tokenami są znaki),
  * odsetek skopiowanych n-gramów.

Zależności: tylko numpy (+ biblioteka standardowa).
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"

# ----------------------------------------------------------------------------
# 1. Wczytywanie i czyszczenie
# ----------------------------------------------------------------------------

def read_text(path):
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        return f.read().replace("\r\n", "\n").replace("\r", "\n")


def strip_gutenberg(text):
    """Usuwa nagłówek i stopkę Project Gutenberg (licencja, informacje o wydaniu)."""
    start = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG[\s\S]*?\*\*\*", text)
    end = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", text)
    if start:
        text = text[start.end():]
        if end:
            end = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", text)
    if end:
        text = text[:end.start()]
    return text.strip()


def strip_wolnelektury(text, n_header_lines=None):
    """Usuwa stopkę Wolnych Lektur (wszystko od linii '-----') i przypisy.

    Nagłówek Wolnych Lektur to kilka pierwszych niepustych linii (autor, tytuł,
    ewentualnie 'ISBN ...'); usuwamy je, jeśli podano n_header_lines.
    """
    m = re.search(r"\n-----\s*\n", text)
    if m:
        text = text[:m.start()]
    text = re.sub(r"ISBN[^\n]*\n", "", text)
    if n_header_lines:
        lines = text.split("\n")
        removed, i = 0, 0
        while i < len(lines) and removed < n_header_lines:
            if lines[i].strip():
                removed += 1
            i += 1
        text = "\n".join(lines[i:])
    return text.strip()


# ----------------------------------------------------------------------------
# 2. Tokenizacja i podział na zdania
# ----------------------------------------------------------------------------

_NORMALIZE = {
    "’": "'", "‘": "'", "“": '"', "”": '"', "„": '"',
    "«": '"', "»": '"', "–": "—", "—": "—", "…": "...",
    " ": " ", "_": "",
}
_NORM_RE = re.compile("|".join(map(re.escape, _NORMALIZE)))

TOKEN_RE = re.compile(r"\w+(?:['-]\w+)*|\.\.\.|[^\w\s]", re.UNICODE)
WORD_RE = re.compile(r"\w", re.UNICODE)

ABBREV = {
    "en": ["Mr", "Mrs", "Ms", "Dr", "St", "Mt", "Jr", "Sr", "Messrs", "No", "Co", "Esq", "Col", "Capt", "Prof"],
    "pl": ["p", "pp", "ks", "dr", "np", "tzw", "itd", "itp", "ob", "św", "prof", "płk", "gen", "kpt", "r", "godz"],
}
_DOT = "․"  # tymczasowa "kropka" chroniąca skróty przed podziałem


def normalize(text):
    return _NORM_RE.sub(lambda m: _NORMALIZE[m.group(0)], text)


def tokenize(sentence):
    """Lowercase + interpunkcja jako osobne tokeny."""
    return TOKEN_RE.findall(sentence.lower())


def is_word(token):
    return token not in (BOS, EOS) and bool(WORD_RE.search(token))


def split_sentences(text, lang="en"):
    """Dzieli tekst na zdania. Akapity (pusta linia) zawsze kończą zdanie."""
    text = normalize(text)
    abbr = ABBREV.get(lang, [])
    if abbr:
        text = re.sub(r"\b(" + "|".join(abbr) + r")\.", lambda m: m.group(1) + _DOT, text)
    sentences = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        parts = re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(—\-]?\s*[^\W\d_a-ząćęłńóśźż])", para)
        for s in parts:
            s = s.replace(_DOT, ".").strip()
            if s:
                sentences.append(s)
    return sentences


def text_to_token_sents(text, lang):
    sents = [tokenize(s) for s in split_sentences(text, lang)]
    return [s for s in sents if any(is_word(t) for t in s)]


def poem_lines(text):
    """Dla poezji jednostką jest wers: każda niepusta linia to jedna sekwencja."""
    text = normalize(text)
    text = re.sub(r"\[\d+\]", "", text)  # odnośniki do przypisów
    text = text.replace("*", "")            # wyróżnienia (kursywa) z Wolnych Lektur
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or not WORD_RE.search(line):
            continue
        # nagłówki części: "VIII", "Pieśń I", "Księga pierwsza", "Tren V"
        if re.fullmatch(r"[IVXLC]+\.?", line) or re.match(r"(Pieśń|Księga|Część|Tren|Epilog|Dialog)\b", line):
            continue
        lines.append(line)
    return lines


def detokenize(tokens):
    """Zamienia tokeny z powrotem na czytelny tekst (</s> -> nowa linia)."""
    out, no_space_next = "", True
    for t in tokens:
        if t == BOS:
            continue
        if t == EOS:
            out = out.rstrip() + "\n"
            no_space_next = True
            continue
        if t in {".", ",", ";", ":", "!", "?", ")", "...", "]"} or no_space_next:
            out += t
        else:
            out += " " + t
        no_space_next = t in {"(", "["}
    return out.strip()


# ----------------------------------------------------------------------------
# 3. Model n-gramowy
# ----------------------------------------------------------------------------

class NgramLM:
    """Model n-gramowy rzędu n.

    method: "mle" | "laplace" | "kn" (Kneser-Ney interpolowany, dyskont d)
    unk_min: słowa występujące w treningu rzadziej niż unk_min zamieniane są na <unk>
             (unk_min=1 -> brak <unk>, używane przy generowaniu).
    Działa dla dowolnych tokenów — także znaków (model znakowy).
    """

    def __init__(self, n, method="mle", d=0.75, unk_min=1):
        assert method in ("mle", "laplace", "kn")
        self.n, self.method, self.d, self.unk_min = n, method, d, unk_min

    # --- trening -----------------------------------------------------------
    def fit(self, sents):
        n = self.n
        freq = Counter(t for s in sents for t in s)
        if self.unk_min > 1:
            vocab = {t for t, c in freq.items() if c >= self.unk_min} | {UNK}
        else:
            vocab = set(freq)
        vocab.discard(BOS)
        vocab.add(EOS)
        self.vocab = sorted(vocab)
        self.idx = {t: i for i, t in enumerate(self.vocab)}
        self.V = len(self.vocab)

        # counts[k][kontekst długości k-1][słowo] = liczba wystąpień k-gramu
        # (MLE i Laplace potrzebują tylko najwyższego rzędu; KN potrzebuje wszystkich)
        levels = list(range(1, n + 1)) if self.method == "kn" else [n]
        self.counts = [None] + [defaultdict(Counter) for _ in range(n)]
        self.n_tokens = 0
        for s in sents:
            seq = self._pad([self.map(t) for t in s])
            for i in range(n - 1, len(seq)):
                self.n_tokens += 1
                w = seq[i]
                for k in levels:
                    self.counts[k][tuple(seq[i - k + 1:i])][w] += 1
        self.totals = [None] + [{c: sum(ctr.values()) for c, ctr in self.counts[k].items()} for k in range(1, n + 1)]

        # Kneser-Ney: liczności kontynuacji dla niższych rzędów
        # cont[k][h'][w] = N1+(• h' w) = liczba różnych słów poprzedzających k-gram h'w
        if self.method == "kn":
            self.cont = [None] + [defaultdict(Counter) for _ in range(n)]
            for k in range(1, n):
                for ctx, ctr in self.counts[k + 1].items():
                    sub = ctx[1:]
                    for w in ctr:
                        self.cont[k][sub][w] += 1
            self.cont_totals = [None] + [{c: sum(ctr.values()) for c, ctr in self.cont[k].items()} for k in range(1, n)]
        self._cache = {}
        return self

    def map(self, t):
        return t if t in self.idx or t in (BOS, EOS) else UNK if self.unk_min > 1 else t

    def _pad(self, toks):
        return [BOS] * (self.n - 1) + list(toks) + [EOS]

    # --- prawdopodobieństwo pojedynczego tokenu ------------------------------
    def prob(self, w, ctx):
        ctx = tuple(ctx)[-(self.n - 1):] if self.n > 1 else ()
        if self.method == "kn":
            return self._kn(w, ctx, self.n, True)
        ctr = self.counts[self.n].get(ctx)
        c = ctr.get(w, 0) if ctr else 0
        tot = self.totals[self.n].get(ctx, 0)
        if self.method == "mle":
            return c / tot if tot else 0.0
        return (c + 1) / (tot + self.V)  # Laplace

    def _kn(self, w, ctx, k, top):
        if k == 0:
            return 1.0 / self.V  # rozkład jednostajny na dnie rekurencji
        lower = self._kn(w, ctx[1:], k - 1, False)
        table, totals = (self.counts[k], self.totals[k]) if top else (self.cont[k], self.cont_totals[k])
        ctr = table.get(ctx)
        if not ctr:
            return lower
        tot = totals[ctx]
        gamma = self.d * len(ctr) / tot
        return max(ctr.get(w, 0) - self.d, 0) / tot + gamma * lower

    # --- pełny rozkład (do generowania) ---------------------------------------
    def _arrays(self, k, ctx, top):
        key = (k, ctx, top)
        if key not in self._cache:
            if top:
                ctr, tot = self.counts[k].get(ctx), self.totals[k].get(ctx)
            else:
                ctr, tot = self.cont[k].get(ctx), self.cont_totals[k].get(ctx)
            if not ctr:
                self._cache[key] = None
            else:
                ix = np.fromiter((self.idx[w] for w in ctr), dtype=np.int64, count=len(ctr))
                c = np.fromiter(ctr.values(), dtype=np.float64, count=len(ctr))
                self._cache[key] = (ix, c, float(tot))
        return self._cache[key]

    def _kn_dist(self, ctx, k, top):
        if k == 0:
            return np.full(self.V, 1.0 / self.V)
        lower = self._kn_dist(ctx[1:], k - 1, False)
        a = self._arrays(k, ctx, top)
        if a is None:
            return lower
        ix, c, tot = a
        v = (self.d * len(ix) / tot) * lower
        v[ix] += np.maximum(c - self.d, 0) / tot
        return v

    def dist(self, ctx):
        """Rozkład P(. | ctx) jako wektor nad self.vocab (None, gdy MLE nie zna kontekstu)."""
        ctx = tuple(ctx)[-(self.n - 1):] if self.n > 1 else ()
        if self.method == "kn":
            return self._kn_dist(ctx, self.n, True)
        a = self._arrays(self.n, ctx, True)
        if self.method == "mle":
            if a is None:
                return None
            ix, c, tot = a
            v = np.zeros(self.V)
            v[ix] = c / tot
            return v
        v = np.ones(self.V)
        tot = 0.0
        if a is not None:
            ix, c, tot = a
            v[ix] += c
        return v / (tot + self.V)

    # --- perplexity --------------------------------------------------------
    def perplexity(self, sents):
        """Zwraca (perplexity, odsetek tokenów z p=0, perplexity liczona tylko na tokenach z p>0)."""
        logsum, N, zeros = 0.0, 0, 0
        for s in sents:
            seq = self._pad([self.map(t) for t in s])
            for i in range(self.n - 1, len(seq)):
                p = self.prob(seq[i], seq[i - self.n + 1:i])
                N += 1
                if p <= 0:
                    zeros += 1
                else:
                    logsum += math.log(p)
        finite = math.exp(-logsum / (N - zeros)) if N > zeros else float("inf")
        pp = float("inf") if zeros else finite
        return pp, zeros / N, finite

    # --- losowanie ---------------------------------------------------------
    @staticmethod
    def _adjust(p, temperature=1.0, top_k=None):
        p = p.copy()
        if top_k is not None and top_k < len(p):
            keep = np.argsort(-p, kind="stable")[:top_k]
            mask = np.zeros_like(p, dtype=bool)
            mask[keep] = True
            p[~mask] = 0.0
        if temperature != 1.0:
            nz = p > 0
            logp = np.full_like(p, -np.inf)
            logp[nz] = np.log(p[nz]) / temperature
            logp -= logp[nz].max()
            p = np.where(nz, np.exp(logp), 0.0)
        return p / p.sum()

    def generate(self, n_words, seed=(), random_seed=0, temperature=1.0, top_k=None, count=is_word):
        """Generuje n_words kolejnych słów po seedzie.

        Po wylosowaniu </s> generator zaczyna nowe zdanie od <s> (kontekst = <s> ... <s>),
        zamiast losować dalej z kontekstu zawierającego </s>.
        Liczone są tylko słowa (tokeny interpunkcyjne i </s> nie wliczają się do n_words).
        """
        rng = np.random.default_rng(random_seed)
        history = [BOS] * (self.n - 1) + [self.map(t) for t in seed]
        out, words = [], 0
        while words < n_words:
            p = self.dist(history[-(self.n - 1):] if self.n > 1 else ())
            if p is None or p.sum() == 0:  # ślepy zaułek MLE (nie powinien wystąpić)
                out.append(EOS)
                history = [BOS] * (self.n - 1)
                continue
            p = self._adjust(p, temperature, top_k)
            w = self.vocab[rng.choice(self.V, p=p)]
            out.append(w)
            if w == EOS:
                history = [BOS] * (self.n - 1)
            else:
                history.append(w)
                if count(w):
                    words += 1
        return out

    def generate_unit(self, rng, max_len=200, temperature=1.0, top_k=None):
        """Generuje jedną jednostkę (zdanie / wers) od <s> do </s>."""
        history, out = [BOS] * (self.n - 1), []
        while len(out) < max_len:
            p = self._adjust(self.dist(history[-(self.n - 1):] if self.n > 1 else ()), temperature, top_k)
            w = self.vocab[rng.choice(self.V, p=p)]
            if w == EOS:
                if out:
                    break
                continue  # nie dopuszczamy pustego wersu
            out.append(w)
            history.append(w)
        return out


# ----------------------------------------------------------------------------
# 4. Odsetek skopiowanych n-gramów
# ----------------------------------------------------------------------------

def ngrams(tokens, k):
    return list(zip(*[tokens[i:] for i in range(k)]))


def ngram_set(token_sents, k):
    """Zbiór k-gramów słów tekstu źródłowego (tekst traktowany jako ciągły strumień tokenów)."""
    stream = [t for s in token_sents for t in s]
    return set(ngrams(stream, k))


def copy_rate(tokens, src_set, k):
    """Jaka część k-gramów wygenerowanego tekstu występuje dosłownie w tekście źródłowym."""
    toks = [t for t in tokens if t not in (BOS, EOS)]
    grams = ngrams(toks, k)
    if not grams:
        return float("nan")
    return sum(g in src_set for g in grams) / len(grams)


class SourceIndex:
    """Indeks tekstu źródłowego do sprawdzania, czy fragment występuje w nim dosłownie.

    Tekst źródłowy traktujemy jako ciągły strumień tokenów (bez <s>/</s>).
    Krótkie n-gramy (k < base) trzymamy w zbiorach, a dla k >= base pozycje
    base-gramów w strumieniu, które potem przedłużamy.
    """

    def __init__(self, token_sents, base=5):
        self.stream = [t for s in token_sents for t in s if t not in (BOS, EOS)]
        self.base = base
        self.small = {k: set(ngrams(self.stream, k)) for k in range(1, base)}
        self.pos = defaultdict(list)
        for p, g in enumerate(ngrams(self.stream, base)):
            self.pos[g].append(p)

    def contains(self, gram):
        gram = tuple(gram)
        k = len(gram)
        if k < self.base:
            return gram in self.small[k]
        st = self.stream
        return any(tuple(st[p:p + k]) == gram for p in self.pos.get(gram[:self.base], ()))

    def copy_rate(self, tokens, k):
        """Jaka część k-gramów tekstu występuje dosłownie w źródle."""
        toks = [t for t in tokens if t not in (BOS, EOS)]
        grams = ngrams(toks, k)
        if not grams:
            return float("nan")
        return sum(self.contains(g) for g in grams) / len(grams)

    def longest_copy(self, tokens):
        """Długość (w tokenach) najdłuższego fragmentu przepisanego 1:1 ze źródła."""
        toks = [t for t in tokens if t not in (BOS, EOS)]
        best = 0
        for k in range(1, self.base):
            if any(g in self.small[k] for g in ngrams(toks, k)):
                best = k
        st, B = self.stream, self.base
        for i in range(len(toks) - B + 1):
            for p in self.pos.get(tuple(toks[i:i + B]), ()):
                j = B
                while i + j < len(toks) and p + j < len(st) and toks[i + j] == st[p + j]:
                    j += 1
                best = max(best, j)
        return best
