package main

// tokenizer.go - GPT-2 byte-level BPE, implemented from vocab.json + merges.txt.
//
// Pipeline: text -> pre-tokenize (regex word split) -> per-word: map raw bytes
// through GPT-2's byte<->unicode table -> greedy lowest-rank pair merging ->
// vocab lookup.
//
// Note on the split regex: the reference pattern uses a negative lookahead
// (\s+(?!\S)) which Go's RE2 engine doesn't support. We match \s+ greedily and
// then re-attach the final whitespace char to the following word, which
// reproduces the reference behaviour.

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"
)

var preTokenPattern = regexp.MustCompile(`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+`)

// Tokenizer holds the GPT-2 vocabulary and merge ranks.
type Tokenizer struct {
	enc     map[string]int
	dec     map[int]string
	ranks   map[string]int // "left\x00right" -> rank
	byteEnc map[byte]rune
	byteDec map[rune]byte
}

func bytesToUnicode() (map[byte]rune, map[rune]byte) {
	bs := []int{}
	for i := int('!'); i <= int('~'); i++ {
		bs = append(bs, i)
	}
	for i := 0xA1; i <= 0xAC; i++ { // '¡'..'¬'
		bs = append(bs, i)
	}
	for i := 0xAE; i <= 0xFF; i++ { // '®'..'ÿ'
		bs = append(bs, i)
	}
	cs := make([]int, len(bs))
	copy(cs, bs)
	n := 0
	for b := 0; b < 256; b++ {
		seen := false
		for _, x := range bs {
			if x == b {
				seen = true
				break
			}
		}
		if !seen {
			bs = append(bs, b)
			cs = append(cs, 256+n)
			n++
		}
	}
	e := make(map[byte]rune, 256)
	d := make(map[rune]byte, 256)
	for i := range bs {
		e[byte(bs[i])] = rune(cs[i])
		d[rune(cs[i])] = byte(bs[i])
	}
	return e, d
}

// NewTokenizer loads vocab.json and merges.txt from dir.
func NewTokenizer(dir string) (*Tokenizer, error) {
	t := &Tokenizer{
		enc:   map[string]int{},
		dec:   map[int]string{},
		ranks: map[string]int{},
	}
	t.byteEnc, t.byteDec = bytesToUnicode()

	vb, err := os.ReadFile(dir + "/vocab.json")
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}
	if err := json.Unmarshal(vb, &t.enc); err != nil {
		return nil, fmt.Errorf("tokenizer: bad vocab.json: %w", err)
	}
	for tok, id := range t.enc {
		t.dec[id] = tok
	}

	mf, err := os.Open(dir + "/merges.txt")
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}
	defer mf.Close()
	sc := bufio.NewScanner(mf)
	rank := 0
	for sc.Scan() {
		line := sc.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.SplitN(line, " ", 2)
		if len(parts) != 2 {
			continue
		}
		t.ranks[parts[0]+"\x00"+parts[1]] = rank
		rank++
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("tokenizer: reading merges.txt: %w", err)
	}
	return t, nil
}

func isAllSpace(s string) bool {
	for _, r := range s {
		if r != ' ' && r != '\t' && r != '\n' && r != '\r' && r != '\f' && r != '\v' {
			return false
		}
	}
	return len(s) > 0
}

func (t *Tokenizer) pretokenize(s string) []string {
	raw := preTokenPattern.FindAllString(s, -1)
	// Re-attach the last whitespace char of a whitespace run to the next word,
	// emulating the reference lookahead behaviour.
	out := []string{}
	for i := 0; i < len(raw); i++ {
		tok := raw[i]
		if isAllSpace(tok) && i+1 < len(raw) && !isAllSpace(raw[i+1]) && !strings.HasPrefix(raw[i+1], " ") {
			head := tok[:len(tok)-1]
			if head != "" {
				out = append(out, head)
			}
			// Re-split "last whitespace char + next word" with the same regex so
			// cases like contractions come out identical to the reference.
			combined := tok[len(tok)-1:] + raw[i+1]
			out = append(out, preTokenPattern.FindAllString(combined, -1)...)
			i++
			continue
		}
		out = append(out, tok)
	}
	return out
}

func (t *Tokenizer) bpe(word string) []string {
	parts := []string{}
	for _, r := range word {
		parts = append(parts, string(r))
	}
	for len(parts) >= 2 {
		best, bi := -1, -1
		for i := 0; i < len(parts)-1; i++ {
			r, ok := t.ranks[parts[i]+"\x00"+parts[i+1]]
			if ok && (best == -1 || r < best) {
				best, bi = r, i
			}
		}
		if bi < 0 {
			break
		}
		merged := parts[bi] + parts[bi+1]
		next := make([]string, 0, len(parts)-1)
		next = append(next, parts[:bi]...)
		next = append(next, merged)
		next = append(next, parts[bi+2:]...)
		parts = next
	}
	return parts
}

// Encode converts text to token ids.
func (t *Tokenizer) Encode(s string) []int {
	ids := []int{}
	for _, pre := range t.pretokenize(s) {
		var b strings.Builder
		for i := 0; i < len(pre); i++ {
			b.WriteRune(t.byteEnc[pre[i]])
		}
		for _, piece := range t.bpe(b.String()) {
			if id, ok := t.enc[piece]; ok {
				ids = append(ids, id)
			}
		}
	}
	return ids
}

// Decode converts a single token id back to its text.
func (t *Tokenizer) Decode(id int) string {
	tok, ok := t.dec[id]
	if !ok {
		return fmt.Sprintf("<unk:%d>", id)
	}
	var b strings.Builder
	for _, r := range tok {
		if bb, ok := t.byteDec[r]; ok {
			b.WriteByte(bb)
		}
	}
	return b.String()
}
