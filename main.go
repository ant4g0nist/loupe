package main

// main.go - the loupe CLI.
//
// loupe is a logit lens: it runs a prompt through GPT-2, captures the residual
// stream at every layer, projects each captured state through the model's own
// unembedding, and prints the top-k vocabulary readout per layer. It's the
// `strings` of interpretability - point it at memory and see what's legible.
//
// Usage:
//   loupe -model ./gpt2 -prompt "The number of legs on the animal that spins webs is"
//   loupe -model ./gpt2 -prompt "..." -pos all -topk 3
//   loupe -model ./gpt2 -prompt "..." -ablate-mlp 4,5,6      # NOP some MLPs
//   loupe -model ./gpt2 -prompt "..." -ablate-attn 0,1       # NOP some attention blocks

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
)

const (
	ansiReset = "\x1b[0m"
	ansiBold  = "\x1b[1m"
	ansiClay  = "\x1b[38;5;173m"
	ansiDim   = "\x1b[2m"
)

var useColor = true

func paint(code, s string) string {
	if !useColor {
		return s
	}
	return code + s + ansiReset
}

func parseIndexList(s string, max int) (map[int]bool, error) {
	out := map[int]bool{}
	if strings.TrimSpace(s) == "" {
		return out, nil
	}
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("bad layer index %q", part)
		}
		if n < 0 || n >= max {
			return nil, fmt.Errorf("layer index %d out of range [0,%d)", n, max)
		}
		out[n] = true
	}
	return out, nil
}

type ranked struct {
	id   int
	prob float32
}

func topK(probs []float32, k int) []ranked {
	idx := make([]int, len(probs))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return probs[idx[a]] > probs[idx[b]] })
	if k > len(idx) {
		k = len(idx)
	}
	out := make([]ranked, k)
	for i := 0; i < k; i++ {
		out[i] = ranked{id: idx[i], prob: probs[idx[i]]}
	}
	return out
}

func displayToken(tok *Tokenizer, id int) string {
	s := tok.Decode(id)
	s = strings.ReplaceAll(s, "\n", "\\n")
	s = strings.ReplaceAll(s, "\t", "\\t")
	return "'" + s + "'"
}

func layerLabel(i, nLayer int) string {
	if i == 0 {
		return "embed"
	}
	if i == nLayer {
		return fmt.Sprintf("L%02d *", i-1)
	}
	return fmt.Sprintf("L%02d", i-1)
}

func renderPosition(m *Model, tok *Tokenizer, states [][][]float32, ids []int, pos, k int) {
	fmt.Printf("\n%s\n", paint(ansiBold, fmt.Sprintf("── lens at position %d (token %s) ──",
		pos, displayToken(tok, ids[pos]))))
	if pos+1 < len(ids) {
		fmt.Printf("   actual next token: %s\n", displayToken(tok, ids[pos+1]))
	} else {
		fmt.Printf("   (final position: this readout is the model's real next-token prediction)\n")
	}

	// Final-layer top-1 is the reference: highlight wherever it appears early.
	finalProbs := m.Unembed(states[len(states)-1][pos])
	finalTop := topK(finalProbs, 1)[0].id

	fmt.Printf("\n   %-7s %s\n", "layer", "top tokens (p)")
	for li, st := range states {
		probs := m.Unembed(st[pos])
		best := topK(probs, k)
		cells := make([]string, 0, k)
		for _, r := range best {
			cell := fmt.Sprintf("%s %.1f%%", displayToken(tok, r.id), r.prob*100)
			if r.id == finalTop {
				cell = paint(ansiClay, cell)
			}
			cells = append(cells, cell)
		}
		label := layerLabel(li, m.NLayer)
		fmt.Printf("   %-7s %s\n", label, strings.Join(cells, paint(ansiDim, "  |  ")))
	}
	fmt.Printf("   %s\n", paint(ansiDim, "* = final block; highlighted cells match the model's final top-1"))
}

func main() {
	modelDir := flag.String("model", "./gpt2", "directory containing model.safetensors, vocab.json, merges.txt")
	prompt := flag.String("prompt", "", "prompt to run (required)")
	k := flag.Int("topk", 5, "tokens to show per layer")
	posFlag := flag.String("pos", "last", "position(s) to lens: 'last', 'all', or a 0-based index")
	ablAttn := flag.String("ablate-attn", "", "comma-separated block indices whose attention output is zeroed")
	ablMLP := flag.String("ablate-mlp", "", "comma-separated block indices whose MLP output is zeroed")
	heads := flag.Int("heads", 12, "attention heads (12 for gpt2 small)")
	noColor := flag.Bool("no-color", false, "disable ANSI colors")
	showTokens := flag.Bool("tokens", false, "print the tokenization before the readout")
	gridMode := flag.Bool("grid", false, "render a layers x positions heatmap in the terminal")
	htmlOut := flag.String("html", "", "write an interactive heatmap to this HTML file")
	flag.Parse()

	if *noColor || os.Getenv("NO_COLOR") != "" {
		useColor = false
	}
	if *prompt == "" {
		fmt.Fprintln(os.Stderr, "loupe: -prompt is required")
		flag.Usage()
		os.Exit(2)
	}

	fmt.Fprintf(os.Stderr, "loupe: loading weights from %s ...\n", *modelDir)
	weights, err := LoadSafetensors(*modelDir + "/model.safetensors")
	if err != nil {
		fmt.Fprintln(os.Stderr, "loupe:", err)
		os.Exit(1)
	}
	model, err := NewModel(weights, *heads)
	if err != nil {
		fmt.Fprintln(os.Stderr, "loupe:", err)
		os.Exit(1)
	}
	tok, err := NewTokenizer(*modelDir)
	if err != nil {
		fmt.Fprintln(os.Stderr, "loupe:", err)
		os.Exit(1)
	}

	ids := tok.Encode(*prompt)
	if len(ids) == 0 {
		fmt.Fprintln(os.Stderr, "loupe: prompt tokenized to nothing")
		os.Exit(1)
	}
	if *showTokens {
		parts := make([]string, len(ids))
		for i, id := range ids {
			parts[i] = fmt.Sprintf("%d:%s", id, displayToken(tok, id))
		}
		fmt.Printf("tokens: %s\n", strings.Join(parts, " "))
	}

	attnSet, err := parseIndexList(*ablAttn, model.NLayer)
	if err != nil {
		fmt.Fprintln(os.Stderr, "loupe: -ablate-attn:", err)
		os.Exit(2)
	}
	mlpSet, err := parseIndexList(*ablMLP, model.NLayer)
	if err != nil {
		fmt.Fprintln(os.Stderr, "loupe: -ablate-mlp:", err)
		os.Exit(2)
	}
	if len(attnSet) > 0 || len(mlpSet) > 0 {
		fmt.Printf("%s\n", paint(ansiBold, fmt.Sprintf("ablation: attn=%s mlp=%s", orNone(*ablAttn), orNone(*ablMLP))))
	}

	fmt.Fprintf(os.Stderr, "loupe: %d layers, %d heads, d_model %d; running %d tokens ...\n",
		model.NLayer, model.NHead, model.NEmbd, len(ids))
	states, err := model.Forward(ids, Ablation{Attn: attnSet, MLP: mlpSet})
	if err != nil {
		fmt.Fprintln(os.Stderr, "loupe:", err)
		os.Exit(1)
	}

	if *gridMode || *htmlOut != "" {
		grid := computeLensGrid(model, tok, states, *k)
		if *gridMode {
			RenderGridTerminal(model, tok, ids, grid)
		}
		if *htmlOut != "" {
			if err := WriteHTML(*htmlOut, *prompt, model, tok, ids, grid); err != nil {
				fmt.Fprintln(os.Stderr, "loupe: writing html:", err)
				os.Exit(1)
			}
			fmt.Fprintf(os.Stderr, "loupe: wrote %s\n", *htmlOut)
		}
		return
	}

	switch *posFlag {
	case "last":
		renderPosition(model, tok, states, ids, len(ids)-1, *k)
	case "all":
		for p := 0; p < len(ids); p++ {
			renderPosition(model, tok, states, ids, p, *k)
		}
	default:
		p, err := strconv.Atoi(*posFlag)
		if err != nil || p < 0 || p >= len(ids) {
			fmt.Fprintf(os.Stderr, "loupe: -pos must be 'last', 'all', or an index in [0,%d)\n", len(ids))
			os.Exit(2)
		}
		renderPosition(model, tok, states, ids, p, *k)
	}
}

func orNone(s string) string {
	if strings.TrimSpace(s) == "" {
		return "none"
	}
	return s
}
