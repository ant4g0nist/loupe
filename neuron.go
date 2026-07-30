package main

// neuron.go - neuron-level experiments.
//
// Two questions, in the order you should ask them:
//
//   1. Which MLP neuron is pushing the model toward a particular next token?
//      Answered by direct logit attribution: each neuron writes
//      h_j * W_proj[j] into the residual stream, so its pull on token T is
//      h_j * <W_proj[j] . g, wte[T]>, where g is the final LayerNorm gain.
//      This is a ranking heuristic, not proof, so we confirm it by clamping.
//
//   2. What does that neuron actually respond to? Answered by scanning a
//      corpus for the contexts where it fires hardest.
//
// The gap between the answers is the point of the exercise.

import (
	"bufio"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// neuronScore is one neuron's attribution or activation.
type neuronScore struct {
	idx   int
	score float32
}

// NeuronLogitAttribution ranks every MLP neuron in a layer by how much it
// pushes the final-position logit of targetToken, given that layer's captured
// post-GELU hidden vector.
//
// This drops the LayerNorm mean-subtraction and the 1/sigma scale. Both are
// shared across neurons at a position, so neither changes the ranking.
func (m *Model) NeuronLogitAttribution(layer int, hidden []float32, targetToken int) []neuronScore {
	g := m.must("ln_f.weight")
	wte := m.must("wte.weight")
	proj := m.must(fmt.Sprintf("h.%d.mlp.c_proj.weight", layer))

	tgt := wte.Row(targetToken)
	dir := make([]float32, m.NEmbd)
	for i := 0; i < m.NEmbd; i++ {
		dir[i] = g.Data[i] * tgt[i]
	}

	out := make([]neuronScore, len(hidden))
	for j := range hidden {
		row := proj.Row(j)
		var dot float32
		for i, d := range dir {
			dot += row[i] * d
		}
		out[j] = neuronScore{idx: j, score: hidden[j] * dot}
	}
	sort.Slice(out, func(a, b int) bool { return out[a].score > out[b].score })
	return out
}

// runNeuronAttrib prints the neurons in a layer most responsible for a target
// token, then causally confirms the top few by zero-clamping each one.
func runNeuronAttrib(m *Model, tok *Tokenizer, ids []int, layer int, target string, topN int) {
	tgtIDs := tok.Encode(target)
	if len(tgtIDs) != 1 {
		fmt.Fprintf(os.Stderr, "loupe: -target %q is %d tokens, need exactly 1\n", target, len(tgtIDs))
		os.Exit(2)
	}
	tgt := tgtIDs[0]
	pos := len(ids) - 1

	tr := &Trace{Layer: layer}
	states, err := m.Forward(ids, Ablation{Trace: tr})
	if err != nil {
		fmt.Fprintln(os.Stderr, "loupe:", err)
		os.Exit(1)
	}
	base := m.Unembed(states[len(states)-1][pos])[tgt]

	ranked := m.NeuronLogitAttribution(layer, tr.Hidden[pos], tgt)

	fmt.Printf("\n%s\n", paint(ansiBold, fmt.Sprintf(
		"── neurons in L%02d pushing %s at position %d ──", layer, displayToken(tok, tgt), pos)))
	fmt.Printf("   baseline P(%s) = %.2f%%\n\n", displayToken(tok, tgt), base*100)
	fmt.Printf("   %-10s %-14s %-12s %s\n", "neuron", "attribution", "activation", "P(target) if pinned to 0")

	for i := 0; i < topN && i < len(ranked); i++ {
		n := ranked[i]
		abl := Ablation{Clamp: map[[2]int]float32{{layer, n.idx}: 0}}
		st2, err := m.Forward(ids, abl)
		if err != nil {
			fmt.Fprintln(os.Stderr, "loupe:", err)
			os.Exit(1)
		}
		got := m.Unembed(st2[len(st2)-1][pos])[tgt]
		delta := (got - base) * 100
		fmt.Printf("   %-10d %-14.3f %-12.3f %.2f%%  (%+.2f)\n",
			n.idx, n.score, tr.Hidden[pos][n.idx], got*100, delta)
	}
	fmt.Printf("\n   %s\n", paint(ansiDim,
		"attribution ranks; the clamp column is the causal check"))
}

// runClampSweep pins one neuron to a range of values and shows how the model's
// top predictions move.
func runClampSweep(m *Model, tok *Tokenizer, ids []int, layer, neuron int, values []float32, k int) {
	pos := len(ids) - 1
	fmt.Printf("\n%s\n\n", paint(ansiBold, fmt.Sprintf(
		"── clamping L%02d neuron %d at position %d ──", layer, neuron, pos)))
	fmt.Printf("   %-12s %s\n", "pinned to", "top tokens (p)")

	tr := &Trace{Layer: layer}
	if _, err := m.Forward(ids, Ablation{Trace: tr}); err == nil && len(tr.Hidden) > pos {
		fmt.Printf("   %-12s %s\n", "(natural)", paint(ansiDim,
			fmt.Sprintf("this neuron's unmodified value here is %.3f", tr.Hidden[pos][neuron])))
	}

	for _, v := range values {
		abl := Ablation{Clamp: map[[2]int]float32{{layer, neuron}: v}}
		st, err := m.Forward(ids, abl)
		if err != nil {
			fmt.Fprintln(os.Stderr, "loupe:", err)
			os.Exit(1)
		}
		probs := m.Unembed(st[len(st)-1][pos])
		cells := make([]string, 0, k)
		for _, r := range topK(probs, k) {
			cells = append(cells, fmt.Sprintf("%s %.1f%%", displayToken(tok, r.id), r.prob*100))
		}
		fmt.Printf("   %-12.1f %s\n", v, strings.Join(cells, paint(ansiDim, "  |  ")))
	}
}

// runNeuronAct prints one neuron's activation at every position of a prompt,
// which is how you ask "does this thing fire here" without moving anything.
func runNeuronAct(m *Model, tok *Tokenizer, ids []int, layer, neuron int) {
	tr := &Trace{Layer: layer, StopAfter: layer + 1}
	if _, err := m.Forward(ids, Ablation{Trace: tr}); err != nil {
		fmt.Fprintln(os.Stderr, "loupe:", err)
		os.Exit(1)
	}
	fmt.Printf("\n%s\n\n", paint(ansiBold, fmt.Sprintf(
		"── L%02d neuron %d activation by position ──", layer, neuron)))
	for p, h := range tr.Hidden {
		bar := ""
		if n := int(h[neuron] * 8); n > 0 {
			bar = strings.Repeat("#", n)
		}
		fmt.Printf("   %2d  %-14s %7.3f  %s\n", p, displayToken(tok, ids[p]), h[neuron], paint(ansiClay, bar))
	}
}

// scanHit is one corpus position where the watched neuron fired.
type scanHit struct {
	act   float32
	chunk int
	pos   int
}

// runNeuronScan sweeps a corpus and reports the contexts where one neuron
// fires hardest. This is the honest second question: not "does moving it
// change the output" but "what is it actually responding to".
func runNeuronScan(m *Model, tok *Tokenizer, corpusPath string, layer, neuron, window, topN, maxChunks int) {
	f, err := os.Open(corpusPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "loupe:", err)
		os.Exit(1)
	}
	defer f.Close()

	var sb strings.Builder
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		sb.WriteString(sc.Text())
		sb.WriteString("\n")
	}
	ids := tok.Encode(sb.String())
	fmt.Fprintf(os.Stderr, "loupe: corpus is %d tokens\n", len(ids))

	// Sample windows spread evenly across the whole corpus. Taking the first N
	// instead would report whatever is in the front matter, which is how you
	// end up "discovering" a publisher's address.
	total := len(ids) / window
	stride := 1
	if maxChunks > 0 && total > maxChunks {
		stride = total / maxChunks
	}
	var chunks [][]int
	for c := 0; c < total; c += stride {
		i := c * window
		chunks = append(chunks, ids[i:i+window])
		if maxChunks > 0 && len(chunks) >= maxChunks {
			break
		}
	}
	fmt.Fprintf(os.Stderr, "loupe: scanning L%02d neuron %d over %d windows of %d tokens ...\n",
		layer, neuron, len(chunks), window)

	var (
		mu   sync.Mutex
		hits []scanHit
		wg   sync.WaitGroup
	)
	work := make(chan int, len(chunks))
	for i := range chunks {
		work <- i
	}
	close(work)

	workers := runtime.NumCPU()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for ci := range work {
				tr := &Trace{Layer: layer, StopAfter: layer + 1}
				if _, err := m.Forward(chunks[ci], Ablation{Trace: tr}); err != nil {
					continue
				}
				local := make([]scanHit, 0, len(tr.Hidden))
				for p, h := range tr.Hidden {
					local = append(local, scanHit{act: h[neuron], chunk: ci, pos: p})
				}
				mu.Lock()
				hits = append(hits, local...)
				mu.Unlock()
			}
		}()
	}
	wg.Wait()

	sort.Slice(hits, func(a, b int) bool { return hits[a].act > hits[b].act })

	fmt.Printf("\n%s\n\n", paint(ansiBold, fmt.Sprintf(
		"── contexts that most activate L%02d neuron %d ──", layer, neuron)))
	seen := 0
	for _, h := range hits {
		if seen >= topN {
			break
		}
		ch := chunks[h.chunk]
		lo := h.pos - 8
		if lo < 0 {
			lo = 0
		}
		var left strings.Builder
		for i := lo; i < h.pos; i++ {
			left.WriteString(tok.Decode(ch[i]))
		}
		peak := tok.Decode(ch[h.pos])
		var right strings.Builder
		for i := h.pos + 1; i < h.pos+4 && i < len(ch); i++ {
			right.WriteString(tok.Decode(ch[i]))
		}
		clean := func(s string) string {
			return strings.ReplaceAll(strings.ReplaceAll(s, "\n", " "), "\t", " ")
		}
		fmt.Printf("   %6.2f  ...%s%s%s...\n", h.act,
			clean(left.String()), paint(ansiClay, "["+clean(peak)+"]"), clean(right.String()))
		seen++
	}
}

// parseClampSpec parses "layer:neuron" or "layer:neuron:value".
func parseClampSpec(s string) (layer, neuron int, val float32, hasVal bool, err error) {
	parts := strings.Split(s, ":")
	if len(parts) < 2 || len(parts) > 3 {
		return 0, 0, 0, false, fmt.Errorf("want layer:neuron or layer:neuron:value, got %q", s)
	}
	if layer, err = strconv.Atoi(parts[0]); err != nil {
		return 0, 0, 0, false, fmt.Errorf("bad layer %q", parts[0])
	}
	if neuron, err = strconv.Atoi(parts[1]); err != nil {
		return 0, 0, 0, false, fmt.Errorf("bad neuron %q", parts[1])
	}
	if len(parts) == 3 {
		v, e := strconv.ParseFloat(parts[2], 32)
		if e != nil {
			return 0, 0, 0, false, fmt.Errorf("bad value %q", parts[2])
		}
		return layer, neuron, float32(v), true, nil
	}
	return layer, neuron, 0, false, nil
}
