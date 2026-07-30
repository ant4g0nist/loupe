package main

// model.go - GPT-2 forward pass, from scratch, with two reverse-engineering
// affordances built in:
//
//   1. The residual stream is captured after the embedding and after every
//      transformer block, so a lens can be pointed at any depth.
//   2. Any block's attention or MLP write to the residual stream can be
//      ablated (NOP'd) by index.
//
// Weight layout notes (HuggingFace gpt2 checkpoint):
//   - Linear layers use Conv1D convention: weight shape [in, out], y = xW + b.
//   - lm_head is tied to the token embedding wte.
//   - Some exports prefix names with "transformer."; we try both.

import (
	"fmt"
	"math"
)

// Model wraps the loaded weights plus architecture hyperparameters.
type Model struct {
	w      map[string]*Tensor
	NLayer int
	NHead  int
	NEmbd  int
	NVocab int
	NCtx   int
}

// NewModel wires up a Model from loaded tensors, inferring sizes from shapes.
func NewModel(w map[string]*Tensor, nHead int) (*Model, error) {
	m := &Model{w: w, NHead: nHead}
	wte, err := m.get("wte.weight")
	if err != nil {
		return nil, err
	}
	m.NVocab = wte.Shape[0]
	m.NEmbd = wte.Shape[1]
	wpe, err := m.get("wpe.weight")
	if err != nil {
		return nil, err
	}
	m.NCtx = wpe.Shape[0]
	for {
		if _, err := m.get(fmt.Sprintf("h.%d.ln_1.weight", m.NLayer)); err != nil {
			break
		}
		m.NLayer++
	}
	if m.NLayer == 0 {
		return nil, fmt.Errorf("model: found no transformer blocks (unexpected weight names?)")
	}
	if m.NEmbd%m.NHead != 0 {
		return nil, fmt.Errorf("model: n_embd %d not divisible by n_head %d", m.NEmbd, m.NHead)
	}
	return m, nil
}

func (m *Model) get(name string) (*Tensor, error) {
	if t, ok := m.w[name]; ok {
		return t, nil
	}
	if t, ok := m.w["transformer."+name]; ok {
		return t, nil
	}
	return nil, fmt.Errorf("model: missing tensor %q", name)
}

func (m *Model) must(name string) *Tensor {
	t, err := m.get(name)
	if err != nil {
		panic(err)
	}
	return t
}

// layerNorm applies LayerNorm with weight g and bias b (eps 1e-5) to x.
func layerNorm(x []float32, g, b *Tensor) []float32 {
	n := len(x)
	var mean float64
	for _, v := range x {
		mean += float64(v)
	}
	mean /= float64(n)
	var vsum float64
	for _, v := range x {
		d := float64(v) - mean
		vsum += d * d
	}
	inv := 1.0 / math.Sqrt(vsum/float64(n)+1e-5)
	out := make([]float32, n)
	for i, v := range x {
		out[i] = float32((float64(v)-mean)*inv)*g.Data[i] + b.Data[i]
	}
	return out
}

// linear computes y = xW + b for one vector x, W row-major [in, out].
func linear(x []float32, W, b *Tensor) []float32 {
	in := W.Shape[0]
	out := W.Shape[1]
	y := make([]float32, out)
	if b != nil {
		copy(y, b.Data)
	}
	for i := 0; i < in; i++ {
		xi := x[i]
		if xi == 0 {
			continue
		}
		row := W.Data[i*out : (i+1)*out]
		for o, wv := range row {
			y[o] += xi * wv
		}
	}
	return y
}

func geluNew(x float32) float32 {
	// GPT-2's tanh-approximated GELU.
	v := float64(x)
	return float32(0.5 * v * (1.0 + math.Tanh(math.Sqrt(2.0/math.Pi)*(v+0.044715*v*v*v))))
}

func softmaxInPlace(x []float32) {
	max := x[0]
	for _, v := range x {
		if v > max {
			max = v
		}
	}
	var sum float64
	for i, v := range x {
		e := math.Exp(float64(v - max))
		x[i] = float32(e)
		sum += e
	}
	for i := range x {
		x[i] = float32(float64(x[i]) / sum)
	}
}

// Ablation lists block indices whose attention or MLP outputs are zeroed.
//
// It also carries the two neuron-level affordances used by neuron.go: pinning
// an individual MLP neuron to a fixed value, and capturing a layer's MLP
// hidden activations on the way past.
type Ablation struct {
	Attn map[int]bool
	MLP  map[int]bool

	// Clamp pins one MLP neuron to a fixed post-GELU value. Key is
	// [layer, neuron index]; the write to the residual stream then happens
	// with that value substituted in.
	Clamp map[[2]int]float32

	// Trace, if non-nil, captures MLP hidden activations and can cut the
	// forward pass short once the layer of interest has run.
	Trace *Trace
}

// Trace captures the post-GELU MLP hidden vector of one layer at every
// position, and optionally stops the forward pass early.
type Trace struct {
	Layer     int         // which block's MLP hidden state to capture
	StopAfter int         // if > 0, run only this many blocks
	Hidden    [][]float32 // filled in by Forward: [position][d_mlp]
}

// Forward runs the model over token ids and returns the residual stream
// captured at every depth: states[0] is the post-embedding stream, and
// states[L+1] is the stream after block L. Each state is [seq][n_embd].
func (m *Model) Forward(ids []int, ab Ablation) ([][][]float32, error) {
	seq := len(ids)
	if seq == 0 {
		return nil, fmt.Errorf("model: empty prompt")
	}
	if seq > m.NCtx {
		return nil, fmt.Errorf("model: prompt of %d tokens exceeds context %d", seq, m.NCtx)
	}
	wte := m.must("wte.weight")
	wpe := m.must("wpe.weight")

	x := make([][]float32, seq)
	for p, id := range ids {
		if id < 0 || id >= m.NVocab {
			return nil, fmt.Errorf("model: token id %d out of range", id)
		}
		row := make([]float32, m.NEmbd)
		te := wte.Row(id)
		pe := wpe.Row(p)
		for i := 0; i < m.NEmbd; i++ {
			row[i] = te[i] + pe[i]
		}
		x[p] = row
	}

	states := make([][][]float32, 0, m.NLayer+1)
	states = append(states, copyState(x))

	headDim := m.NEmbd / m.NHead
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	for l := 0; l < m.NLayer; l++ {
		pfx := fmt.Sprintf("h.%d.", l)
		ln1w, ln1b := m.must(pfx+"ln_1.weight"), m.must(pfx+"ln_1.bias")
		attW, attB := m.must(pfx+"attn.c_attn.weight"), m.must(pfx+"attn.c_attn.bias")
		prjW, prjB := m.must(pfx+"attn.c_proj.weight"), m.must(pfx+"attn.c_proj.bias")
		ln2w, ln2b := m.must(pfx+"ln_2.weight"), m.must(pfx+"ln_2.bias")
		fcW, fcB := m.must(pfx+"mlp.c_fc.weight"), m.must(pfx+"mlp.c_fc.bias")
		mpW, mpB := m.must(pfx+"mlp.c_proj.weight"), m.must(pfx+"mlp.c_proj.bias")

		// ---- attention sublayer ----
		if !ab.Attn[l] {
			q := make([][]float32, seq)
			k := make([][]float32, seq)
			v := make([][]float32, seq)
			for p := 0; p < seq; p++ {
				qkv := linear(layerNorm(x[p], ln1w, ln1b), attW, attB)
				q[p] = qkv[0:m.NEmbd]
				k[p] = qkv[m.NEmbd : 2*m.NEmbd]
				v[p] = qkv[2*m.NEmbd : 3*m.NEmbd]
			}
			for p := 0; p < seq; p++ {
				merged := make([]float32, m.NEmbd)
				for h := 0; h < m.NHead; h++ {
					off := h * headDim
					scores := make([]float32, p+1)
					for t := 0; t <= p; t++ {
						var dot float32
						for d := 0; d < headDim; d++ {
							dot += q[p][off+d] * k[t][off+d]
						}
						scores[t] = dot * scale
					}
					softmaxInPlace(scores)
					for t := 0; t <= p; t++ {
						s := scores[t]
						for d := 0; d < headDim; d++ {
							merged[off+d] += s * v[t][off+d]
						}
					}
				}
				proj := linear(merged, prjW, prjB)
				for i := 0; i < m.NEmbd; i++ {
					x[p][i] += proj[i]
				}
			}
		}

		// ---- MLP sublayer ----
		if !ab.MLP[l] {
			for p := 0; p < seq; p++ {
				hidden := linear(layerNorm(x[p], ln2w, ln2b), fcW, fcB)
				for i := range hidden {
					hidden[i] = geluNew(hidden[i])
				}
				// Neuron surgery: pin individual neurons before they get to
				// write anything to the residual stream.
				for key, v := range ab.Clamp {
					if key[0] == l {
						hidden[key[1]] = v
					}
				}
				if ab.Trace != nil && ab.Trace.Layer == l {
					snap := make([]float32, len(hidden))
					copy(snap, hidden)
					ab.Trace.Hidden = append(ab.Trace.Hidden, snap)
				}
				out := linear(hidden, mpW, mpB)
				for i := 0; i < m.NEmbd; i++ {
					x[p][i] += out[i]
				}
			}
		}

		states = append(states, copyState(x))

		if ab.Trace != nil && ab.Trace.StopAfter > 0 && l+1 >= ab.Trace.StopAfter {
			break
		}
	}
	return states, nil
}

func copyState(x [][]float32) [][]float32 {
	out := make([][]float32, len(x))
	for i, row := range x {
		c := make([]float32, len(row))
		copy(c, row)
		out[i] = c
	}
	return out
}

// Unembed applies the final LayerNorm and the tied unembedding to one residual
// vector, returning a probability distribution over the vocabulary.
func (m *Model) Unembed(h []float32) []float32 {
	normed := layerNorm(h, m.must("ln_f.weight"), m.must("ln_f.bias"))
	wte := m.must("wte.weight")
	logits := make([]float32, m.NVocab)
	for v := 0; v < m.NVocab; v++ {
		row := wte.Row(v)
		var dot float32
		for i, hv := range normed {
			dot += hv * row[i]
		}
		logits[v] = dot
	}
	softmaxInPlace(logits)
	return logits
}
