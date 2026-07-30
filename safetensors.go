package main

// safetensors.go - minimal reader for the safetensors format.
//
// Layout of a .safetensors file:
//   [8 bytes]  little-endian uint64: header length N
//   [N bytes]  JSON header: {"tensor_name": {"dtype":"F32","shape":[..],"data_offsets":[start,end]}, ...}
//   [rest]     raw tensor bytes; offsets are relative to the end of the header
//
// We only support F32, which is what the reference GPT-2 checkpoints ship as.

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// Tensor is a dense row-major float32 tensor.
type Tensor struct {
	Data  []float32
	Shape []int
}

// Rows returns Shape[0].
func (t *Tensor) Rows() int { return t.Shape[0] }

// Cols returns Shape[1] for 2-D tensors.
func (t *Tensor) Cols() int { return t.Shape[1] }

// Row returns row r of a 2-D tensor as a slice view.
func (t *Tensor) Row(r int) []float32 {
	c := t.Shape[1]
	return t.Data[r*c : (r+1)*c]
}

type stEntry struct {
	Dtype       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

// LoadSafetensors reads every F32 tensor in the file into memory.
func LoadSafetensors(path string) (map[string]*Tensor, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) < 8 {
		return nil, fmt.Errorf("safetensors: file too short")
	}
	hlen := binary.LittleEndian.Uint64(raw[:8])
	if uint64(len(raw)) < 8+hlen {
		return nil, fmt.Errorf("safetensors: truncated header")
	}
	header := raw[8 : 8+hlen]
	body := raw[8+hlen:]

	var entries map[string]json.RawMessage
	if err := json.Unmarshal(header, &entries); err != nil {
		return nil, fmt.Errorf("safetensors: bad header json: %w", err)
	}

	out := make(map[string]*Tensor, len(entries))
	for name, rm := range entries {
		if name == "__metadata__" {
			continue
		}
		var e stEntry
		if err := json.Unmarshal(rm, &e); err != nil {
			return nil, fmt.Errorf("safetensors: bad entry %q: %w", name, err)
		}
		if e.Dtype != "F32" {
			return nil, fmt.Errorf("safetensors: tensor %q has dtype %s (only F32 supported; use the reference gpt2 checkpoint)", name, e.Dtype)
		}
		start, end := e.DataOffsets[0], e.DataOffsets[1]
		if start < 0 || end > int64(len(body)) || end < start {
			return nil, fmt.Errorf("safetensors: bad offsets for %q", name)
		}
		b := body[start:end]
		n := len(b) / 4
		data := make([]float32, n)
		for i := 0; i < n; i++ {
			data[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : i*4+4]))
		}
		out[name] = &Tensor{Data: data, Shape: e.Shape}
	}
	return out, nil
}
