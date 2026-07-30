# loupe

**A logit lens you can read the source of.** `loupe` is a zero-dependency Go implementation of GPT-2 (124M) with a built-in [logit lens](https://www.alignmentforum.org/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens): it runs a prompt through the model, captures the residual stream after the embedding and after every transformer block, projects each captured state through the model's own unembedding, and prints the top-k vocabulary readout per layer.

In reverse engineering terms: the residual stream is the target's shared memory bus, and this is `strings` pointed at it - you get to watch a prediction assemble itself across 12 layers of depth.

Companion tool to *The Reverse Engineer's Guide to Mechanistic Interpretability*.

## Why this exists

Every real interpretability stack (TransformerLens, nnsight) sits on top of PyTorch, which is the right choice for research and the wrong choice for understanding what's actually happening. `loupe` is the opposite trade: the entire pipeline - safetensors parsing, byte-level BPE, attention, LayerNorm, the lens itself - is ~800 lines of plain Go with no dependencies beyond the standard library. You can read all of it in an afternoon, and every tensor operation is a `for` loop you can put a print statement inside.

## Build & run

Requires Go ≥ 1.21 and ~1.5 GB of RAM. No `go get` needed - it's stdlib only.

```sh
./download_weights.sh          # fetches gpt2 checkpoint (~500 MB) from Hugging Face
go build -o loupe .
./loupe -model ./gpt2 -prompt "The number of legs on the animal that spins webs is"
```

Expected shape of the output (illustrative):

```
── lens at position 10 (token ' is') ──
   (final position: this readout is the model's real next-token prediction)

   layer   top tokens (p)
   embed   ' the' 0.1%  |  ...
   L00     ...
   ...
   L07     ' eight' 4.2%  |  ' the' 3.1%  |  ...
   ...
   L11 *   ' eight' 31.8%  |  ' six' 5.0%  |  ...
```

The interesting part is the middle: watching *when* in depth the answer (and sometimes the unspoken intermediate) becomes legible. Early layers read as noise - that's a real property of the logit lens, not a bug, and it's exactly
the limitation that motivated successors like the tuned lens and Anthropic's
Jacobian lens.

## Flags

| flag | default | meaning |
|---|---|---|
| `-model` | `./gpt2` | directory with `model.safetensors`, `vocab.json`, `merges.txt` |
| `-prompt` | - | text to run (required) |
| `-topk` | `5` | tokens shown per layer |
| `-pos` | `last` | `last`, `all`, or a 0-based position index |
| `-ablate-attn` | - | comma-separated block indices whose attention write is zeroed |
| `-ablate-mlp` | - | comma-separated block indices whose MLP write is zeroed |
| `-tokens` | off | print the tokenization first |
| `-heads` | `12` | attention heads (change for other GPT-2 sizes) |
| `-no-color` | off | disable ANSI colors (also respects `NO_COLOR`) |
| `-grid` | off | layers × positions heatmap in the terminal (the hex-dump view) |
| `-html` | - | write a self-contained interactive heatmap to this file |

## The hex-dump view

The per-position table is fine for one position; the *grid* is where the tool earns its name. Rows are layers (embed  at the top, final block at the bottom), columns are token positions, each cell is the top lens token at that (layer, position), background heat is its probability, and cells that already match the model's final prediction are marked - so you can watch the answer propagate downward through depth and rightward through the prompt:

```sh
./loupe -model ./gpt2 -prompt "The Eiffel Tower is in the city of" -grid
./loupe -model ./gpt2 -prompt "..." -html lens.html && open lens.html
```

The HTML version is the same grid, interactive: hover any cell for the full top-k distribution at that point. It's a single self-contained file - no server, no dependencies - so it's easy to save alongside an experiment or share. Note the grid computes the lens at *every* (layer, position), so it's seq-times slower than the default last-position view; on gpt2-small a 10-token prompt takes on the order of a minute of honest, readable loops.

## Experiments to try

**Watch a fact resolve.** `-prompt "The Eiffel Tower is in the city of" -pos last` - note the depth at which `' Paris'` first enters the top-k, and how the probability sharpens layer by layer.

**NOP the network.** `-ablate-mlp 0,1,2,3,4,5,6,7,8,9,10,11` zeroes every MLP write to the residual stream - attention-only GPT-2. Compare against ablating all attention instead. Which capabilities survive each surgery says a lot about the division of labor between the two component types.

**Find a load-bearing layer.** Binary-search with `-ablate-mlp` on a factual prompt until the answer degrades; you've localized where the recall happens. (This is single-run ablation - the crude cousin of activation patching, which would transplant states between two prompts instead. Adding patching is the natural next feature; see below.)

**Positional readout.** `-pos all` on a short prompt shows the lens at every token - you can see, per position, how much of the eventual prediction is already latent while the prompt is still being read.

## Scope, honestly

- **GPT-2 small (124M), F32 safetensors.** Other GPT-2 sizes work if you pass the right `-heads` (medium=16, large=20, xl=25); anything with a different architecture won't.
- **The logit lens is `strings`, not a decompiler.** It assumes the model uses final-layer coordinates at every depth, which degrades badly in early layers. Legible late-layer readouts are meaningful; early-layer garbage is expected.
- **Naive compute.** Everything is straightforward loops; a 20-token prompt with `-pos last` takes seconds, `-pos all` noticeably longer. That's the price of readability, and for a lens on a 124M model it's fine.
- **This is a toy tool.** For real research, use [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) or [nnsight](https://nnsight.net/) - they exist so you don't have to hand-roll attention. The point of `loupe` is that you *did* hand-roll it once, so nothing in those libraries is magic to you afterwards.
