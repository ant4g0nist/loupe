package main

// viz.go - the "hex dump" views: a layers-by-positions heatmap of the lens.
//
// Terminal mode (-grid) renders the grid with ANSI 256-color background heat.
// HTML mode (-html out.html) writes a self-contained interactive page: hover
// any cell for the full top-k readout at that (layer, position).

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// LensCell is one ranked token in a lens readout.
type LensCell struct {
	T string  `json:"t"`
	P float64 `json:"p"`
}

func cleanToken(tok *Tokenizer, id int) string {
	s := tok.Decode(id)
	s = strings.ReplaceAll(s, "\n", "\u23ce")
	s = strings.ReplaceAll(s, "\t", "\u21e5")
	return s
}

// computeLensGrid runs the unembedding at every (layer, position) and keeps
// the top-k readout. grid[layer][pos] is a descending list of k cells.
func computeLensGrid(m *Model, tok *Tokenizer, states [][][]float32, k int) [][][]LensCell {
	nLayers := len(states)
	seq := len(states[0])
	grid := make([][][]LensCell, nLayers)
	for li := 0; li < nLayers; li++ {
		grid[li] = make([][]LensCell, seq)
		for p := 0; p < seq; p++ {
			probs := m.Unembed(states[li][p])
			best := topK(probs, k)
			cells := make([]LensCell, len(best))
			for i, r := range best {
				cells[i] = LensCell{T: cleanToken(tok, r.id), P: float64(r.prob)}
			}
			grid[li][p] = cells
		}
		fmt.Fprintf(os.Stderr, "\rloupe: lens grid %d/%d layers", li+1, nLayers)
	}
	fmt.Fprintln(os.Stderr)
	return grid
}

// ---------------------------------------------------------------------------
// Terminal heatmap
// ---------------------------------------------------------------------------

func heatCell(s string, p float64, match bool) string {
	if !useColor {
		if match {
			return "[" + s + "]"
		}
		return " " + s + " "
	}
	// background ramp: dim gray -> deep orange
	bg := 235
	fg := 250
	switch {
	case p >= 0.60:
		bg, fg = 202, 232
	case p >= 0.35:
		bg, fg = 166, 232
	case p >= 0.15:
		bg, fg = 130, 255
	case p >= 0.05:
		bg, fg = 94, 255
	case p >= 0.01:
		bg, fg = 238, 250
	}
	style := fmt.Sprintf("\x1b[48;5;%dm\x1b[38;5;%dm", bg, fg)
	if match {
		style += ansiBold
	}
	return style + s + ansiReset
}

func fitCell(s string, w int) string {
	r := []rune(s)
	if len(r) > w {
		r = r[:w-1]
		return string(r) + "\u2026"
	}
	return string(r) + strings.Repeat(" ", w-len(r))
}

// RenderGridTerminal prints the heatmap: rows = layers (embed at top), columns
// = token positions. Bold cells already match the model's final prediction at
// that position.
func RenderGridTerminal(m *Model, tok *Tokenizer, ids []int, grid [][][]LensCell) {
	seq := len(ids)
	nStates := len(grid)
	const w = 11

	finalTop := make([]string, seq)
	for p := 0; p < seq; p++ {
		finalTop[p] = grid[nStates-1][p][0].T
	}

	// column headers: position index, then the prompt token at that position
	fmt.Printf("\n%-8s", "")
	for p := 0; p < seq; p++ {
		fmt.Printf(" %s", paint(ansiDim, fitCell(fmt.Sprintf("[%d]", p), w)))
	}
	fmt.Printf("\n%-8s", paint(ansiDim, "token"))
	for p := 0; p < seq; p++ {
		fmt.Printf(" %s", paint(ansiDim, fitCell(cleanToken(tok, ids[p]), w)))
	}
	fmt.Println()
	fmt.Println(paint(ansiDim, strings.Repeat("\u2500", 8+seq*(w+1))))

	for li := 0; li < nStates; li++ {
		fmt.Printf("%-8s", layerLabel(li, m.NLayer))
		for p := 0; p < seq; p++ {
			c := grid[li][p][0]
			fmt.Printf(" %s", heatCell(fitCell(c.T, w), c.P, c.T == finalTop[p]))
		}
		fmt.Println()
	}

	fmt.Println(paint(ansiDim, strings.Repeat("\u2500", 8+seq*(w+1))))
	fmt.Printf("%s\n", paint(ansiDim,
		"each cell: top lens token at (layer, position); heat = probability; bold = already matches the final prediction"))
	if useColor {
		fmt.Printf("%s  ", paint(ansiDim, "heat:"))
		for _, th := range []struct {
			label string
			p     float64
		}{{"<1%", 0}, {"1%", 0.01}, {"5%", 0.05}, {"15%", 0.15}, {"35%", 0.35}, {"60%+", 0.6}} {
			fmt.Printf("%s ", heatCell(" "+th.label+" ", th.p, false))
		}
		fmt.Println()
	}
}

// ---------------------------------------------------------------------------
// HTML export
// ---------------------------------------------------------------------------

type htmlPayload struct {
	Prompt string       `json:"prompt"`
	Tokens []string     `json:"tokens"`
	Layers []string     `json:"layers"`
	Grid   [][][]LensCell `json:"grid"`
	Model  string       `json:"model"`
}

// WriteHTML writes a self-contained interactive heatmap page.
func WriteHTML(path, prompt string, m *Model, tok *Tokenizer, ids []int, grid [][][]LensCell) error {
	tokens := make([]string, len(ids))
	for i, id := range ids {
		tokens[i] = cleanToken(tok, id)
	}
	layers := make([]string, len(grid))
	for i := range grid {
		layers[i] = layerLabel(i, m.NLayer)
	}
	payload := htmlPayload{
		Prompt: prompt,
		Tokens: tokens,
		Layers: layers,
		Grid:   grid,
		Model:  fmt.Sprintf("gpt2 \u00b7 %d layers \u00b7 %d heads \u00b7 d_model %d", m.NLayer, m.NHead, m.NEmbd),
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	page := strings.Replace(htmlTemplate, "__PAYLOAD__", string(data), 1)
	return os.WriteFile(path, []byte(page), 0o644)
}

const htmlTemplate = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>loupe - lens readout</title>
<style>
  :root{
    --bg:#111110; --panel:#1a1918; --line:#2c2b29;
    --text:#d8d6d0; --dim:#8a8880; --clay:#e0784f; --clay-dark:#7a3d26;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);
    font-family:"SF Mono",ui-monospace,"Cascadia Mono",Menlo,Consolas,monospace;
    font-size:13px;padding:28px 30px 120px}
  h1{font-size:15px;font-weight:600;letter-spacing:.04em;margin-bottom:6px}
  h1 span{color:var(--clay)}
  .meta{color:var(--dim);margin-bottom:4px}
  .prompt{color:var(--text);margin-bottom:22px;max-width:900px;line-height:1.5}
  .prompt b{color:var(--clay)}
  .wrap{overflow-x:auto;border:1px solid var(--line);border-radius:8px;
    background:var(--panel);padding:14px;display:inline-block;max-width:100%}
  table{border-collapse:collapse}
  th,td{padding:0;border:1px solid var(--bg)}
  th{color:var(--dim);font-weight:400;font-size:11px}
  th.tok{max-width:96px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
    padding:4px 6px;text-align:left}
  th.layer{padding:3px 10px 3px 4px;text-align:right;white-space:nowrap}
  td.cell{min-width:74px;max-width:110px;padding:5px 7px;cursor:crosshair;
    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#c9c7c0}
  td.cell.match{outline:1px solid var(--clay);outline-offset:-1px;color:#fff}
  td.cell.sel{outline:2px solid #fff;outline-offset:-2px}
  #panel{position:fixed;left:0;right:0;bottom:0;background:var(--panel);
    border-top:1px solid var(--line);padding:12px 30px;min-height:84px}
  #panel .where{color:var(--dim);margin-bottom:6px}
  #panel .where b{color:var(--clay)}
  .bar{display:inline-flex;align-items:center;margin-right:22px;margin-bottom:4px}
  .bar .t{margin-right:8px;white-space:pre}
  .bar .track{width:110px;height:8px;background:var(--line);border-radius:4px;
    overflow:hidden;margin-right:8px}
  .bar .fill{height:100%;background:var(--clay)}
  .bar .p{color:var(--dim);font-size:11px}
  .legend{color:var(--dim);margin-top:14px;font-size:11px}
  .legend i{display:inline-block;width:26px;height:10px;border-radius:2px;
    margin:0 4px -1px 10px}
</style>
</head>
<body>
<h1>loupe <span>&#9674;</span> logit lens readout</h1>
<div class="meta" id="model"></div>
<div class="prompt" id="prompt"></div>
<div class="wrap"><table id="grid"></table></div>
<div class="legend">heat = top-1 probability
  <i style="background:#242320"></i>&lt;1%
  <i style="background:#3a2b21"></i>5%
  <i style="background:#6b3a22"></i>15%
  <i style="background:#a34e28"></i>35%
  <i style="background:#e0784f"></i>60%+
  &nbsp;&nbsp;outlined = already matches the final prediction &middot; hover a cell for the full readout
</div>
<div id="panel"><div class="where">hover a cell&hellip;</div><div id="bars"></div></div>
<script>
var D = __PAYLOAD__;

function heat(p){
  var stops=[[0.0,36,35,32],[0.01,58,43,33],[0.05,107,58,34],[0.15,163,78,40],[0.35,224,120,79],[0.60,240,150,100]];
  var c=stops[0];
  for(var i=0;i<stops.length;i++){ if(p>=stops[i][0]) c=stops[i]; }
  return "rgb("+c[1]+","+c[2]+","+c[3]+")";
}
function esc(s){
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}
function show(li,p){
  var where=document.querySelector("#panel .where");
  where.innerHTML="layer <b>"+esc(D.layers[li])+"</b> &middot; position <b>"+p+
    "</b> (reading token <b>'"+esc(D.tokens[p])+"'</b>)"+
    (p+1<D.tokens.length ? " &middot; actual next token: <b>'"+esc(D.tokens[p+1])+"'</b>" : " &middot; final position");
  var bars=document.getElementById("bars");
  bars.innerHTML="";
  var cells=D.grid[li][p];
  for(var i=0;i<cells.length;i++){
    var b=document.createElement("span"); b.className="bar";
    b.innerHTML="<span class='t'>'"+esc(cells[i].t)+"'</span>"+
      "<span class='track'><span class='fill' style='width:"+Math.max(2,Math.round(cells[i].p*110))+"px'></span></span>"+
      "<span class='p'>"+(cells[i].p*100).toFixed(1)+"%</span>";
    bars.appendChild(b);
  }
}
function build(){
  document.getElementById("model").textContent=D.model;
  document.getElementById("prompt").innerHTML="prompt: <b>"+esc(D.prompt)+"</b>";
  var nL=D.grid.length, seq=D.tokens.length;
  var finalTop=[];
  for(var p=0;p<seq;p++){ finalTop.push(D.grid[nL-1][p][0].t); }
  var t=document.getElementById("grid");
  var hr=document.createElement("tr");
  hr.appendChild(document.createElement("th"));
  for(var p=0;p<seq;p++){
    var th=document.createElement("th"); th.className="tok";
    th.textContent="["+p+"] '"+D.tokens[p]+"'";
    hr.appendChild(th);
  }
  t.appendChild(hr);
  for(var li=0;li<nL;li++){
    var tr=document.createElement("tr");
    var lh=document.createElement("th"); lh.className="layer";
    lh.textContent=D.layers[li];
    tr.appendChild(lh);
    for(var p=0;p<seq;p++){
      var td=document.createElement("td");
      var cell=D.grid[li][p][0];
      td.className="cell"+(cell.t===finalTop[p]?" match":"");
      td.textContent=cell.t;
      td.title=(cell.p*100).toFixed(1)+"%";
      td.style.background=heat(cell.p);
      (function(li,p,td){
        td.addEventListener("mouseenter",function(){
          var prev=document.querySelector("td.sel");
          if(prev){prev.classList.remove("sel");}
          td.classList.add("sel");
          show(li,p);
        });
      })(li,p,td);
      tr.appendChild(td);
    }
    t.appendChild(tr);
  }
}
build();
</script>
</body>
</html>
`
