# Qwen4 vs Claude Opus 4.8 vs Opus 5.5 — same prompts, single-file HTML animations

Each model got the same prompt and returned one self-contained HTML page. One run per prompt, no tools, no retries.

| Model | Where it ran | Settings |
|---|---|---|
| Qwen4-35B-A3B | one DGX Spark, this repo's engine | temp 1.0, top_p 0.95, top_k 20, reasoning high |
| Claude Opus 4.8 | Anthropic API | extended thinking, budget 16000 |
| Claude Opus 5.5 | Anthropic API | extended thinking, budget 16000 |

- `japan/` — six Japan scenes + a pelican riding a bicycle. Prompts: `japan/prompts.json`.
- `taiwan/` — seven Taiwan scenes (Taipei 101 fireworks, Sun Moon Lake, bubble tea, Alishan train, Jiufen, night market, Formosan black bear on a scooter). Prompts: `taiwan/prompts.json`.
- `grid.png` in each folder is a still from every page.

## Fixes

Five pages had a small bug that stopped them from running. The fixed page has the normal name and the untouched model output sits next to it as `*.original.html`.

| Page | Fix |
|---|---|
| `japan/qwen4-35b-a3b/pelican-bicycle` | animation clock `t` was never incremented |
| `japan/claude-opus-4-8/osaka-sakura` | `const` reassigned → `let` |
| `japan/claude-opus-4-8/pelican-bicycle` | object literal typo `{x:660,y=560,y:560}` |
| `taiwan/qwen4-35b-a3b/alishan-train` | object literal typo `return{a:P:...}` (twice) |
| `taiwan/claude-opus-4-8/sun-moon-lake` | color helper fed `rgb()` strings to a hex parser; negative ellipse radius |

Judging in the posts was a Claude vision pass per prompt, then checked by hand. One run each is not a benchmark; open the pages and judge for yourself.

---

# 中文

同一題丟給三個模型，各自交回一個會動的 HTML 網頁。每題只跑一次，不給工具、不重跑。

- `japan/`：六個日本場景加一題鵜鶘騎腳踏車。
- `taiwan/`：七個台灣題，台北 101 跨年煙火、日月潭、珍奶、阿里山小火車、九份、夜市、台灣黑熊騎機車。

有五支網頁有小錯跑不起來，修好的用原本檔名，模型的原始輸出放在旁邊的 `*.original.html`。修了什麼寫在上面的表。

貼文裡的評分是先讓 Claude 看畫面判，我再自己看過一遍。每題一次不算跑分，網頁都在這裡，可以自己打開看。
