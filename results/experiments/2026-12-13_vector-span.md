# 直積で何次元失うか。反例を使った仮説探索とLeanでの検証

[スカラー版](2026-12-13_scalar-pi-span.md)で得た判定法を、各座標がベクトルを取る問題に適用すると失敗した。そこで、集合の要素数などに加え、点同士を足す・引くという操作から作った特徴量を比較した。過去の反例を記録し、全反例と整合する候補だけを再検査した。

**得られた条件**　各集合について、点同士の差をすべて集めて線形包を作る。元の点の線形包より狭くなる集合が高々一つなら、直積を取る順序を変えても結果が一致する。逆も成り立つ。

## なぜ「何次元失うか」まで分かるのか

有理数の平面で点 (1, 0) と (1, 1) を選ぶ。この2点は平面を張るが、差はすべて縦方向で、1次元しか張らない。この集合には2点あるため、前回の「非ゼロの1点に固定」の条件では検出できなかった。

各座標で同じ2点を使い、座標を4個並べる。別々に線形結合できれば合計8次元ある。先に直積を取ると、4個の横成分はいつも同じ係数の和になる。自由に選べるのは4個の縦成分と共通の横成分で計5次元。失うのは3次元となる。

一般に体 K 上の有限個のベクトル空間に空でない集合 Sᵢ を取る。Dᵢ を Sᵢ 内の全ての差の線形包とする。

- 各集合から基準点を一つ取ると、集合の線形包は Dᵢ に基準点を加えて生成できる。追加される次元は0か1。
- 直積内の差が張る空間は Dᵢ の直積になる。一つの座標だけを変えた2点を引けるためである。
- 直積では基準点の組を一つだけ追加できる。個別には基準点が必要な集合が k 個あれば、失う次元は **max(0, k − 1)** となる。

[一致の必要十分条件](../../lean/LeanExtract/DiscoveryPilot.lean#L163)は各空間の次元を制限しない。[次元損失の等式](../../lean/LeanExtract/DiscoveryPilot.lean#L318)は各空間が有限次元の場合に証明した。後者は一致の判定式から今回別途立てた仮説で、探索器が自動生成した式ではない。どちらも Lean 4.27.0 で検査した。数学的な新規性は未判定。

## 実験

3元体の平面で大きさ1〜3の部分集合129個を用意し、順序付きの2集合の組16,641件を探索に使った。正解は直積のベクトル列を有限体上で掃き出して計算した。小さな2元体の平面では、全線形結合の直接列挙と比較した。

[記号探索](../../src/autonomous_discovery/counterexample_filter/vector_span.py)は特徴同士の大小・等号を判定し、該当する座標数に上限を置く。元の集合の特徴だけを比較してから、全ての対の和・差の集合の大きさとランクも比較対象に加える。特徴を作る操作、比較演算、探索順は実装時に与えた。探索は最初に全件を通過した候補で終了する。

[モデル比較](../../src/autonomous_discovery/vector_experiment.py)はローカルのOllamaで実行。各モデルにはスカラー版の反例、使用可能な特徴、過去に自分が出した失敗案と反例のみを提示した。温度0、シード42、思考モード無効、各モデル最大5案で1回ずつ実行した。生成した式は固定形式のJSONとして検査し、プログラムとして実行していない。26Bは最初の試行で空の応答が返ったため、思考モードを無効にして再実行した。

| 探索に使わなかった入力 | 件数 | 両辺が異なる件数 | 探索結果の誤判定 |
|---|---:|---:|---:|
| 2元体・2次元・3集合 | 3,375 | 1,188 | 0 |
| 2元体・3次元・2集合 | 65,025 | 3,969 | 0 |
| 5元体・2次元・2集合、各2点以下 | 105,625 | 69,696 | 0 |
| 2元体・2次元・4集合 | 50,625 | 26,568 | 0 |
| 3元体・2次元・3集合、各2点以下 | 91,125 | 72,704 | 0 |
| 合計 | 315,775 | 174,125 | 0 |

最後の2群は次元の予測を始めてから追加した。いずれも指定範囲の空でない部分集合の全列挙で、独立した無作為標本ではない。次元損失の予測も全315,775件で一致した。

| 採用した判定 | 315,775件中の誤判定数 |
|---|---:|
| 前回の条件を直接適用 | 156,380 |
| Gemma 4 26B の第5案 | 88,939 |
| Gemma 4 E4B の第5案 | 131,687 |
| 記号探索のみ | 0 |
| 26Bの提案を優先し、記号探索で補完 | 0 |
| E4Bの提案を優先し、記号探索で補完 | 0 |

モデルの各5案は全て探索用データに反例があった。26Bは同じ案を一度繰り返した。補完方式は既知の反例と矛盾する案を除外し、残りを順に検査した後に記号探索に移る。全探索用データとの照合を開始した候補数は、初期案を含め記号探索単独で8、26B併用で8、E4B併用で9。今回の予算ではモデル併用の優位性は確認できない。候補数や計算量を揃えたモデル性能比較には使えない。

## 再現

リポジトリ直下で実行する。モデルなしでも記号探索と数値検証を再現できる。最後のテストは LeanExtract でビルドした Mathlib キャッシュを使う。未構築なら先に `(cd lean/LeanExtract && lake exe cache get)` を実行する。

```sh
uv run python -m autonomous_discovery.vector_experiment
uv run pytest -q tests/counterexample_filter
uv run pytest -q -m integration tests/integration/test_discovery_pilot.py -k certificates
```

Ollamaが起動し対象モデルが導入済みなら、上の実験に `--model gemma4:26b` または `--model gemma4:e4b` を付ける。実験結果は `data/processed/vector/` に内容別のJSONで保存する。`--replay` は保存した提案だけを読み込み、正誤・反例・評価値を毎回計算し直す。

### 実測した提案のオフライン再生

以下のコマンドは、今回のモデルが返した式を順番どおりに復元する。先頭の固定条件は両モデルに共通の出発点。モデルがローカルにない環境でも実行できる。

```sh
mkdir -p data/processed/vector
cat > data/processed/vector/proposals-26b.json <<'JSON'
{"model":{"name":"gemma4:26b","trace":[
{"rule": {"left": "fixed", "limit": 1, "op": "eq", "right": "one"}},
{"rule": {"left": "rank", "limit": 0, "op": "lt", "right": "size"}},
{"rule": {"left": "rank", "limit": 1, "op": "eq", "right": "size"}},
{"rule": {"left": "difference_rank", "limit": 1, "op": "eq", "right": "difference_size"}},
{"rule": {"left": "rank", "limit": 1, "op": "eq", "right": "size"}},
{"rule": {"left": "rank", "limit": 0, "op": "eq", "right": "size"}}
]}}
JSON
uv run python -m autonomous_discovery.vector_experiment --replay data/processed/vector/proposals-26b.json
cat > data/processed/vector/proposals-e4b.json <<'JSON'
{"model":{"name":"gemma4:e4b","trace":[
{"rule": {"left": "fixed", "limit": 1, "op": "eq", "right": "one"}},
{"rule": {"left": "sum_size", "limit": 1, "op": "eq", "right": "sum_size"}},
{"rule": {"left": "rank", "limit": 1, "op": "eq", "right": "rank"}},
{"rule": {"left": "nonzero", "limit": 1, "op": "eq", "right": "one"}},
{"rule": {"left": "sum_rank", "limit": 1, "op": "eq", "right": "sum_rank"}},
{"rule": {"left": "sum_rank", "limit": 1, "op": "eq", "right": "rank"}}
]}}
JSON
uv run python -m autonomous_discovery.vector_experiment --replay data/processed/vector/proposals-e4b.json
```
