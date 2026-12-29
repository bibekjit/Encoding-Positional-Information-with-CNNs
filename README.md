# Encoding Positional Information with CNNs

## Proposed Method Idea

Encoding positional information with local relative context of overlapping n-grams created with 1d CNN. 

## How It Works

* **Pre-Attention Conv1D Layer:** A `Conv1d` layer with kernel size $k = 2$ and stride $s = 1$
* **No Explicit Positional Embeddings:** All standard sinusoidal, learned, or rotary positional vectors are removed from the Transformer encoder.
* **Setup & Architecture:** Evaluated inside a **5.3M-parameter Transformer encoder** using a custom **20k-vocab BPE tokenizer**, trained from scratch and compared directly against **Std PE** (Sinusoidal) and **RoPE** baselines.

## Results

| Dataset | Architecture | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Custom Tweet** | Std PE | 0.5895 | 0.5898 | 0.5895 | 0.5893 |
| | RoPE | 0.6105 | **0.7236** | 0.6105 | **0.6415** |
| | CNN | **0.6158** | 0.6305 | **0.6158** | 0.6182 |
| **IMDB Movie Reviews** | Std PE | 0.8101 | 0.8178 | 0.8054 | 0.8115 |
| | RoPE | 0.8252 | 0.8341 | 0.8196 | 0.8268 |
| | CNN | **0.8330** | **0.8405** | **0.8280** | **0.8342** |
| **News20** | Std PE | 0.4900 | 0.5072 | 0.4900 | 0.4965 |
| | RoPE | **0.5398** | **0.5536** | **0.5398** | **0.5444** |
| | CNN | 0.5039 | 0.5114 | 0.5039 | 0.5044 |
| **SST2** | Std PE | 0.7901 | 0.8018 | 0.7894 | 0.7955 |
| | RoPE | **0.8062** | **0.8176** | **0.8049** | **0.8112** |
| | CNN | 0.7810 | 0.7658 | 0.7963 | 0.7807 |
| **Trec50** | Std PE | **0.7640** | **0.8288** | **0.7640** | **0.7844** |
| | RoPE | 0.7620 | 0.8218 | 0.7620 | 0.7805 |
| | CNN | 0.7580 | 0.8218 | 0.7580 | 0.7779 |
| **YELP Reviews** | Std PE | 0.5417 | 0.5416 | 0.5417 | 0.5413 |
| | RoPE | 0.5598 | **0.5606** | 0.5598 | **0.5599** |
| | CNN | **0.5599** | 0.5606 | **0.5599** | 0.5581 |
| **Disaster Tweet** | Std PE | **0.7680** | 0.5616 | **0.8302** | 0.6700 |
| | RoPE | 0.7662 | 0.5856 | 0.8037 | 0.6775 |
| | CNN | 0.7609 | **0.6159** | 0.7682 | **0.6837** |

## Ablation Study: Length Extrapolation

Length extrapolation capability was evaluated on three of the seven datasets (**IMDB Reviews**, **News20**, and **Yelp Reviews**). Models were trained and evaluated with a maximum sequence length of `max_len = 64`, then evaluated at increased sequence lengths of `128`, `256`, and `512`.
Metric used : f1 score

| Dataset | Architecture | `max_len = 64` | `max_len = 128` | `max_len = 256` | `max_len = 512` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **IMDB Reviews** | Std PE | 0.72 | 0.61 | 0.52 | 0.51 |
| | RoPE | 0.73 | 0.77 | 0.81 | 0.82 |
| | CNN | 0.73 | **0.78** | 0.81 | **0.83** |
| **News20** | Std PE | 0.42 | 0.40 | 0.40 | 0.38 |
| | RoPE | **0.45** | **0.50** | **0.53** | **0.54** |
| | CNN | 0.42 | 0.47 | 0.50 | 0.50 |
| **Yelp Reviews** | Std PE | 0.47 | 0.48 | 0.42 | 0.42 |
| | RoPE | 0.48 | 0.52 | 0.54 | 0.54 |
| | CNN | **0.49** | **0.53** | **0.56** | **0.56** |

