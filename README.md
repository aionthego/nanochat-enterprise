# nanochat-enterprise
Andrej Karpathy created the repo nanochat. Here, our objective is to build nanochat for enterprises.

## File structure

```
.
├── LICENSE
├── README.md
├── copilot
├── user-interface
├── inference
├── model
│   ├── pretraining                 # empty
│   ├── midtraining                 # empty
│   ├── finetuning                  # empty
│   ├── reinforcement-learning      # empty
│   

```

## Data Setup

The project primarily uses the [FineWeb-Edu 100B dataset](https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle) for training. The data setup process involves downloading dataset shards in Parquet format using the `dataset.py` script, which supports parallel downloads and automatic retry logic. These shards are stored locally in the `base_data` directory and are accessed via an efficient batched iterator that streams text data for training, reserving the final shard for validation purposes.

## Tokenizing

Tokenization is handled by a custom Rust-based Byte Pair Encoding (BPE) tokenizer, designed to mimic the GPT-4 tokenizer. The `tok_train.py` script trains this tokenizer on the downloaded dataset, allowing configuration of parameters such as vocabulary size (default 32,768) and maximum document length. The trained tokenizer model and vocabulary are saved to disk, along with a byte-mapping file that facilitates bits-per-byte evaluation metrics.

## Token Eval

The tokenization quality is assessed using the `tok_eval.py` script, which compares the custom tokenizer's compression performance against industry standards like GPT-2 and GPT-4. This evaluation runs on a diverse set of text samples—including news, multi-lingual text (e.g., Korean), code, mathematics, and scientific articles—as well as actual training and validation slices. The script reports the compression ratio (bytes per token) and highlights relative improvements or regressions, ensuring the tokenizer is efficient across various domains.

## Contributing


## Acknowledgements


## Cite

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that $100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## License

MIT

