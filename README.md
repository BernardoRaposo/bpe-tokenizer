# bpe-tokenizer

A byte-level BPE tokenizer written from scratch in plain Python, with no dependencies. It was trained on *The Lord of the Rings*.

Starting from the 256 raw bytes, it learns **256 merges** of the most frequent adjacent pairs, which gives a **512-token vocabulary**. The full book encodes to **1,550,379 tokens**, about 2.06 bytes per token.

This is step one of a three-part project:

```
bpe-tokenizer  →  nanoGPT  →  tokenviewer
 (this repo)      train a GPT     watch it think in the browser
```

## Files

| File | What |
| --- | --- |
| `tokenizer.py` | `train`, `encode`, `decode`, plus save/load for merges |
| `merges.json` | The 256 learned merges (`"a,b": new_id`) |

## Usage

Put `LOTR.txt` (any UTF-8 text works) in the parent folder, then:

```bash
python tokenizer.py
```

This encodes the text with `merges.json` and checks the round trip. It writes `train.bin` and `val.bin` (a 90/10 split, `uint16` token ids), which [nanoGPT](https://github.com/BernardoRaposo/nanoGPT) trains on. To learn new merges, call `train(text, vocab_size)` and `save_merges(...)`.

The training text is not included in this repository.

## References

- [Andrej Karpathy on YouTube](https://www.youtube.com/@AndrejKarpathy): building a tokenizer from scratch
- *The Lord of the Rings*, J.R.R. Tolkien (HarperCollins ebook, 2010): [archive.org](https://archive.org/stream/tolkien-j.-the-lord-of-the-rings-harper-collins-ebooks-2010/Tolkien-J.-The-lord-of-the-rings-HarperCollins-ebooks-2010_djvu.txt)

## License

MIT
