import json
import re

def encode_cached(text, merges):
    chunks = re.findall(r"\S+ ?|\s+", text)
    cache = {}
    ids = []
    for chunk in chunks:
        if chunk not in cache:
            cache[chunk] = encode(chunk, merges)
        ids.extend(cache[chunk])
    return ids

def save_merges(merges, path):
    data = {f"{a},{b}": new_id for (a, b), new_id in merges.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)

ids = [97, 97, 97, 98, 100, 97, 97, 97, 98, 97, 99]


def get_stats(ids):
    stats = {}
    for pair in zip(ids, ids[1:]):
        stats[pair] = stats.get(pair, 0) + 1
    return stats


def merge(ids, pair, new_id):
    merged = []
    i = 0

    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1

    return merged


def train(text, vocab_size):
    ids = list(text.encode("utf-8"))
    merges = {}

    for i in range(max(0, vocab_size - 256)):
        stats = get_stats(ids)
        if not stats:
            break

        pair = max(stats, key=stats.get)
        new_id = 256 + i
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
        if i % 32 == 0:
            print(f"merge {i}/{vocab_size - 256}, ids restantes: {len(ids)}")

    return merges

def build_vocab(merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]
    return vocab


def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return ids


def decode(ids, vocab):
    data = b"".join(vocab[i] for i in ids)
    return data.decode("utf-8", errors="replace")

def load_merges(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    merges = {}
    for key, new_id in data.items():
        a, b = key.split(",")
        merges[(int(a), int(b))] = new_id
    return merges



text = """Pippin woke to the sound of voices. Another day of hiding and a 
night of journey had fleeted by. It was twilight: the cold dawn was 
at hand again, and chill grey mists were about them. Shadowfax stood 
steaming with sweat, but he held his neck proudly and showed no 
sign of weariness. Many tall men heavily cloaked stood beside him, 
and behind them in the mist loomed a wall of stone. Partly ruinous 
it seemed, but already before the night was passed the sound of 
hurried labour could be heard: beat of hammers, clink of trowels, 
and the creak of wheels. Torches and flares glowed dully here and 
there in the fog. Gandalf was speaking to the men that barred his 
way, and as he listened Pippin became aware that he himself was 
being discussed. Codebase """

if __name__ == "__main__":
    import time
    from array import array

    with open("../LOTR.txt", encoding="utf-8-sig") as f:
        text = f.read()

    merges = load_merges("merges.json")
    vocab = build_vocab(merges)

    start = time.perf_counter()
    ids = encode_cached(text, merges)
    print("tokens:", len(ids), "em", round(time.perf_counter() - start, 1), "segundos")
    print("roundtrip ok:", decode(ids, vocab) == text)

    split = int(len(ids) * 0.9)
    array("H", ids[:split]).tofile(open("train.bin", "wb"))
    array("H", ids[split:]).tofile(open("val.bin", "wb"))
    print("train:", split, "val:", len(ids) - split)