from collections import defaultdict
from typing import Any, Iterable

import regex as re


PRE_TOK_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


str_to_bts_tpl = lambda s, e="utf-8": tuple(map(lambda x: bytes([x]), s.encode(e)))
bts_to_bts_tpl = lambda s, e="utf-8": tuple(map(lambda x: bytes([x]), s))


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes] | None = None,
        merges: list[tuple[bytes, bytes]] | None = None,
        special_tokens: list[str] | None = None,
        encoding: str ="utf-8",
        max_vocab_size: int =300,
    ):
        if special_tokens:
            special_tokens = sorted(special_tokens, key=len, reverse=True)

        self.encoding = encoding
        self.vocab = vocab or {i: bytes([i]) for i in range(256)}
        self.reverse_vocab = {v:k for k, v in self.vocab.items()}
        self.merges = merges or []
        self.special_tokens_raw = special_tokens or []
        self.special_tokens: list[bytes] = [sp.encode(encoding) for sp in special_tokens or []]
        self.max_vocab_size = max_vocab_size

        for sp in self.special_tokens:
            if sp not in self.reverse_vocab:
                self.vocab[len(self.vocab)] = sp
                self.reverse_vocab[sp] = len(self.vocab)

    def find_max_freq_pair(self, pre_tok_counter: dict[bytes, int]) -> tuple[bytes, bytes] | None:
        pairs_counter: [tuple[bytes, bytes], int] = defaultdict(int)

        for pre_tok, count in pre_tok_counter.items():
            n = len(pre_tok)
            for pair in zip(pre_tok, pre_tok[1:]):
                pairs_counter[pair] += count

        if not pairs_counter:
            return None

        return max(pairs_counter.items(), key=lambda p: (p[1], p[0]))[0]

    def merge_max_freq_pair(
        self,
        pre_tok_counter: dict[tuple[bytes,...], int],
        mfp: tuple[bytes, bytes]
    ) -> dict[bytes, int]:
        """
        """
        # print(">>> MERGING", mfp)
        new_pre_tok_counter: dict[tuple[bytes,...], int] = {}

        for pre_tok in pre_tok_counter:
            # print(">>> PRE TOK", pre_tok)
            new_tok = []
            i = 0

            while i < len(pre_tok)-1:
                if pre_tok[i] == mfp[0] and pre_tok[i+1] == mfp[1]:
                    new_tok.append(b""+bytes(mfp[0])+bytes(mfp[1]))
                    i += 2
                else:
                    new_tok.append(bytes(pre_tok[i]))
                    i += 1

            if i < len(pre_tok):
                new_tok.append(pre_tok[-1])

            # if not new_tok:
            #     break

            # print(">>> NEW TOK", new_tok)
            new_pre_tok_counter[tuple(new_tok)] = pre_tok_counter[pre_tok]

        return new_pre_tok_counter

    def pre_tokenize(self, text: str) -> tuple[bytes,bool]:
        SPLIT_PAT = "(" + "|".join(re.escape(k) for k in self.special_tokens_raw) + ")"

        for chunk in re.splititer(SPLIT_PAT, text):
            if not chunk:
                continue

            # print(">>> CHUNK", chunk)

            if chunk in self.special_tokens_raw:
                yield (chunk.encode(self.encoding), True)
                continue

            for item in re.finditer(PRE_TOK_PAT, chunk):
                if not item[0]:
                    continue

                yield (item[0].encode(self.encoding), False)

    def train(self, text: str) -> None:
        pre_tok_counter: [tuple[bytes,...], int] = defaultdict(int)

        for token, is_special in self.pre_tokenize(text):
            if not is_special:
                pre_tok_counter[bts_to_bts_tpl(token)] += 1

        # print(">>> PRE_TOK_COUNTER", pre_tok_counter)
        while len(self.vocab) < self.max_vocab_size:
            mfp = self.find_max_freq_pair(pre_tok_counter)

            if not mfp:
                break

            # print(">>> MAX_FREQ_PAIR", mfp, bytes(mfp[0]), bytes(mfp[1]))
            self.merges.append(mfp)
            new_token = b"".join(map(bytes, mfp))
            new_idx = len(self.vocab)
            self.vocab[new_idx] = new_token
            self.reverse_vocab[new_token] = new_idx

            pre_tok_counter = self.merge_max_freq_pair(pre_tok_counter, mfp)

        print("->-> VOCAB SIZE", len(self.vocab), len(self.reverse_vocab))

    def encode(self, text) -> list[int]:
        ids = []

        for tok, is_special in self.pre_tokenize(text):
            # print(">>> ENCODE::TOKEN", tok, is_special)
            if is_special:
                # print(">>> ENCODE::TOKEN_IS_SPEICIAL", tok, self.reverse_vocab[tok])
                ids.append(self.reverse_vocab[tok])
            else:
                tok = bts_to_bts_tpl(tok)

                parts = []
                for pair in self.merges:
                    # if len(tok) < 2:
                    #     break

                    new_tok = []
                    i = 0
                    while i < len(tok):
                        if i < len(tok) - 1 and tok[i] == pair[0] and tok[i+1] == pair[1]:
                            new_tok.append(tok[i] + tok[i+1])
                            i += 2
                        else:
                            new_tok.append(tok[i])
                            i += 1
                    tok = new_tok

                ids.extend([self.reverse_vocab[t] for t in tok])

        return ids

    def encode_iterable(self, source: Iterable[str]) -> list[int]:
        for part in source:
            for encoded_id in self.encode(part):
                yield encoded_id

    def decode(self, encoded_ids: list[int]) -> str:
        parts = []

        for tid in encoded_ids:
            # print("DEcoding tid", tid, self.vocab[tid])
            parts.append(self.vocab[tid])
        # print(">>> PARTS", b"".join(parts))
        return b"".join(parts).decode(self.encoding, errors="ignore")


if __name__ == "__main__":
    txt = """
Four score and seven years ago our fathers brought forth, on this continent, a new nation, conceived in Liberty, and dedicated to the proposition that all men are created equal.
Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so dedicated, can long endure. We are met on a great battle-field of that war. We have come to dedicate a portion of that field, as a final resting place for those who here gave their lives that that nation might live. It is altogether fitting and proper that we should do this.
But, in a larger sense, we can not dedicate—we can not consecrate—we can not hallow—this ground. The brave men, living and dead, who struggled here, have consecrated it, far above our poor power to add or detract. The world will little note, nor long remember what we say here, but it can never forget what they did here. It is for us the living, rather, to be dedicated here to the unfinished work which they who fought here have thus far so nobly advanced. It is rather for us to be here dedicated to the great task remaining before us—that from these honored dead we take increased devotion to that cause for which they gave the last full measure of devotion—that we here highly resolve that these dead shall not have died in vain—that this nation, under God, shall have a new birth of freedom—and that government of the people, by the people, for the people, shall not perish from the earth.
"""
    txt2 = "Héllò hôw <|endoftext|><|endoftext|> are ü? 🙃<|endoftext|>"
    t = Tokenizer(special_tokens=["<|endoftext|>"])
    t.train(txt)
    ids = t.encode("Now we are engaged in a great civil war")
    print("=== ENCODED IDS", ids)
    print(t.decode(ids))
