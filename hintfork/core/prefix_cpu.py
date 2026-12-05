import codecs
import json


def byte_alphabet_inverse():
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = visible[:]
    missing = 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            chars.append(256 + missing)
            missing += 1
    return {chr(char): byte for byte, char in zip(visible, chars)}


class ByteLevelDecoder:

    def __init__(self, tokenizer):
        self.backend = tokenizer.backend_tokenizer
        specification = json.loads(self.backend.to_str())
        if specification.get("decoder", {}).get("type") != "ByteLevel":
            raise ValueError("Incremental decoding requires the ByteLevel decoder.")
        self.special = {t["id"] for t in specification.get("added_tokens", []) if t["special"]}
        self.inverse = byte_alphabet_inverse()
        self.cache = {}

    def token_bytes(self, token):
        token = int(token)
        if token not in self.cache:
            piece = None if token in self.special else self.backend.id_to_token(token)
            self.cache[token] = (
                b""
                if piece is None
                else b"".join(
                    (
                        bytes([self.inverse[c]]) if c in self.inverse else c.encode("utf-8")
                        for c in piece
                    )
                )
            )
        return self.cache[token]

    def stream(self):
        return PrefixText(self)


class PrefixText:

    def __init__(self, owner):
        self.owner = owner
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.text = ""
        self.ids = []

    def __call__(self, ids):
        if len(ids) < len(self.ids) or list(ids[: len(self.ids)]) != self.ids:
            raise ValueError("Incremental decoding requires a growing original prefix.")
        for token in ids[len(self.ids) :]:
            self.text += self.decoder.decode(self.owner.token_bytes(token), final=False)
            self.ids.append(int(token))
        pending, _ = self.decoder.getstate()
        return self.text + pending.decode("utf-8", errors="replace")
