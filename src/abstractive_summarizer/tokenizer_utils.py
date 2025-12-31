import sentencepiece as spm

class LegalTokenizer:
    def __init__(self, model_path="tokenizer/sentencepiece/legal_bpe.model"):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)

    def encode(self, text):
        """Converts text to list of token IDs"""
        return self.sp.encode(text, out_type=int)

    def decode(self, ids):
        """Converts list of token IDs back to text"""
        return self.sp.decode(ids)

    def encode_as_pieces(self, text):
        """Returns token pieces (strings)"""
        return self.sp.encode(text, out_type=str)
