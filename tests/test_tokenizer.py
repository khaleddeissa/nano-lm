from nano_lm.tokenizer import special_tokens as st


def test_special_token_ids_are_stable(tok):
    for i, t in enumerate(st.SPECIAL_TOKENS):
        assert tok.tk.token_to_id(t) == i
    assert tok.im_end_id == 3 and tok.think_end_id == 5


def test_roundtrip_unicode(tok):
    s = "Hello café 你好 🙂\n\nDigits: 1234"
    assert tok.decode(tok.encode(s)) == s


def test_digits_are_split_individually(tok):
    ids = tok.encode("1234")
    assert len(ids) == 4


def test_special_tokens_parse_from_text(tok):
    ids = tok.encode("<|im_start|>user\nhi<|im_end|>")
    assert ids[0] == tok.im_start_id and ids[-1] == tok.im_end_id


def test_stream_decoder_never_emits_half_characters(tok):
    s = "你好 🙂 ok"
    sd, out = tok.stream_decoder(), ""
    for i in tok.encode(s):
        piece = sd.push(i)
        assert "\ufffd" not in piece
        out += piece
    out += sd.flush()
    assert out == s


def test_save_load_same_fingerprint(tok, tmp_path):
    from nano_lm.tokenizer import NanoTokenizer
    tok.save(tmp_path / "t.json")
    assert NanoTokenizer.load(tmp_path / "t.json").fingerprint == tok.fingerprint
