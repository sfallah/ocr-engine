// Tokenizer of the DeepSeek-OCR family: byte-level BPE behind the "deepseek-v3" pre-tokenizer, read from GGUF metadata.
// Ids and decoded text agree with the HF tokenizer of the release (transformers 4.46.3, tokenizers 0.20.3).
// One thing the GGUF cannot say: it types all 830 added tokens control, while HF marks 14 of them (fim, tool and the
// fullwidth-bar User / Assistant tokens) as not special, so HF still splits them with split_special_tokens and keeps
// them with skip_special_tokens. Here they go with the other control tokens.
// User-defined tokens (type 4: the <PAGE> <BLOCK> <FORK> <CHILD> of Unlimited-OCR-2) are HF added tokens that are not
// special: encode cuts them out of the text also without parse_special, decode keeps them also without render_special.
#pragma once

#include "gguf.h"

namespace eng {

class tokenizer {
public:
    tokenizer() = default;
    tokenizer(const tokenizer &) = delete;
    tokenizer & operator=(const tokenizer &) = delete;

    bool load(const gguf_file & f, std::string & err);

    // HF encode(text, add_special_tokens = add_bos). With parse_special the control tokens written out in the text
    // (<image>, <|grounding|>, ...) become their ids, as HF does by default; without it they are plain text
    // (split_special_tokens), and only user-defined tokens become ids. Bytes that are not UTF-8 are read as U+FFFD.
    std::vector<int32_t> encode(std::string_view text, bool add_bos, bool parse_special) const;

    // HF decode(ids), which keeps control tokens as the release does; render_special = false is skip_special_tokens.
    // As in HF, bytes that do not form UTF-8 come out as U+FFFD, and ids HF has no token for (the GGUF's unused
    // padding entries, anything out of range) give nothing.
    std::string decode(const int32_t * ids, size_t n, bool render_special = true) const;

    int32_t n_vocab() const { return (int32_t) type_.size(); }
    int32_t bos() const { return bos_; }
    int32_t eos() const { return eos_; }
    int32_t pad() const { return pad_; }   // -1 if the model has none

    // the text of a token is the bytes it stands for ("\n"), not its GGUF spelling (U+010A)
    int32_t          token_id(std::string_view text) const;   // -1 if no token has this text
    std::string_view token_text(int32_t id) const;

private:
    struct merge { int32_t rank, id; };

    int32_t control_at(std::string_view s, bool users_only) const;
    void    encode_plain(std::string_view text, std::vector<int32_t> & out) const;
    void    bpe(std::string_view word, std::vector<int32_t> & out) const;

    std::string           text_;   // the token texts back to back
    std::vector<uint32_t> offs_;   // n_vocab + 1 offsets into text_
    std::vector<uint8_t>  type_;
    std::unordered_map<std::string_view, int32_t> ids_, control_;   // views into text_
    std::vector<size_t>   control_lens_;                            // distinct lengths, longest first
    bool                  control_lead_[256] = {};                  // bytes a control or user-defined token starts with
    bool                  user_lead_[256] = {};                     // bytes a user-defined token starts with
    std::unordered_map<uint64_t, merge> merges_;                    // key: left id << 32 | right id
    int32_t byte_id_[256];
    int32_t bos_ = -1, eos_ = -1, pad_ = -1;
};

} // namespace eng
