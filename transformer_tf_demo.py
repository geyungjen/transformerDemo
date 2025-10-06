#Minimal Transformer model implemented in TensorFlow
#George Jen 
#2025-10-05
#version 1.0


import tensorflow as tf
import numpy as np
import os

def set_seed(seed: int):
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

# -----------------------
# Simple tokenizer (demo)
# -----------------------
class SimpleTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.word_to_id = {word: i for i, word in enumerate(vocab)}
        self.id_to_word = {i: word for i, word in enumerate(vocab)}
        self.pad_id = self.word_to_id['<PAD>']
        self.unk_id = self.word_to_id['<UNK>']

    def tokenize(self, text):
        tokens = [self.word_to_id.get(word, self.unk_id) for word in text.split()]
        return tf.constant(tokens, dtype=tf.int64)

    def detokenize(self, tokens):
        words = [self.id_to_word.get(int(t), '<UNK>') for t in tokens]
        return ' '.join(words)

# -----------------------
# Positional encoding
# -----------------------
def get_angles(pos, i, d_model):
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    return pos * angle_rates

def positional_encoding(position, d_model):
    angle_rads = get_angles(np.arange(position)[:, np.newaxis],
                            np.arange(d_model)[np.newaxis, :],
                            d_model)
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])  # even indices
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])  # odd indices
    pos_encoding = angle_rads[np.newaxis, ...]
    return tf.cast(pos_encoding, dtype=tf.float32)

# -----------------------
# Masks
# -----------------------
def create_look_ahead_mask(seq_len):
    mask = 1 - tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)
    return mask[tf.newaxis, tf.newaxis, :, :]

def create_padding_mask(seq):
    mask = tf.cast(tf.math.equal(seq, 0), tf.float32)
    return mask[:, tf.newaxis, tf.newaxis, :]

# -----------------------
# Scaled dot-product attention
# -----------------------
def scaled_dot_product_attention(q, k, v, mask):
    matmul_qk = tf.matmul(q, k, transpose_b=True)
    dk = tf.cast(tf.shape(k)[-1], tf.float32)
    scaled_logits = matmul_qk / tf.math.sqrt(dk)
    if mask is not None:
        scaled_logits += (mask * -1e9)
    attention_weights = tf.nn.softmax(scaled_logits, axis=-1)
    output = tf.matmul(attention_weights, v)
    return output, attention_weights

# -----------------------
# Transformer layers
# -----------------------
class MultiHeadAttention(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_model = d_model
        self.depth = d_model // num_heads
        self.wq = tf.keras.layers.Dense(d_model)
        self.wk = tf.keras.layers.Dense(d_model)
        self.wv = tf.keras.layers.Dense(d_model)
        self.dense = tf.keras.layers.Dense(d_model)
        self.supports_masking = True

    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, q, k, v, mask):
        batch_size = tf.shape(q)[0]
        q = self.wq(q); k = self.wk(k); v = self.wv(v)
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        scaled_attention, _ = scaled_dot_product_attention(q, k, v, mask)  # [B,H,T_q,D]
        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])  # [B,T_q,H,D]
        concat_attention = tf.reshape(scaled_attention, (batch_size, -1, self.d_model))  # [B,T_q,d_model]
        return self.dense(concat_attention)

def point_wise_feed_forward_network(d_model, dff):
    return tf.keras.Sequential([
        tf.keras.layers.Dense(dff, activation='relu'),
        tf.keras.layers.Dense(d_model)
    ])

class EncoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, rate=0.1):
        super().__init__()
        self.supports_masking = True
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = point_wise_feed_forward_network(d_model, dff)
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(rate)
        self.dropout2 = tf.keras.layers.Dropout(rate)

    def call(self, x, training=False, mask=None):
        attn_output = self.mha(x, x, x, mask)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        return out2

class DecoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, rate=0.1):
        super().__init__()
        self.supports_masking = True
        self.mha1 = MultiHeadAttention(d_model, num_heads)  # masked self-attn
        self.mha2 = MultiHeadAttention(d_model, num_heads)  # cross-attn
        self.ffn = point_wise_feed_forward_network(d_model, dff)
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(rate)
        self.dropout2 = tf.keras.layers.Dropout(rate)
        self.dropout3 = tf.keras.layers.Dropout(rate)

    def call(self, x, enc_output, training=False, look_ahead_mask=None, enc_padding_mask=None):
        attn1 = self.mha1(x, x, x, look_ahead_mask)
        attn1 = self.dropout1(attn1, training=training)
        out1 = self.layernorm1(x + attn1)
        attn2 = self.mha2(out1, enc_output, enc_output, enc_padding_mask)
        attn2 = self.dropout2(attn2, training=training)
        out2 = self.layernorm2(out1 + attn2)
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)
        out3 = self.layernorm3(out2 + ffn_output)
        return out3

class Encoder(tf.keras.layers.Layer):
    def __init__(self, num_layers, d_model, num_heads, dff, input_vocab_size, max_pos, rate=0.1):
        super().__init__()
        self.supports_masking = True
        self.d_model = d_model
        self.num_layers = num_layers
        self.embedding = tf.keras.layers.Embedding(input_vocab_size, d_model)
        self.pos_encoding = positional_encoding(max_pos, d_model)
        self.enc_layers = [EncoderLayer(d_model, num_heads, dff, rate) for _ in range(num_layers)]
        self.dropout = tf.keras.layers.Dropout(rate)

    def call(self, x, training=False, mask=None):
        seq_len = tf.shape(x)[1]
        x = self.embedding(x)  # [B,S,d_model]
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        x += self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.enc_layers[i](x, training=training, mask=mask)
        return x  # [B,S,d_model]

class Decoder(tf.keras.layers.Layer):
    def __init__(self, num_layers, d_model, num_heads, dff, target_vocab_size, max_pos, rate=0.1):
        super().__init__()
        self.supports_masking = True
        self.d_model = d_model
        self.num_layers = num_layers
        self.embedding = tf.keras.layers.Embedding(target_vocab_size, d_model)
        self.pos_encoding = positional_encoding(max_pos, d_model)
        self.dec_layers = [DecoderLayer(d_model, num_heads, dff, rate) for _ in range(num_layers)]
        self.dropout = tf.keras.layers.Dropout(rate)

    def call(self, x, enc_output, training=False, look_ahead_mask=None, enc_padding_mask=None):
        seq_len = tf.shape(x)[1]
        x = self.embedding(x)  # [B,T,d_model]
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        x += self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.dec_layers[i](x, enc_output,
                                   training=training,
                                   look_ahead_mask=look_ahead_mask,
                                   enc_padding_mask=enc_padding_mask)
        return x  # [B,T,d_model]

class Transformer(tf.keras.Model):
    def __init__(self, num_layers, d_model, num_heads, dff,
                 input_vocab_size, target_vocab_size, max_pos, rate=0.1):
        super().__init__()
        self.encoder = Encoder(num_layers, d_model, num_heads, dff, input_vocab_size, max_pos, rate)
        self.decoder = Decoder(num_layers, d_model, num_heads, dff, target_vocab_size, max_pos, rate)
        self.final_layer = tf.keras.layers.Dense(target_vocab_size)

    def call(self, inp, tar, training=False, enc_padding_mask=None, look_ahead_mask=None, dec_padding_mask=None):
        enc_output = self.encoder(inp, training=training, mask=enc_padding_mask)  # [B,S,dm]
        dec_output = self.decoder(tar, enc_output,
                                  training=training,
                                  look_ahead_mask=look_ahead_mask,
                                  enc_padding_mask=dec_padding_mask)            # [B,T,dm]
        return self.final_layer(dec_output)                                       # [B,T,V]

# -----------------------
# Tiny training loop + greedy decode
# -----------------------
def build_toy_batch(tokenizer, inp_text="hello world", tgt_text="this is a test", S=8):
    inp = tokenizer.tokenize(inp_text)
    inp = tf.pad(inp, [[0, S - tf.shape(inp)[0]]])  # [S]
    inp = inp[tf.newaxis, :]  # [1,S]
    start_tok = tokenizer.tokenize("<START>")
    end_tok = tokenizer.tokenize("<END>")
    tgt_core = tokenizer.tokenize(tgt_text)
    tgt_seq = tf.concat([start_tok, tgt_core, end_tok], axis=0)   # [T+2]
    tar_inp = tgt_seq[:-1][tf.newaxis, :]  # [1,T]
    tar_real = tgt_seq[1:][tf.newaxis, :]  # [1,T]
    return inp, tar_inp, tar_real

@tf.function
def train_step(transformer, inp, tar_inp, tar_real,
               enc_padding_mask, combined_mask, dec_padding_mask,
               optimizer, loss_fn):
    with tf.GradientTape() as tape:
        logits = transformer(inp, tar_inp,
                             training=True,
                             enc_padding_mask=enc_padding_mask,
                             look_ahead_mask=combined_mask,
                             dec_padding_mask=dec_padding_mask)  # [B,T,V]
        loss = loss_fn(tar_real, logits)
    grads = tape.gradient(loss, transformer.trainable_variables)
    optimizer.apply_gradients(zip(grads, transformer.trainable_variables))
    return loss

def greedy_decode(transformer, tokenizer, inp_text, S=8, max_len=16):
    inp = tokenizer.tokenize(inp_text)
    inp = tf.pad(inp, [[0, S - tf.shape(inp)[0]]])[tf.newaxis, :]
    out = [tokenizer.word_to_id['<START>']]
    for _ in range(max_len):
        tar_inp = tf.constant(out, dtype=tf.int64)[tf.newaxis, :]
        enc_padding_mask = create_padding_mask(inp)
        dec_padding_mask = create_padding_mask(inp)
        look_ahead_mask = create_look_ahead_mask(tf.shape(tar_inp)[1])
        dec_target_padding_mask = create_padding_mask(tar_inp)
        combined_mask = tf.maximum(dec_target_padding_mask, look_ahead_mask)
        logits = transformer(inp, tar_inp,
                             training=False,
                             enc_padding_mask=enc_padding_mask,
                             look_ahead_mask=combined_mask,
                             dec_padding_mask=dec_padding_mask)
        next_id = int(tf.argmax(logits[0, -1]).numpy())
        if next_id == tokenizer.word_to_id['<END>']:
            break
        out.append(next_id)
    return tokenizer.detokenize(out[1:])  # drop <START>

# -----------------------
# Demo main()
# -----------------------
def main(epochs=200, lr=1e-3, pad_len=8, decode_len=16,
         inp_text="hello world", tgt_text="this is a test",
         d_model=128, dff=512, num_heads=8, num_layers=2, max_pos=512, seed=42,
         load_path="", save_path="toy_transformer.h5"):
    set_seed(seed)

    # Demo vocabulary
    vocab = ['<PAD>', '<START>', '<END>', '<UNK>', 'hello', 'world', 'this', 'is', 'a', 'test', 'sentence']
    tokenizer = SimpleTokenizer(vocab)
    input_vocab_size = len(vocab)
    target_vocab_size = len(vocab)

    # Model
    transformer = Transformer(num_layers, d_model, num_heads, dff,
                              input_vocab_size, target_vocab_size, max_pos)

    # Optimizer & loss
    optimizer = tf.keras.optimizers.Adam(lr)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    # Build batch according to CLI texts/pad
    inp, tar_inp, tar_real = build_toy_batch(tokenizer, inp_text, tgt_text, pad_len)

    # Helper to make masks
    def make_masks(inp_tok, tar_inp_tok):
        enc_padding_mask = create_padding_mask(inp_tok)
        dec_padding_mask = create_padding_mask(inp_tok)
        look_ahead_mask = create_look_ahead_mask(tf.shape(tar_inp_tok)[1])
        dec_target_padding_mask = create_padding_mask(tar_inp_tok)
        combined_mask = tf.maximum(dec_target_padding_mask, look_ahead_mask)
        return enc_padding_mask, combined_mask, dec_padding_mask

    # --- Build the model once (creates variables) so we can load weights safely ---
    enc_padding_mask, combined_mask, dec_padding_mask = make_masks(inp, tar_inp)
    _ = transformer(inp, tar_inp, training=False,
                    enc_padding_mask=enc_padding_mask,
                    look_ahead_mask=combined_mask,
                    dec_padding_mask=dec_padding_mask)

    # --- Load weights if requested (or auto-try default on epochs=0) ---
    path_to_try = None
    if load_path:
        path_to_try = load_path
    elif epochs == 0 and save_path and os.path.exists(save_path):
        path_to_try = save_path

    if path_to_try and os.path.exists(path_to_try):
        try:
            transformer.load_weights(path_to_try)
            print(f"[Info] Loaded weights from: {path_to_try}")
        except Exception as e:
            print(f"[Warn] Failed to load weights from '{path_to_try}': {e}")

    # ---------------- Training (optional) ----------------
    if epochs > 0:
        print(f"Training ({epochs} epochs) on: '{inp_text}' -> '{tgt_text}'")
        for epoch in range(1, epochs + 1):
            enc_padding_mask, combined_mask, dec_padding_mask = make_masks(inp, tar_inp)
            loss = train_step(transformer, inp, tar_inp, tar_real,
                              enc_padding_mask, combined_mask, dec_padding_mask,
                              optimizer, loss_fn)
            if epoch == 1 or epoch % 20 == 0:
                tf.print("Epoch", epoch, "loss", loss)

        # --- Save weights after training ---
        if save_path:
            try:
                transformer.save_weights(save_path)
                print(f"[Info] Saved weights to: {save_path}")
            except Exception as e:
                print(f"[Warn] Failed to save weights to '{save_path}': {e}")
    else:
        print("Skipping training (epochs=0). Running a forward pass only.")

    # ---------------- Inference: greedy decode ----------------
    decoded = greedy_decode(transformer, tokenizer, inp_text, S=pad_len, max_len=decode_len)
    print("\nGreedy decode:", decoded)

    # ---------------- Debug: one forward pass & first-step logits ----------------
    enc_padding_mask, combined_mask, dec_padding_mask = make_masks(inp, tar_inp)
    predictions = transformer(inp, tar_inp, training=False,
                              enc_padding_mask=enc_padding_mask,
                              look_ahead_mask=combined_mask,
                              dec_padding_mask=dec_padding_mask)
    print("\nShape of the predictions:", predictions.shape)
    first_step_logits = predictions[0, 0]
    predicted_token_id = int(tf.argmax(first_step_logits).numpy())
    predicted_token_word = tokenizer.id_to_word.get(predicted_token_id, '<UNK>')
    print(f"First-step predicted token id={predicted_token_id}, word='{predicted_token_word}'")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Tiny TF Transformer demo with optional training and save/load.")
    p.add_argument("--epochs", type=int, default=200, help="Number of training epochs (0 = no training).")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    p.add_argument("--pad-len", type=int, default=8, help="Input padding length.")
    p.add_argument("--decode-len", type=int, default=16, help="Max decode steps for greedy generation.")
    p.add_argument("--inp", type=str, default="hello world", help="Input text (source).")
    p.add_argument("--tgt", type=str, default="this is a test", help="Target text (reference).")

    # Model size knobs (keep defaults small for demo)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--dff", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--max-pos", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)

    # Save/Load
    p.add_argument("--save-path", type=str, default="toy_transformer_weights.h5", help="Where to save weights after training.")
    p.add_argument("--load-path", type=str, default="", help="Optional path to load weights before running.")

    args = p.parse_args()
    main(epochs=args.epochs,
         lr=args.lr,
         pad_len=args.pad_len,
         decode_len=args.decode_len,
         inp_text=args.inp,
         tgt_text=args.tgt,
         d_model=args.d_model,
         dff=args.dff,
         num_heads=args.heads,
         num_layers=args.layers,
         max_pos=args.max_pos,
         seed=args.seed,
         load_path=args.load_path,
         save_path=args.save_path)

