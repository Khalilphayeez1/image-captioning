import re
import os
import pickle
import numpy as np
from tqdm import tqdm
from collections import Counter

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from nltk.translate.bleu_score import corpus_bleu


# CONFIG
image_folder = "Flickr8k_Dataset"
train_file = "Flickr8k_text/Flickr_8k.trainImages.txt"
test_file = "Flickr8k_text/Flickr_8k.testImages.txt"
caption_file = "Flickr8k_text/Flickr8k.token.txt"

FEATURES_PATH = "features.pkl"
EMBED_DIM = 100

# LOAD SPLITS

def load_split(file):
    with open(file, "r") as f:
        return set(line.strip().split()[0] for line in f)

train_images = load_split(train_file)
test_images = load_split(test_file)


# LOAD CAPTIONS

image_captions = {}

with open(caption_file, "r") as f:
    for line in f:
        img, caption = line.strip().split("\t")
        img = img.split("#")[0]

        if img in train_images:
            image_captions.setdefault(img, []).append(caption)


# CLEAN TEXT

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

for img in image_captions:
    image_captions[img] = [
        "<start> " + clean_text(c) + " <end>"
        for c in image_captions[img]
    ]


# VOCAB (SAFE)

all_caps = [c for caps in image_captions.values() for c in caps]
special_tokens = ["<pad>", "<unk>", "<start>", "<end>"]

word_counts = Counter()
for c in all_caps:
    word_counts.update(c.split())

vocab = [w for w, cnt in word_counts.items() if cnt >= 5]

word2idx = {}
idx2word = {}

idx = 0

# add special tokens FIRST (fixed order)

for token in special_tokens:
    word2idx[token] = idx
    idx += 1

# add normal vocab
for w in vocab:
    if w not in word2idx:
        word2idx[w] = idx
        idx += 1

idx2word = {v: k for k, v in word2idx.items()}

vocab_size = len(word2idx)

print("MAX INDEX:", max(word2idx.values()))
print("VOCAB SIZE:", vocab_size)


# MAX LENGTH

max_length = max(len(c.split()) for c in all_caps)


# CNN FEATURE EXTRACTOR

base_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
feature_model = Model(inputs=base_model.input, outputs=base_model.output)

def extract_features(img_path):
    img = load_img(img_path, target_size=(224, 224))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return feature_model.predict(img, verbose=0)[0]


# FEATURES CACHE

if os.path.exists(FEATURES_PATH):
    features = pickle.load(open(FEATURES_PATH, "rb"))
else:
    features = {}

    for img in tqdm(image_captions.keys()):
        path = os.path.join(image_folder, img)
        if not os.path.exists(path):
            continue
        try:
            features[img] = extract_features(path)
        except:
            continue

    pickle.dump(features, open(FEATURES_PATH, "wb"))

image_captions = {i: c for i, c in image_captions.items() if i in features}


# GENERATOR (PURE PYTHON)

def data_generator(captions, features, batch_size=32):
    X1, X2, y = [], [], []

    while True:
        for img, caps in captions.items():
            for cap in caps:

                seq = [word2idx.get(w, word2idx["<unk>"]) for w in cap.split()]

                for i in range(1, len(seq)):
                    X1.append(features[img])
                    X2.append(seq[:i])
                    y.append(seq[i])

                    if len(X1) == batch_size:

                        X1_arr = np.array(X1, dtype=np.float32)
                        X2_pad = pad_sequences(X2, maxlen=max_length, padding="post")
                        X2_arr = np.array(X2_pad, dtype=np.int32)
                        y_arr = to_categorical(y, num_classes=vocab_size)

                        yield (X1_arr, X2_arr), y_arr

                        X1, X2, y = [], [], []

steps = max(1, sum(len(c) for c in image_captions.values()) // 32)


# MODEL

inputs1 = Input(shape=(1280,))
fe1 = Dropout(0.5)(inputs1)
fe2 = Dense(256, activation="relu")(fe1)

inputs2 = Input(shape=(max_length,))
se1 = Embedding(vocab_size, EMBED_DIM, mask_zero=True)(inputs2)
se2 = Dropout(0.5)(se1)
se3 = LSTM(256)(se2)

decoder = add([fe2, se3])
decoder = Dense(256, activation="relu")(decoder)
outputs = Dense(vocab_size, activation="softmax")(decoder)

model = Model([inputs1, inputs2], outputs)
model.compile(loss="categorical_crossentropy", optimizer="adam")


# TF DATASET WRAPPER (FIX)

dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(image_captions, features, 32),
    output_signature=(
        (
            tf.TensorSpec(shape=(None, 1280), dtype=tf.float32),
            tf.TensorSpec(shape=(None, max_length), dtype=tf.int32)
        ),
        tf.TensorSpec(shape=(None, vocab_size), dtype=tf.float32)
    )
)


# TRAIN

model.fit(dataset, epochs=10, steps_per_epoch=steps)

model.save("caption_model.h5")


# CAPTION GENERATION

def generate_caption(img_path):
    img = extract_features(img_path).reshape(1, 1280)

    text = "<start>"

    for _ in range(max_length):

        seq = [word2idx.get(w, word2idx["<unk>"]) for w in text.split()]
        seq = pad_sequences([seq], maxlen=max_length, padding="post")

        pred = model.predict([img, seq], verbose=0)
        pred = np.argmax(pred)

        word = idx2word.get(pred)

        if word is None or word == "<end>":
            break

        text += " " + word

    return text.replace("<start>", "").strip()


# EVALUATION

actual, predicted = [], []

for img in list(image_captions.keys())[:100]:
    caps = [c.split() for c in image_captions[img]]
    pred = generate_caption(os.path.join(image_folder, img)).split()

    actual.append(caps)
    predicted.append(pred)

print("BLEU-1:", corpus_bleu(actual, predicted))
print("BLEU-2:", corpus_bleu(actual, predicted))
print("BLEU-3:", corpus_bleu(actual, predicted))
print("BLEU-4:", corpus_bleu(actual, predicted))


# TEST

test_img = list(test_images)[0]
test_path = os.path.join(image_folder, test_img)

print("Generated Caption:")
print(generate_caption(test_path))