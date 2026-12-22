# import os
# from random import sample
# import numpy as np
# import matplotlib.pyplot as plt
# from IPython.display import clear_output
# from torch.utils.data import Dataset, DataLoader
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from tqdm import tqdm
# import datasets
# import string
# from collections import Counter
# import nltk
# from nltk.tokenize import word_tokenize
#
#
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(device)
#
# dataset = datasets.load_dataset("stanfordnlp/imdb")
#
# nltk.download('punkt')
#
# def process_and_tokenize_text(text):
#     processed_text = text.lower().translate(
#         str.maketrans('', '', string.punctuation)
#     )
#     tokens = word_tokenize(processed_text)
#     return tokens
#
# train_data = []
# test_data = []
#
# words = Counter()
#
# for example in tqdm(dataset["train"]):
#     text = example["text"]
#     label = example["label"]
#     text_processed = process_and_tokenize_text(text)
#     train_data.append((text_processed, label))
#
#     for word in text_processed:
#         words[word] += 1
#
#
# for example in tqdm(dataset["test"]):
#     text = example["text"]
#     label = example["label"]
#     text_processed = process_and_tokenize_text(text)
#     test_data.append((text_processed, label))
#
#
# vocab = set(["<unk>", "<bos>", "<eos>", "<pad>"])
#
# counter_threshold = 25
#
# for char, cnt in words.items():
#     if cnt >= counter_threshold:
#         vocab.add(char)
#
#
# word2ind = {token: i for i, token in enumerate(vocab)}
# ind2word = {i: token for token, i in word2ind.items()}
#
#
#
# def collate_dn_width_padding(input_batch, max_len=256):
#     texts = [x[0] for x in input_batch]
#     labels = [x[1] for x in input_batch]
#
#     seq_lens = [len(x) for x in texts]
#
#     max_seq_len = min(max(seq_lens), max_len)
#
#     processed_texts = []
#     for text , label in zip(texts, labels):
#         text = text[:max_seq_len]
#         text = [word2ind[x] if x in vocab else word2ind["<unk>"] for x in text]
#
#         for _ in range(max_seq_len - len(text)):
#             text.append(word2ind["<pad>"])
#
#         processed_texts.append(text)
#
#     processed_texts = torch.LongTensor(processed_texts).to(device)
#     labels = torch.LongTensor(labels).to(device)
#
#     processed_batch = {
#         "input_ids": processed_texts,
#         "labels": labels,
#     }
#     return processed_batch
#
# np.random.seed(42)
# val_indices = np.random.choice(np.arange(len(test_data)), 10000)
# test_indices = [x for x in range(len(test_data)) if x not in val_indices]
# val_data = [test_data[i] for i in val_indices]
# test_data =[test_data[i] for i in test_indices]
#
# batch_size = 128
#
# train_dataloader = DataLoader(
#     train_data,  batch_size=batch_size, collate_fn=collate_dn_width_padding, shuffle=True,)
#
# val_dataloader = DataLoader(
#     val_data, batch_size=batch_size, collate_fn=collate_dn_width_padding, shuffle=False)
#
# test_dataloader = DataLoader(
#     test_data, batch_size=batch_size, collate_fn=collate_dn_width_padding, shuffle=False)
#
#
# class SimpleRNN(nn.Module):
#     def __init__(
#             self, hidden_dim, vocab_size, num_classes,
#             aggregation_type: str = "last"
#     ):
#         super().__init__()
#
#         self.embedding = nn.Embedding(vocab_size, hidden_dim)
#         self.rnn = nn.RNN(hidden_dim, hidden_dim, batch_first=True)
#
#         self.fc1 = nn.Linear(hidden_dim, hidden_dim)
#         self.fc2 = nn.Linear(hidden_dim, num_classes)
#
#         self.dropout = nn.Dropout(0.1)
#
#         self.aggregation_type = aggregation_type
#
#     def forward(self, input_batch) -> torch.Tensor:
#         embeddings = self.embedding(input_batch)
#         output, _ = self.rnn(embeddings)
#
#         if self.aggregation_type == "max":
#             output = output.max(dim=1)[0]
#         elif self.aggregation_type == "mean":
#             output = output.mean(dim=1)
#         elif self.aggregation_type == "last":
#             output = output[:, -1, :]
#         else:
#             raise ValueError("Invalid aggregation type")
#
#         output = F.tanh(output)
#         output = F.tanh(self.dropout(self.fc1(output)))
#         output = self.fc2(output)
#
#         return output
#
#
# def evaluate(model, dataloader):
#     predictions = []
#     target = []
#
#     with torch.no_grad():
#         for batch in tqdm(dataloader, desc="Evaluating"):
#             logits = model(batch["input_ids"])
#             predictions.append(logits.argmax(dim=1))
#             target.append(batch["label"])
#
#     predictions = torch.cat(predictions)
#     target = torch.cat(target)
#     accuracy = (predictions == target).float().mean().item()
#
#     return accuracy
#
# def train(model, optimizer, criterion, num_epoch=5, eval_steps=100):
#     losses = []
#     accs_train = []
#     accs_val = []
#
#     for epoch in range(num_epoch):
#         epoch_losses = []
#         model.train()
#         for i, batch in enumerate(tqdm(train_dataloader, desc=f"Training epoch {epoch}: ")):
#             optimizer.zero_grad()
#             logits = model(batch["input_ids"])
#             loss = criterion(logits, batch["label"])
#             loss.backward()
#             optimizer.step()
#
#             epoch_losses.append(loss.item())
#             if i % eval_steps == 0:
#                 model.eval()
#                 accs_train.append(evaluate(model, train_dataloader))
#                 accs_val.append(evaluate(model, val_dataloader))
#                 model.train()
#         losses.append(sum(epoch_losses) / len(epoch_losses))
#
#     return losses, accs_train, accs_val
#
#
# num_epoch = 10
# eval_steps = len(train_dataloader) // 2
#
# losses_type = {}
# accs_train_type = {}
# accs_val_type = {}
#
# for aggregation_type in ["max", "mean", "last"]:
#     print(f"Starting training for {aggregation_type}")
#     losses = []
#     acc = []
#
#     model = SimpleRNN(
#         hidden_dim=256,
#         vocab_size=len(vocab),
#         num_classes=2,
#         aggregation_type=aggregation_type
#     ).to(device)
#     criterion = nn.CrossEntropyLoss(ignore_index=word2ind["<pad>"])
#     optimizer = torch.optim.Adam(model.parameters())
#
#     losses, accs_train, accs_val = train(
#         model,
#         optimizer,
#         criterion,
#         num_epoch=5,
#         eval_steps=len(train_dataloader) // 2,
#     )
#
#     losses_type[aggregation_type] = losses
#     accs_train_type[aggregation_type] = accs_train
#     accs_val_type[aggregation_type] = accs_val
#
#
#
#
# for aggregation_type in ["max", "mean", "last"]:
#     plt.plot(losses_type[aggregation_type])
# plt.title("Losses")
# plt.legend(["max", "mean", "last"])
# plt.show()
#
# for aggregation_type in ["max", "mean", "last"]:
#     plt.plot(accs_train_type[aggregation_type])
# plt.title("Train accs")
# plt.legend(["max", "mean", "last"])
# plt.show()
#
# for aggregation_type in ["max", "mean", "last"]:
#     plt.plot(accs_val_type[aggregation_type])
# plt.title("Validation accs")
# plt.legend(["max", "mean", "last"])
# plt.show()













import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from tqdm import tqdm
import datasets
import string
from collections import Counter
import nltk
from nltk.tokenize import word_tokenize


device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

dataset = datasets.load_dataset("stanfordnlp/imdb")

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def process_and_tokenize_text(text):
    processed_text = text.replace("<br />", " ").lower().translate(
        str.maketrans("", "", string.punctuation)
    )
    tokens = word_tokenize(processed_text)
    return tokens


train_data = []
test_data = []
words = Counter()

for example in tqdm(dataset["train"], desc="Processing train"):
    text = example["text"]
    label = example["label"]
    text_processed = process_and_tokenize_text(text)
    train_data.append((text_processed, label))

    for word in text_processed:
        words[word] += 1

for example in tqdm(dataset["test"], desc="Processing test"):
    text = example["text"]
    label = example["label"]
    text_processed = process_and_tokenize_text(text)
    test_data.append((text_processed, label))


vocab_list = ["<pad>", "<unk>", "<bos>", "<eos>"]
counter_threshold = 25

for word, cnt in words.items():
    if cnt >= counter_threshold and word not in vocab_list:
        vocab_list.append(word)

word2ind = {token: i for i, token in enumerate(vocab_list)}
ind2word = {i: token for token, i in word2ind.items()}
vocab_size = len(vocab_list)


def collate_dn_width_padding(input_batch, max_len=256):
    texts = [x[0] for x in input_batch]
    labels = [x[1] for x in input_batch]

    seq_lens = [len(x) for x in texts]
    max_seq_len = min(max(seq_lens), max_len)

    processed_texts = []
    for text in texts:
        text = text[:max_seq_len]
        encoded = [word2ind.get(x, word2ind["<unk>"]) for x in text]
        encoded.extend([word2ind["<pad>"]] * (max_seq_len - len(encoded)))
        processed_texts.append(encoded)

    processed_texts = torch.LongTensor(processed_texts).to(device)
    labels = torch.LongTensor(labels).to(device)

    return {
        "input_ids": processed_texts,
        "labels": labels,
    }


np.random.seed(42)
val_indices = set(np.random.choice(np.arange(len(test_data)), size=10000, replace=False))
val_data = [test_data[i] for i in val_indices]
test_data = [test_data[i] for i in range(len(test_data)) if i not in val_indices]

batch_size = 128

train_dataloader = DataLoader(
    train_data, batch_size=batch_size, collate_fn=collate_dn_width_padding, shuffle=True
)
val_dataloader = DataLoader(
    val_data, batch_size=batch_size, collate_fn=collate_dn_width_padding, shuffle=False
)
test_dataloader = DataLoader(
    test_data, batch_size=batch_size, collate_fn=collate_dn_width_padding, shuffle=False
)


class SimpleRNN(nn.Module):
    def __init__(
        self, hidden_dim, vocab_size, num_classes,
        aggregation_type: str = "last"
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=word2ind["<pad>"])
        self.rnn = nn.RNN(hidden_dim, hidden_dim, batch_first=True)

        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

        self.dropout = nn.Dropout(0.1)
        self.aggregation_type = aggregation_type

    def forward(self, input_batch) -> torch.Tensor:
        embeddings = self.embedding(input_batch)
        output, _ = self.rnn(embeddings)

        if self.aggregation_type == "max":
            output = output.max(dim=1)[0]
        elif self.aggregation_type == "mean":
            output = output.mean(dim=1)
        elif self.aggregation_type == "last":
            output = output[:, -1, :]
        else:
            raise ValueError("Invalid aggregation type")

        output = torch.tanh(output)
        output = torch.tanh(self.dropout(self.fc1(output)))
        output = self.fc2(output)

        return output


def evaluate(model, dataloader):
    predictions = []
    targets = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            logits = model(batch["input_ids"])
            predictions.append(logits.argmax(dim=1))
            targets.append(batch["labels"])

    predictions = torch.cat(predictions)
    targets = torch.cat(targets)
    accuracy = (predictions == targets).float().mean().item()

    return accuracy


def train(model, optimizer, criterion, num_epoch=5, eval_steps=100):
    losses = []
    accs_train = []
    accs_val = []

    for epoch in range(num_epoch):
        epoch_losses = []
        model.train()
        for i, batch in enumerate(tqdm(train_dataloader, desc=f"Training epoch {epoch}: ")):
            optimizer.zero_grad()
            logits = model(batch["input_ids"])
            loss = criterion(logits, batch["labels"])
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            if i % eval_steps == 0:
                model.eval()
                accs_train.append(evaluate(model, train_dataloader))
                accs_val.append(evaluate(model, val_dataloader))
                model.train()
        losses.append(sum(epoch_losses) / len(epoch_losses))

    return losses, accs_train, accs_val


def predict_text(model, text, max_len=256):
    model.eval()
    tokens = process_and_tokenize_text(text)[:max_len]
    ids = [word2ind.get(t, word2ind["<unk>"]) for t in tokens]
    if not ids:
        ids = [word2ind["<unk>"]]

    input_tensor = torch.LongTensor([ids]).to(device)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=-1)[0]
        pred = probs.argmax().item()

    sentiment = "позитивный (1)" if pred == 1 else "негативный (0)"
    print(f"Текст: {text}")
    print(f"Токены: {tokens[:15]}{'...' if len(tokens) > 15 else ''}")
    print(f"Предсказание: {sentiment} | вероятности [0, 1]: {[round(x, 3) for x in probs.tolist()]}\n")


samples = [
    "This movie was amazing, great acting and brilliant plot!",
    "Complete waste of time, boring and terribly written.",
    "It was okay, nothing special, maybe watch once."
]

models = {}
losses_type = {}
accs_train_type = {}
accs_val_type = {}

for aggregation_type in ["max", "mean", "last"]:
    print(f"\n=== Starting training for {aggregation_type} ===")

    model = SimpleRNN(
        hidden_dim=256,
        vocab_size=vocab_size,
        num_classes=2,
        aggregation_type=aggregation_type
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())

    losses, accs_train, accs_val = train(
        model,
        optimizer,
        criterion,
        num_epoch=5,
        eval_steps=len(train_dataloader) // 2,
    )

    models[aggregation_type] = model
    losses_type[aggregation_type] = losses
    accs_train_type[aggregation_type] = accs_train
    accs_val_type[aggregation_type] = accs_val

    for s in samples:
        predict_text(model, s)

for aggregation_type in ["max", "mean", "last"]:
    plt.plot(losses_type[aggregation_type])
plt.title("Losses")
plt.legend(["max", "mean", "last"])
plt.show()

for aggregation_type in ["max", "mean", "last"]:
    plt.plot(accs_train_type[aggregation_type])
plt.title("Train accs")
plt.legend(["max", "mean", "last"])
plt.show()

for aggregation_type in ["max", "mean", "last"]:
    plt.plot(accs_val_type[aggregation_type])
plt.title("Validation accs")
plt.legend(["max", "mean", "last"])
plt.show()