## Chris Wilhelm - 05 Attention Paper Response - 2026-11-29 - CS5771 Fall 2026

###  Attention Is All You Need — Vaswani et al. (2017)

### 1. What specific limitation of RNNs does self-attention remove, and what new cost does it introduce (consider the complexity table in the paper)?


The specific limitation of RNNs removed is the sequential processing of data.  That is, RNNs depend on the hidden state produced by the previous step, which limits the ability to parallelize computations.  Self-attention removes this limitation.  However, per the complexity table, the new time complexity (big-O) introduced for computational complexity per layer is that self-attention scales quadratically with sequence length.  Doubling the sequence length quadruples the number of pairwise attention scores.

-------

| Measurement | RNN | Self-attention |
| --- | --- | --- |
| Computational complexity per layer | \(O(nd^2)\) | \(O(n^2d)\) |
| Sequential operations | \(O(n)\) | \(O(1)\) |
| Maximum path length | \(O(n)\) | \(O(1)\) |

-------


### 2. Why does the architecture need positional encodings at all, and what does that tell you about what attention by itself does and does not represent?

The architecture needs positional encodings to retain the information about the order of tokens in a sequence.  For example, the sentences "Yes, that is it!" and "It is that, yes!" mean the same thing, but unless you are Yoda, the second sentence sounds strange.  Furthermore, the difference in sequence of tokens could change the meaning.  "The dog bit the man" versus "The man bit the dog" as another example.  Attention by itself does provide a mechanism for learning the relationships between tokens, but positional encoding provides the information about the order.  In section 3.5, the paper addresses using sine and cosine based functions for positional encoding with the attention based transformer.

Something relevant to observe related to our project is that a transformer is not necessarily the best model simply because it is a more advanced architecture.  In a production environment that is processing millions of DNS queries, searching for malicious domain names, improvements in classification accuracy would need to justify any additional computational expense at inference time.  We would need to score the transformer-based domain generation algorithm classification against the TF-IDF and Bi-LSTM models to determine which is best for our application.