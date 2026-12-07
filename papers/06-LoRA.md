## Chris Wilhelm - 06 LoRA Paper Response - 2026-11-30 - CS5771 Fall 2026

###  LORA: LOW-RANK ADAPTATION OF LARGE LANGUAGE MODELS - Hu et al. (2021)

### 1. What is the paper's hypothesis about the intrinsic rank of weight updates during adaptation, and what evidence supports it? 

The rank of a matrix represents the number of linearly independent rows (or columns) it contains.  A low-rank matrix can contain millions of values, but relatively few independent dimensions of information.  The authors argue that even though pretrained models contain incredibly large numbers of parameters, that the changes necessary to adapt those models to specific tasks are not that many.  Specifically, the changes can be represented using a few independent dimensions.  That is, the changes or updates to the weights in the large matrices of the large models can be effectively approximated using low-rank matrices.  Table 6 in Section 7.2 shows the following accuracy table when modifying both the query and value attention weight matrices.  That is, increasing rank doesn't move accuracy an appreciable amount.  Or, increasing rank produces little improvement, "which suggests that a low-rank adaptation matrix is sufficient."

(part of table 6 from section 7.2)

-----

| Rank | WikiSQL accuracy | MultiNLI accuracy |
| --- | --- | --- |
| 1 | 73.4 % | 91.3% |
| 2 | 73.3 % | 91.4% |
| 4 | 73.7 % | 91.3% |
| 8 | 73.8 % | 91.6% |
| 64 | 73.5 % | 91.4% |
-----


### 2. Unlike adapter layers, LoRA adds no inference latency. Why not — what happens to the low-rank matrices at deployment time?

No additional inference latency is introduced when the weight matrices are merged prior to deployment, because of the distributive property of matrix multiplication.  During training, LoRA computes two separate paths: (see section 4.1)
$$h=W_0x+BAx$$
This equation can be written as:
$$h=(W_0+BA)x$$
Once training is complete, we can calculate the updated weight matrix ahead of time:
$$W_{\text{merged}}=W_0+BA$$
So that during inference, we calculate:
$$h=W_{\text{merged}}x$$
For completeness' sake, LoRA also includes a scaling factor:
$$W_{\text{merged}}=W_0+\frac{\alpha}{r}BA$$

A different way to explain this is thinking of a department store with prices labeled on the shelf.  During a sale, everything is 15% off.  At checkout, the actual bill is adjusted as each item is adjusted down 15%.  It's trivial for the register, but maybe not in your head as you are filling your cart.  LoRA's approach is just update the price tags on the shelf so you don't have to do any adjusting at checkout time, you just add up the new prices.

As a tie in to our project, if we extended our model to perform other tasks besides just malicious domain name detection to things like phishing email analysis and security alert classification/categorization, instead of fine tuning three models, we could maintain one approved base model and three separately versioned LoRA adaptations.