My project is about **Federated Learning security**. The application area is **intrusion detection**.

So, the main focus is not to create a completely new intrusion detection model. The main focus is to make **Federated Learning more secure and robust** when it is used for intrusion detection.

In simple terms:

**Federated Learning** is the main research focus.
**Poisoning attack detection and defense** is the main contribution.
**Intrusion detection** is the use case where I test and evaluate the method.

The idea is that many clients, such as vehicles, IoT devices, or edge nodes, can train one shared intrusion detection model without sending their raw data to the server. This helps protect privacy because the data stays local.

However, Federated Learning has a security problem. Some clients can be malicious or compromised. These malicious clients can send bad model updates to the server. When the server combines these bad updates with normal updates, the global model can become weak or inaccurate. This is called a **poisoning attack**.

To solve this problem, I propose a method called **ASPF: Adaptive Similarity-Based Poisoning Filter**.

ASPF works before aggregation. It checks the model updates sent by clients. If one client update is very different from the others, ASPF gives it a high suspicious score. Then it uses an adaptive threshold to decide whether this update should be removed before the server combines the updates.

The process is simple:

1. Each client trains locally on its own data.
2. Clients send model updates to the server.
3. ASPF compares the updates using similarity.
4. Suspicious updates are filtered out.
5. A privacy step is applied using clipping and Gaussian noise.
6. The server aggregates only trusted updates using FedAvg.
7. The global intrusion detection model is updated.

I tested the framework using the **UNSW-NB15 intrusion detection dataset**. I used binary classification: normal traffic or attack traffic.

I tested the system under three poisoning attacks:

1. **Label-flipping attack**: malicious clients change labels in their local data.
2. **Gaussian poisoning attack**: malicious clients add random noise to model weights.
3. **Model replacement attack**: malicious clients scale their poisoned updates to strongly affect the global model.

I also compared ASPF with several existing methods:

* Isolation Forest
* Krum
* Multi-Krum
* Median
* Trimmed Mean
* Lowest cosine similarity
* Standard FedAvg

The results are promising. For example, under a strong Gaussian poisoning attack with 40% malicious clients, normal FedAvg accuracy dropped to about **79.80%**. With ASPF, the accuracy recovered to about **89.90%**, and with ASPF plus privacy protection it reached about **90.05%**.

For the stronger model replacement attack, FedAvg dropped badly to about **22.35%** accuracy. ASPF recovered the model to about **89.22%**, and ASPF with privacy protection achieved about **89.75%**, with **100% attacker detection** and **0% false positives** in that experiment.

I also added extra analysis to make the research stronger:

* Ablation study to show the effect of each component.
* Convergence analysis to show performance across training rounds.
* Efficiency analysis to show that ASPF is lightweight.
* Privacy–utility tradeoff analysis to show how Gaussian noise affects privacy and accuracy.
* Comparison with standard robust aggregation baselines.

The main contribution is therefore:

**A lightweight and adaptive defense mechanism for secure federated learning, tested on intrusion detection data.**

The intrusion detection part is important because it gives a realistic cybersecurity use case, especially for IoT, intelligent transportation systems, and V2V communication. But the core research contribution is the security of Federated Learning against poisoning attacks.


