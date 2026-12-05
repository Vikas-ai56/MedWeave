# **Distributed and federated learning: systems research and architecture analysis**

**The central research question is not simply how to distribute neural-network training across multiple machines. It is how to coordinate concurrent, independently executing participants that contribute computation to one evolving model, without sacrificing convergence, consistency, fault tolerance, or resource utilisation.**

There is a substantial amount of existing research relevant to this problem. In fact, several fields have already explored closely related ideas:

1. Operating systems: scheduling, preemption, resource allocation, isolation and fairness.
2. Distributed databases: concurrency control, versioning, transactions and consistency.
3. Distributed systems: leader election, leases, fault tolerance, message delivery and replicated state.
4. Distributed optimisation: asynchronous SGD, parameter servers and bounded staleness.
5. Federated learning: participant selection, aggregation, client heterogeneity and privacy.
6. HPC and cluster scheduling: gang scheduling, job queues, checkpointing and resource-aware placement.
7. Networking: congestion control, bandwidth-aware scheduling and adaptive communication.

The opportunity is to combine the right ideas from these fields rather than simply reproduce an existing FL framework.

An important preliminary distinction:

**The global model should normally not be treated as a critical section that remains locked throughout local training.** That would unnecessarily serialise participants.

The more useful abstraction is:

- Many nodes can independently train copies of a model.
- Every training assignment is associated with a specific model version.
- Nodes submit their results independently.
- A central coordination mechanism decides when and how those results modify the authoritative model.
- Publishing a new authoritative model version is the operation that needs controlled, atomic execution.

This is the distinction I will use to evaluate the existing literature and derive the proposed design.

# **1. First principles: what are we actually distributing?**

Start with an ordinary training problem.

Suppose we want to train a model with parameters \\(\theta\\).

The training objective is:

\\[ \min\_\theta F(\theta) \\]

where:

\\[ F(\theta)=\frac{1}{N}\sum\_{i=1}^{N} f_i(\theta) \\]

Each \\(f_i\\) represents the contribution of a training sample or a subset of the dataset.

Traditional centralised training has one system that owns the dataset and computes updates to \\(\theta\\).

Now imagine that the training data is distributed across 100 independent machines.

We want all of them to contribute towards optimising the same objective, but we do not want to transfer their raw datasets to one central machine.

The problem changes substantially.

## **1.1 Three fundamentally different ways to distribute training**

**A. Data parallelism — distributed computation of the same training process**

[How Distributed Training Makes Large Models Possible: DDP vs FSDP | by Hussen Mohammed Ibrahim | Medium](https://images.openai.com/static-rsc-4/Dg67AL1GGXZRMrJQ7GCC4RZEmDalpFBg9ALNZMe15mHVJ9rI7PtS0h2_axRaDHGWDA0sRPlEVqLbqCwAq1KsyqX2B1STGbPxMR-1-8bTNvGqi4QjR3ZuIP25j2sDfIH19pXzBmxiBSolDI06SuXZc3tO7MpbpUzIRmY2poUx3fM?purpose=inline)

[hussenmi.medium.com](https://hussenmi.medium.com/how-distributed-training-makes-large-models-possible-ddp-vs-fsdp-53f6b50efb26?utm_source=chatgpt.com)

Every worker has a replica of the model, processes a different data batch and synchronises gradients.

The workers cooperate to execute a common optimisation process.

**B. Parameter-server training — independent workers updating shared parameters**

[Distributed Machine Learning (ML) with Data Parallelism & Parameter Servers | by Sukant Kumar | Medium](https://images.openai.com/static-rsc-4/HzCOie1l64YXwsaiEdpyL4xoWu6smAznMa9Ee-F5faBTtiir7XlLeWWWe_veSGRbhG3glmK-HV0jfLFkJfIwj9XkA3vLI7ZCA3MfG9hT9UKRMDjyJlOdssIJ2-EHf40dDlFCIfZhIXdDp78TDuC9IRwdWotQtZpUoNX8Rrh6SQk?purpose=inline)

[medium.com](https://medium.com/%40sukantkumar_56181/distributed-machine-learning-ml-with-data-parallelism-parameter-servers-733776a85222?utm_source=chatgpt.com)

Workers compute updates independently and communicate them to a parameter server that maintains the shared parameters.

Synchronisation can be synchronous, asynchronous or bounded-staleness.

**C. Federated learning — independent participants contributing to a global model**

[What is Federated Learning? — NVIDIA FLARE 2.4.0 documentation](https://images.openai.com/static-rsc-4/a29SOpE-IGkvgBdp8wb3E8pt3Sd9MADtA6xgHKSfj6wQhJhiBnNoMJi8w1DbzQ74Tr4Z7E2cnPEG4Pw1Cm4tlbP0g-oeJKyAbi9BuIkyGb2--8t_nmOoqaGAjqOsLKL2WXatkUQupL8xR1OkMz9x59AqHGm9_J0aJXIndesTAhI?purpose=inline)

[nvflare.readthedocs.io](https://nvflare.readthedocs.io/en/2.4/fl_introduction.html?utm_source=chatgpt.com)

Participants maintain their own datasets and execute local training tasks. A coordinator distributes model snapshots and combines returned updates.

These architectures solve different problems.

For example, PyTorch DistributedDataParallel synchronises gradients across model replicas. It does not itself distribute the input data; the user must arrange the data partitioning.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch 2.15 documentation+1



Meanwhile, federated learning usually allows clients to execute local optimisation before exchanging model information.

**Our proposed problem is closest to federated learning, with some interesting similarities to asynchronous parameter-server training.**

However, there is one additional assumption: we want the framework to support different model backbones rather than being tied to a particular neural-network implementation.

That assumption will become important later.

## **1.2 What does it mean for multiple machines to train one model?**

Consider three participants:

**Authoritative global model**

# **Model v₁₀₀**

**Node A**

Model v₁₀₀

Local training

Update

**Node B**

Model v₁₀₀

Local training

Update

**Node C**

Model v₁₀₀

Local training

Update

**Update coordination and aggregation**

**New authoritative global model**

# **Model v₁₀₁**

Notice something important.

The three nodes aren't modifying the same physical model instance.

They are working with local copies derived from the same global model version.

For example:

\\[ \begin{aligned} \theta_A &= \theta\_{100}+\Delta_A\\\ \theta_B &= \theta\_{100}+\Delta_B\\\ \theta_C &= \theta\_{100}+\Delta_C \end{aligned} \\]

A typical FedAvg update would be:

\\[ \theta\_{101} = \frac{ n_A\theta_A+n_B\theta_B+n_C\theta_C }{ n_A+n_B+n_C } \\]

Here, \\(n_i\\) is the number of relevant local training examples represented by participant \\(i\\).

This is how multiple participants can contribute to a single global model without obtaining exclusive locks on it.

It also introduces an important problem: participants may finish at different times and may have trained against different model versions.

That is where scheduling and distributed consistency become central.

# **2. The critical-section question: where does operating systems theory apply?**

Your operating-system analogy is useful, but it needs to be mapped carefully.

Consider an ordinary OS.

Multiple processes want access to a shared resource. The operating system must decide:

- Which process gets the resource?
- When should it execute?
- Can another process interrupt it?
- How do we prevent data corruption?
- What happens when a process crashes?
- How do we distribute resources fairly?

Now compare this with federated learning.

| Operating system concept | Federated learning equivalent                              |
| ------------------------ | ---------------------------------------------------------- |
| Process                  | Participating training node                                |
| Process execution        | Local model training                                       |
| CPU time slice           | Assigned training budget                                   |
| Process scheduler        | Participant/task scheduler                                 |
| Ready queue              | Pending training assignments                               |
| Context switch           | Transition between model snapshots or training assignments |
| Shared memory            | Authoritative global model state                           |
| Critical section         | Global model state publication/commit                      |
| Mutex                    | Serialised model-state mutation                            |
| Process crash            | Client disconnection or training failure                   |
| Checkpoint               | Model and training-state snapshot                          |
| Preemption               | Stop, suspend or terminate an assigned training task       |
| Resource allocation      | GPU, CPU, RAM, storage and bandwidth allocation            |

There are similarities, but some differences are fundamental.

## **2.1 Why holding a model lock during training is inefficient**

Suppose Node A gets an exclusive lock on the global model.

It starts training and holds the lock for 10 minutes.

Meanwhile, Node B and Node C are ready to contribute.

But they cannot proceed because the shared model is locked.

This is essentially:

\\[ T\_{\text{total}} = T_A+T_B+T_C \\]

rather than:

\\[ T\_{\text{total}} \approx \max(T_A,T_B,T_C) \\]

ignoring communication and aggregation overhead.

We have converted a distributed computation problem into a serial execution problem.

This defeats the primary purpose of federated learning.

## **2.2 The better interpretation: separate execution from commit**

A more appropriate design resembles optimistic concurrency control in databases.

Each node reads a consistent snapshot, works independently and submits a proposed change.

The coordinator controls whether that proposed change becomes part of the global state.

**Optimistic model-update protocol**

1. **Read**

   Node obtains immutable model snapshot \\(v\\).
2. **Execute**

   Node performs local training without locking the global model.
3. **Submit**

   Node returns an update referencing base version \\(v\\).
4. **Validate**

   Coordinator validates identity, schema, version, budget and policy.
5. **Aggregate and commit**

   Aggregation logic produces a candidate next model. The coordinator atomically publishes the new version.

This creates a much better critical-section boundary:

\\[ \boxed{ \text{Critical section} = \text{Authoritative model-state transition} } \\]

Not:

\\[ \text{Critical section} = \text{Entire local training process} \\]

There is a caveat: atomic publication is not automatically equivalent to safe aggregation. The update must also be mathematically compatible with the chosen training algorithm.

This is a connection between operating systems, database concurrency control and distributed optimisation.

# **3. Distributed systems: the real connection to your problem**

The next step is to look beyond FL papers.

There are three particularly relevant distributed-systems concepts.

## **3.1 Parameter servers and distributed shared state**

One of the earliest influential approaches is the parameter-server architecture.

The important paper is:

**Large Scale Distributed Deep Networks — Dean et al., 2012 (DistBelief).**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://papers.neurips.cc\&sz=32)

papers.neurips.cc



The idea is straightforward:

- Multiple model replicas independently process different training samples.
- A central parameter server stores the shared parameters.
- Workers periodically fetch parameters.
- Workers calculate gradients and push updates.
- The parameter server applies updates.
- Parameter-server storage can itself be divided across multiple machines.

An important algorithm in this work is **Downpour SGD**.

A simplified execution looks like this:

**Parameter server**

Authoritative parameters, potentially sharded

**Worker A**

Fetch

Local mini-batches

Push

Gradients

**Worker B**

Fetch

Local mini-batches

Push

Gradients

**Worker C**

Fetch

Local mini-batches

Push

Gradients

Workers execute independently; parameter updates are applied asynchronously.

This is particularly interesting because the worker does not need to wait for every other worker to finish.

However, this approach assumes that workers can access and modify a shared parameter state through gradients.

That is different from ordinary federated learning, where local training can involve many optimisation steps before an update is returned.

**What we can borrow:**

- Parameter-server abstraction.
- Model state sharding.
- Independent worker execution.
- Asynchronous update submission.
- Worker failure tolerance.
- Configurable fetch/push frequency.

**What we should not directly borrow:**

A parameter server does not automatically solve client privacy, non-IID data, secure aggregation or participant selection.

## **3.2 Stale Synchronous Parallelism (SSP)**

This paper is particularly relevant to your scheduling idea:

**More Effective Distributed ML via a Stale Synchronous Parallel Parameter Server — Ho et al., 2013.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

pmc.ncbi.nlm.nih.gov



Consider three workers performing distributed SGD.

Worker A completes 100 iterations quickly.

Worker B completes 95.

Worker C completes only 60.

Under strict synchronous execution, A and B must wait for C.

Under fully asynchronous execution, A might run significantly ahead, consuming a version of the model that is increasingly different from the one C is using.

SSP attempts to solve this middle-ground problem.

### **The central idea: bounded staleness**

Each worker maintains a logical clock representing its training progress.

Let:

\\[ c_i = \text{training clock of worker }i \\]

The system enforces:

\\[ \max_i(c_i)-\min_i(c_i)\leq s \\]

where \\(s\\) is the permitted staleness threshold.

**Illustrative worker progress**

One unit represents a completed synchronisation clock.

**Worker A**

10 clocks

**Worker B**

8 clocks

**Worker C**

7 clocks

Allowed when s ≥ 3

The fastest worker cannot advance indefinitely beyond the slowest worker.

When a worker requests parameters, the system can return a cached, slightly stale version instead of requiring the latest global version.

This gives three useful properties:

1. Faster workers do not synchronise after every operation.
2. Slower workers are not forced to match the fastest workers exactly.
3. The system prevents unlimited divergence between workers.

When \\(s=0\\), this becomes the fully synchronous Bulk Synchronous Parallel model.

When \\(s>0\\), some degree of asynchronous progress is permitted.

### **How relevant is this to our framework?**

Very relevant conceptually.

However, SSP was designed around distributed optimisation workers that share parameter state and progress through logical clocks.

In cross-silo FL, local training can take minutes or hours, and nodes may disconnect entirely. Therefore, the notion of a training clock must be adapted.

For our framework, I would use:

\\[ \text{Staleness}\_i = V\_{\text{current}}-V\_{\text{base},i} \\]

Where:

- \\(V\_{\text{current}}\\) is the latest committed global model version.
- \\(V\_{\text{base},i}\\) is the version used by participant \\(i\\) when training started.

This is more directly applicable to federated tasks than wall-clock age alone.

We can also track the number of local optimisation steps, since two updates produced from the same model version may represent very different amounts of local training.

**Potential design principle:** permit a configurable maximum number of global model transitions while a client is training.

This is essentially a federated interpretation of bounded staleness.

## **3.3 Hogwild: what happens when we remove locks?**

Another important paper:

**Hogwild!: A Lock-Free Approach to Parallelizing Stochastic Gradient Descent — Recht et al., NeurIPS 2011.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://papers.neurips.cc\&sz=32)

papers.neurips.cc



Hogwild demonstrates that multiple processors can update shared parameters without locks under particular conditions.

The important condition is that the optimisation problem is sparse: most workers modify different portions of the parameter vector.

Instead of:

```
Acquire lock
Read parameters
Update parameters
Release lock
```

Hogwild permits processors to update shared memory concurrently.

The idea is that occasional conflicting writes may be tolerable, and avoiding synchronisation can provide substantial performance benefits.

However, this is not a general solution for dense neural-network parameter updates.

Consider a large dense transformer:

- Almost all workers touch overlapping model parameters.
- Concurrent writes can overwrite updates.
- Reads may observe inconsistent intermediate values.
- Adaptive optimiser state can become inconsistent.
- A failed update can leave partially modified shared state.

Furthermore, independent remote federated participants generally cannot share the same physical memory.

Therefore:

**Hogwild is an interesting optimisation reference, but not the right default consistency model for your architecture.**

The important lesson is that locking is not always necessary for computation. It is the correctness requirements of the underlying update operation that determine whether concurrent mutation is acceptable.

# **4. The scheduling problem is actually four separate problems**

This is an important architectural distinction.

A naive implementation might have one queue:

```
Training queue
     |
     v
Choose node
     |
     v
Train model
     |
     v
Aggregate
```

That is insufficient for a serious system.

There are at least four independent scheduling decisions.

**Scheduling layer 1 — Admission scheduling**

Which jobs should run?

Multiple federated training jobs may compete for the same resources.

The system decides which jobs should receive resources and when.

Examples: job priority, tenant quotas, resource reservations and fairness.

**Scheduling layer 2 — Participant scheduling**

Which nodes should participate?

Select participants according to availability, compute capability, data contribution, network quality and fairness.

Examples: Oort, TiFL, FedCS.

**Scheduling layer 3 — Local training scheduling**

How much work should each node perform?

Decide the number of local training steps, epochs, time budget or work units.

Examples: FedProx, FedNova and FedCompass.

**Scheduling layer 4 — Update scheduling**

When should updates change the global model?

Decide when to aggregate received updates and publish a new model version.

Examples: synchronous FedAvg, FedAsync and FedBuff.

These layers should not be collapsed into a single scheduling algorithm.

For example, selecting a GPU-rich participant and deciding when its update should be aggregated are two different decisions.

The first is resource allocation.

The second is optimisation and consistency control.

This separation is one of the most important design decisions for your framework.

# **5. Federated learning research: the algorithms we should study**

Now we can progressively narrow the investigation to federated learning.

The foundational algorithm is Federated Averaging (FedAvg), introduced in:

**Communication-Efficient Learning of Deep Networks from Decentralized Data — McMahan et al., 2017.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

proceedings.mlr.press



It established the basic idea of repeatedly distributing a global model, performing local computation, and combining the resulting models.

But FedAvg is not a scheduling algorithm. It is an aggregation and optimisation approach.

The subsequent research is particularly useful because it attacks different parts of the system.

## **5.1 A classification of the important research**

| Research           | Main problem solved                        | What we can borrow                      |
| ------------------ | ------------------------------------------ | --------------------------------------- |
| FedAvg (2017)      | Basic collaborative training               | Baseline architecture                   |
| FedProx (2020)     | Statistical and systems heterogeneity      | Limit local model drift                 |
| SCAFFOLD (2020)    | Non-IID client data                        | Correct client drift                    |
| FedNova (2020)     | Different amounts of local work            | Normalise contributions                 |
| FedOpt (2021)      | Server optimisation                        | Adaptive global updates                 |
| FedAsync (2019)    | Waiting for synchronisation                | Asynchronous model updates              |
| FedBuff (2022)     | Async aggregation with privacy constraints | Buffered update queue                   |
| TiFL (2020)        | Straggler participants                     | Performance-based client tiers          |
| Oort (2021)        | Participant selection                      | Utility-aware scheduling                |
| FedBalancer (2022) | Client data and speed heterogeneity        | Adaptive deadlines and sample selection |
| FedCompass (2024)  | Heterogeneous computing speed              | Adaptive workload assignment            |

Let's examine these in more depth.

## **5.2 Synchronous federated learning**



Baseline

**FedAvg**



In synchronous FL, a group of participants receives the same model version.

They train independently.

The server waits for the selected participants to complete, then aggregates their results.

\\[ \theta\_{t+1} = \sum\_{i\in S_t} \frac{n_i}{\sum\_{j\in S_t}n_j}\theta_i^{t+1} \\]

Here, \\(S_t\\) is the selected participant set.

The benefit is that everyone starts from the same model version.

The problem is the straggler effect.

Suppose participant training times are:

| Node | Training time |
| ---- | ------------- |
| A    | 10 seconds    |
| B    | 15 seconds    |
| C    | 20 seconds    |
| D    | 180 seconds   |

A synchronous round that requires all four participants takes approximately 180 seconds, excluding communication and aggregation.

This is the federated equivalent of a barrier synchronisation problem.

**Possible improvement:** use a minimum participation threshold or a deadline rather than waiting indefinitely for every selected node.

However, dropping slow participants can bias the training data distribution, so it is not automatically safe.

## **5.3 Asynchronous federated learning**



Highly relevant

**FedAsync**



The fundamental idea is that the server should not wait for everyone.

Whenever a participant finishes, its model can be considered for an update to the global model.

A simplified update rule is:

\\[ \theta\_{t+1} = (1-\alpha)\theta_t+\alpha\theta_i \\]

Where:

- \\(\theta_t\\) is the latest global model.
- \\(\theta_i\\) is the newly received local model.
- \\(\alpha\\) controls the contribution of the incoming model.

But there is a problem.

Imagine:

1. Node A starts training using version 100.
2. Node B starts training using version 100.
3. Node A finishes and publishes version 101.
4. More nodes publish versions 102 and 103.
5. Node B finally returns its update calculated from version 100.

Node B's contribution is now based on an outdated model.

This is called **model staleness**.

A staleness-aware update can instead use:

\\[ \alpha_i = \alpha_0 f(s_i) \\]

where:

\\[ s_i=V\_{\text{current}}-V\_{\text{base},i} \\]

and \\(f(s)\\) decreases as the update becomes older.

For example, possible policies include:

\\[ f(s)=\frac{1}{1+s} \\]

or an exponential decay:

\\[ f(s)=e^{-\lambda s} \\]

These are illustrative weighting policies, not universal convergence guarantees.

FedAsync and subsequent asynchronous optimisation work study how to control this trade-off.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://dblp.org\&sz=32)

dblp.org+2



**The important systems lesson:** an incoming update should carry the version of the model from which it originated.

Without this information, the coordinator cannot reliably reason about staleness.

## **5.4 FedBuff: probably one of the most important papers for your proposed architecture**

Strong architectural fit

**Federated Learning with Buffered Asynchronous Aggregation — Nguyen et al., AISTATS 2022.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

proceedings.mlr.press+1



This is particularly relevant because it introduces an explicit update buffer between the clients and the global model.

Remember the earlier discussion about separating concurrency from model-state publication?

FedBuff provides a direct example.

### **The idea**

Participants execute training asynchronously.

Their updates arrive independently.

Rather than immediately updating the global model whenever one client finishes, the server maintains a buffer.

When the buffer reaches a configured size \\(K\\), the server performs an aggregation.

**FedBuff execution**

**Node A**

Update

**Node B**

Update

**Node C**

Update

**Asynchronous update buffer**

A

B

C

Buffer fills to K updates.

**Aggregation and global update**

Commit new version

The most interesting part is that:

\\[ \boxed{\text{Number of concurrently training clients}\neq K} \\]

Concurrency and buffer size are independent configuration parameters.

For instance:

- 100 clients may be training concurrently.
- The aggregation buffer might contain 10 updates.
- As soon as 10 updates have accumulated, the server updates the global model.
- Other clients continue executing their existing training jobs.

The paper demonstrates that buffered asynchronous aggregation can combine reduced straggler sensitivity with compatibility with secure aggregation.

Its reported experiments show improvements over synchronous and fully asynchronous baselines, though these are results for the evaluated settings, not general guarantees for every model and workload.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://fl-icml.github.io\&sz=32)

fl-icml.github.io+1



### **Why this matters for your design**

The buffer is almost exactly the abstraction you were looking for when thinking about queues.

But I would keep two queues separate:

**Training task queue**

Contains work assignments awaiting participant execution.

**Model update buffer**

Contains completed updates awaiting aggregation.

They have different lifecycle, capacity and scheduling policies.

Do not use one data structure for both.

## **5.5 FedCompass: adapting work to the machine's capabilities**

Very relevant to OS-inspired scheduling

**FedCompass — Li et al., ICLR 2024.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

proceedings.iclr.cc+1



This is particularly close to the workload scheduling problem you described.

Consider a group of participants with different computing capabilities.

A standard synchronous algorithm might assign each participant 100 training steps.

But:

- Node A may finish in 10 seconds.
- Node B may finish in 20 seconds.
- Node C may finish in 100 seconds.

The server waits for everyone.

FedCompass introduces a computing-power-aware scheduler.

The scheduler estimates the computing capability of individual participants and assigns different amounts of local work to them.

Conceptually:

\\[ Q_i \propto R_i \\]

Where:

- \\(Q_i\\) is the workload assigned to participant \\(i\\).
- \\(R_i\\) is its estimated training throughput.

The objective is to have multiple participants finish at approximately similar times, without forcing every participant to execute the same amount of work.

The scheduler therefore attempts to group client updates that can be aggregated with relatively little staleness.

This is a **semi-asynchronous** design.

It avoids two extremes:

- Waiting for every participant regardless of how slow it is.
- Updating the global model independently for every incoming update.

APPFL implements the Compass scheduler as a plug-in. Its scheduler estimates computing power, dynamically assigns different local work budgets, and coordinates the arrival of client models for aggregation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://appfl.ai\&sz=32)

APPFL documentation+1



### **Why this is interesting**

It suggests something important:

A scheduler for distributed ML should not necessarily allocate equal time or equal work to every participant.

It should allocate work based on the participant's expected ability to complete that work.

This is analogous to heterogeneous CPU scheduling, except that the scheduler must also consider the statistical contribution of the participant.

## **5.6 Oort: scheduling based on usefulness, not just speed**

**Oort: Efficient Federated Learning via Guided Participant Selection — Lai et al., OSDI 2021.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.usenix.org\&sz=32)

usenix.org



Oort investigates an interesting issue.

Suppose we have 10,000 participants.

We cannot necessarily run all of them in every training round.

Which ones should be selected?

A naive scheduler might select participants randomly.

Another might select only the fastest participants.

Both have problems.

A fast participant might have little useful training data. Conversely, a participant with valuable data might have limited compute resources.

Oort considers two major dimensions:

1. Statistical utility: how useful the participant's data is expected to be for training.
2. System utility: how quickly the participant can complete the assigned workload.

It prioritises participants with a combination of high learning utility and fast execution.

Its reported results show substantial reductions in time-to-accuracy compared with conventional selection mechanisms in the evaluated settings.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.usenix.org\&sz=32)

USENIX



The important insight is:

\\[ \text{Best participant} \neq \text{Fastest participant} \\]

It is the participant offering the best expected training contribution for the resources and time consumed.

But this introduces a fairness problem.

A purely greedy utility-based scheduler may repeatedly select the same participants.

Therefore, an actual production scheduler should consider participation history and fairness constraints rather than blindly maximising utility.

## **5.7 TiFL and FedCS: two other scheduling approaches**

**TiFL — A Tier-based Federated Learning System, HPDC 2020.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://research.ibm.com\&sz=32)

research.ibm.com



TiFL profiles participants, groups them into performance tiers and selects participants from comparable tiers.

This helps reduce the straggler problem.

The benefit is that each round can have a more predictable completion time.

The limitation is that strict tier-based selection can underutilise the available population or systematically exclude slower participants.

**FedCS — Client Selection for Federated Learning with Heterogeneous Resources, ICC 2019.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://ieeexplore.ieee.org\&sz=32)

IEEE Xplore



FedCS considers resource limitations, computation time and communication conditions when selecting participants.

It is especially relevant when communication capacity is an important bottleneck.

For your system, these two papers provide useful ideas for participant classification and resource-aware selection.

## **5.8 Handling different amounts of local training**

This is another subtle but important problem.

Suppose Node A performs 10 local optimisation steps and Node B performs 100.

Should their updates be weighted identically?

Not necessarily.

FedNova identifies that heterogeneous local work can introduce objective inconsistency when updates are naively aggregated.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc



Its normalisation approach accounts for the number and structure of local optimisation steps.

Similarly:

- **FedProx** introduces a proximal term to limit excessive divergence from the global model, particularly under non-IID data and variable local work.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.mlsys.org\&sz=32)

  proceedings.mlsys.org

- **SCAFFOLD** uses control variates to correct client drift caused by heterogeneous data distributions.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

  proceedings.mlr.press

- **FedOpt** generalises the server-side optimisation step with adaptive methods such as FedAdam and FedYogi.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://flower.ai\&sz=32)

  Flower Framework



This has an important implication for a generic scheduler:

It must record how much actual work each participant performed.

A training budget such as 30 seconds is insufficient metadata on its own.

The worker should ideally report:

- Number of local optimisation steps.
- Number of samples processed.
- Effective local epochs, when meaningful.
- Whether the assigned budget was completed.
- Optimiser and update semantics.

The aggregation algorithm can then decide how to interpret the update.

# **6. Existing frameworks: architecture-level comparison**

This is where the research becomes particularly useful.

There are multiple mature frameworks, but they target somewhat different requirements.

I would divide them into three groups:

1. General-purpose federated learning frameworks.
2. Federated research and benchmarking frameworks.
3. Distributed deep-learning execution frameworks.

The last category is important because you might need to combine it with an FL framework rather than build distributed neural-network execution yourself.

## **6.1 The main federated learning frameworks**

[Flower: A Friendly Federated AI Framework](https://images.openai.com/static-rsc-4/mf9E_fufXTdXETJHNCN0yESdnElvzvocCDvkY_L8e8ujIUBauAcDQrE0LgCnUPZ9xLHtSOUkdi78OhuuGaGdHWuKdG0eWQ9BQ5HonzNAdMDrI34pWUUTLbprRXH6L2JCYCcWRd5u7yuQUo_Z8NTMjIzE6mDAFVCTAY9t7i8g9hM?purpose=inline)

**1. Flower**

Strong general-purpose starting point

Official documentation: v1.44.x documentation series, checked November 2026.

[Official documentation](https://flower.ai/docs/framework/?utm_source=chatgpt.com) · [GitHub repository](https://github.com/flwrlabs/flower?utm_source=chatgpt.com)

Flower is probably the most interesting framework when model-backbone flexibility is important.

Its architecture separates long-running infrastructure from task-specific application code.

**Server side:**

- SuperLink: central communication and coordination.
- SuperExec: launches and manages applications.
- ServerApp: participant selection, configuration and aggregation.

**Client side:**

- SuperNode: persistent client-side agent.
- SuperExec: manages the application lifecycle.
- ClientApp: performs local training and evaluation.

The separation is especially interesting because the application logic does not have to own the network communication and process management itself.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://flower.ai\&sz=32)

Flower Framework+1



Model support

Flower explicitly supports PyTorch, TensorFlow, JAX, Hugging Face Transformers, scikit-learn, XGBoost, MLX, Pandas, LeRobot and other workloads.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://flower.ai\&sz=32)

flower.ai+1



Scheduling and aggregation

Its strategy abstraction supports FedAvg, FedAdam, FedYogi, FedProx, FedMedian, Krum and other strategies. Custom strategies can be implemented.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://flower.ai\&sz=32)

Flower Framework



What matters for us

- Excellent separation between participant infrastructure and ML code.
- Broad framework/backend compatibility.
- Simulation and deployment runtimes.
- Extensible aggregation strategies.
- Client authentication, TLS and audit-related deployment facilities.

Its simulation runtime uses Ray, while the deployment runtime coordinates separate processes over HTTP APIs.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://flower.ai\&sz=32)

Flower Framework



One relevant limitation: the existence of a custom strategy API does not automatically provide an OS-like preemptive training scheduler. That would require additional orchestration and checkpoint functionality.

[NVIDIA FLARE Overview — NVIDIA FLARE 2.4.0 documentation](https://images.openai.com/static-rsc-4/ysnf5ExhtYYuU75qcwhGnwKaNEQA9NwQlRyLtlkAyv7vQPfhKlCMhqkTWS_oqqxuWQ7JhZTq7FA2PTILcGdM7yQjOmC0Ms89ay_AF_Rl0K6p8TJmKE8YL4AOMUjK4jxIPvGSHexDn71fRUfj6CmWBUMufrdPNN_jHDMyXytq-ZA?purpose=inline)

**2. NVIDIA FLARE**

Strong production and HPC reference

Current documentation examined: version 2.9.0.

[Official documentation](https://nvflare.readthedocs.io/en/main/?utm_source=chatgpt.com) · [GitHub repository](https://github.com/NVIDIA/NVFlare?utm_source=chatgpt.com)

FLARE has a layered, multi-process architecture.

Its important components include:

- Controller: coordinates the workflow.
- Executor: runs tasks on participating clients.
- Aggregator: aggregates the returned model updates.
- Filter: applies transformations and processing to exchanged information.
- CellNet: communication infrastructure.

It also separates parent processes from job processes, supporting isolation and fault tolerance.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://nvflare.readthedocs.io\&sz=32)

NVIDIA FLARE 2.9.0 documentation+1



**Particularly interesting scheduling features:**

Its job scheduler considers eligible clients, required resources, mandatory participants and minimum participation requirements.

It can allocate resources, launch separate job processes and manage workflow execution.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://nvflare.readthedocs.io\&sz=32)

NVIDIA FLARE 2.9.0 documentation



An important recent development: FLARE 2.9.0 introduced a Slurm launcher alongside process, Docker and Kubernetes execution targets. It also documents FedAvg large-model training validated up to 72 billion parameters using its model-transfer streaming transport.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://nvflare.readthedocs.io\&sz=32)

NVIDIA FLARE 2.9.0 documentation



**What matters for us:**

- Strong process isolation.
- A mature workflow/executor abstraction.
- Resource-aware job scheduling.
- HPC and enterprise-oriented deployment.
- Security and privacy integration.
- Better reference for the infrastructure side than for inventing a new FL algorithm.

Caveat: its agent-assisted training conversion currently identifies PyTorch, PyTorch Lightning and Hugging Face Trainer projects. That does not imply arbitrary opaque model implementations need no adapter.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://nvflare.readthedocs.io\&sz=32)

NVIDIA FLARE 2.9.0 documentation



[GitHub - APPFL/APPFL: Advanced Privacy-Preserving Federated Learning framework · GitHub](https://images.openai.com/static-rsc-4/2u7m9JZRz4fi71mZrs02YGcNpegI8N5qg_pVr60jtwzOP9Bxk8jUJ_geEVF-PEtpHB84BfLwpwA6ImsnfLIs81ewHaPCn0o3LESsclaZX-g2GE-SF-utdpEwt05B9GgBjXg5WGkC4YVVQWOQthnuxQh9mjMqIewgqJwLVloU3AA?purpose=inline)

**3. APPFL**

Closest direct reference for scheduler research

[Official documentation](https://appfl.ai/?utm_source=chatgpt.com) · [GitHub repository](https://github.com/APPFL/APPFL?utm_source=chatgpt.com) · [Architecture paper](https://arxiv.org/abs/2409.11585?utm_source=chatgpt.com)

APPFL is especially interesting for your proposed architecture because it explicitly separates six components:

1. Aggregator.
2. Scheduler.
3. Trainer.
4. Privacy.
5. Communicator.
6. Compressor.

Each component can be independently customised.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://appfl.ai\&sz=32)

appfl.ai+1



The scheduler is directly positioned between the communicator and aggregator.

It receives completed client models and decides when aggregation should occur.

Its implemented options include:

- Synchronous scheduler.
- Vanilla asynchronous scheduler.
- Compass asynchronous scheduler.

A custom scheduler inherits `BaseScheduler` and implements the scheduling interface.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://appfl.ai\&sz=32)

APPFL documentation+1



Its aggregators include:

- FedAvg.
- FedAvgM.
- FedAdam.
- FedYogi.
- FedAdagrad.
- FedAsync.
- FedBuff.
- FedCompass.

This makes it a particularly good framework for investigating alternative aggregation scheduling strategies.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://appfl.ai\&sz=32)

APPFL documentation



APPFL also supports MPI-based simulations, gRPC, Globus Compute and Ray-based deployments.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://appfl.ai\&sz=32)

appfl.ai+1



**Important limitation:** its documented custom-model path uses user-defined PyTorch modules. Its architectural decomposition is highly reusable, but it does not by itself solve cross-framework opaque-backbone interoperability.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://appfl.ai\&sz=32)

APPFL documentation



[FEDML - Crunchbase Company Profile & Funding](https://images.openai.com/static-rsc-4/9XiITRQqu1R7esBPJN3u9Lwm27LxHJOTvO96D4GS76XP8aZHNGOqPffGg3ISL77A01-tGeJKW9fM5ELjlIqQsZmKm3XXkXYLW9yQhF-2ILk4SQ395w5Br3YUd-PFxSRfdyJWeOF26rJIz9Ik89o4XIJTwovBcaD2l9E3WLVdKnE?purpose=inline)

**4. FedML**

[Documentation](https://fedml-ai.github.io/FedML-Doc/?utm_source=chatgpt.com) · [GitHub repository](https://github.com/FedML-AI/FedML?utm_source=chatgpt.com)

FedML is broader than just federated learning.

Its documented ecosystem includes:

- Cheetah: distributed training.
- Parrot: federated learning simulation.
- Octopus: cross-silo federated learning.
- Beehive: cross-device federated learning.
- MLOps: experiment and deployment infrastructure.

It also exposes lower-level communication backends including MPI, NCCL, MQTT, gRPC and PyTorch RPC.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://fedml-ai.github.io\&sz=32)

Welcome to FedML+1



**What matters for us:** useful for exploring communication abstraction, topology management and the combination of distributed training and federated training.

It is broader in platform scope, but APPFL provides a more direct starting point for customising the precise scheduler/aggregator boundary.

[OpenFL](https://images.openai.com/static-rsc-4/G7sv6PEt0486Kg2hXiNpxu9yLmeRES18wA-tE8N_me0DVDOzhE-yE-OppkJIivTisnO-rW42SMiWXyxQ7FIoLXqVNh6cHIii8msQjRcZIc0rCHcFrFM7q411qRkGolEiI5m066GqDukyteDXhaZv3te1wSTQnrwUnsaG_gfddL4?purpose=inline)

**5. OpenFL**

[Documentation](https://openfl.readthedocs.io/?utm_source=chatgpt.com) · [GitHub repository](https://github.com/securefederatedai/openfl?utm_source=chatgpt.com)

OpenFL has a particularly useful abstraction:

**Aggregator and Collaborator.**

The aggregator receives model updates and creates the global model. Collaborators perform training on local datasets.

Its aggregator uses an internal tensor representation rather than needing to directly understand every ML framework.

Framework adapter plugins convert backend-specific tensors into this representation. PyTorch and TensorFlow adapters are included, and additional adapters can be implemented.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openfl.readthedocs.io\&sz=32)

OpenFL documentation



It also supports custom workflows and task assignment through its Workflow API.

The standard workflow separates:

- Global model validation.
- Local training.
- Local model validation.
- Global aggregation.

[image](https://www.google.com/s2/favicons?domain=https://openfl.readthedocs.io\&sz=32)

OpenFL documentation

**What matters for us:** its internal tensor representation and plugin boundaries are directly relevant to a framework that should not depend on a particular model implementation.

However, tensor conversion is not the same as universal model aggregation.

[Tensorflow color icon in PNG, SVG](https://images.openai.com/static-rsc-4/wvdKFCHR4eJGwxkWoh5fNOjA2peGs92oRZBKAJ5-cO3OSWP-DdlLaLajr81uyuqBN4ZnWLBxtWIFPiyrqoFA0-oNKbhldYzFaB4WatoDZO6AYWDU1HrJr7GbfUZYka3sIWp7IKNmMl8lASa-PR-D7BASI96wvsJk8qoExOYKjvc?purpose=inline)

**6. TensorFlow Federated**

[Official documentation](https://www.tensorflow.org/federated?utm_source=chatgpt.com)

TFF is valuable primarily as an algorithm-composition reference.

It represents FL as composable processes.

One of its architectural patterns separates four operations:

1. `model_weights_distributor`: distribute server weights.
2. `client_work`: produce local model updates.
3. `model_update_aggregator`: aggregate updates.
4. `model_finalizer`: apply the aggregated update to server state.

[image](https://www.google.com/s2/favicons?domain=https://www.tensorflow.org\&sz=32)

TensorFlow+1

Its abstraction is very close to the logical separation we want.

However, it is primarily built around the TensorFlow ecosystem and its federated computation model. It is not the most suitable choice if broad heterogeneous runtime support is the main objective.

[FATE: Federated Machine Learning Framework – Medium](https://images.openai.com/static-rsc-4/tQeBBCUa08_kSztJ0bytVpeQiu4A6KryLcoCCIKavVRPsUMtNDLyw7yt5Iw0oiYzIEO7xjellle7ImsH3hOr46NVBSGV5eFOtJdLGHATirR8oB6dwg-qdaJWNL8IZDrvDoldXYvhF5HEpAjbbNK0s5l3Z438iWnvB-ize6t4mAI?purpose=inline)

**7. FATE**

[Documentation](https://fate.readthedocs.io/?utm_source=chatgpt.com) · [GitHub repository](https://github.com/FederatedAI/FATE?utm_source=chatgpt.com)

FATE is especially relevant to enterprise multi-party federated computing, including vertical FL.

Its FATE-Flow scheduler has several useful system-design concepts:

- Separate job state and resource state.
- Shared persistent state in MySQL.
- Independent scheduler and resource managers.
- Multi-party task-state tracking.
- Restart and rerun support.
- Job priority and task resource allocation.

[image](https://www.google.com/s2/favicons?domain=https://fate-flow.readthedocs.io\&sz=32)

FATE Flow+1

**What matters for us:** persistent state-driven scheduling, job lifecycle management and resource isolation.

It is a stronger reference for enterprise federation and multi-party workflows than for a generic horizontal FL training runtime.

## **6.2 Comparison: what should we actually reuse?**

| Requirement                              | Strong reference |
| ---------------------------------------- | ---------------- |
| Framework-agnostic ML interface          | Flower           |
| Pluggable scheduler and aggregator       | APPFL            |
| HPC and production job orchestration     | NVIDIA FLARE     |
| Process isolation and workflow execution | NVIDIA FLARE     |
| Persistent multiparty job state          | FATE             |
| Internal tensor adapter abstraction      | OpenFL           |
| Composable learning-process abstractions | TFF              |
| General distributed communications       | FedML            |

My assessment is that **APPFL, Flower and NVIDIA FLARE deserve the closest examination**.

Not because one of them completely solves your problem, but because each provides a different piece of the architecture.

A promising combination of architectural ideas would be:

- Flower's separation of persistent infrastructure and short-lived training applications.
- APPFL's independent scheduler and aggregator interfaces.
- FLARE's job lifecycle and resource-management architecture.
- FATE's durable job and task state.
- OpenFL's framework adapter abstraction.

These are architectural references, not components that can necessarily be mixed together directly.

# **7. Distributed training frameworks: a separate layer we should not overlook**

There is a potentially confusing distinction here.

Federated learning answers:

*How can independent data owners contribute to training without centralising their datasets?*

Distributed deep-learning infrastructure answers:

*How can multiple machines cooperate to execute a neural-network training workload efficiently?*

Those are different problems.

A framework like yours may need both.

## **Important distributed-training frameworks**

[AI 加速器 - AWS Trainium 客戶 - AWS](https://images.openai.com/static-rsc-4/r729w9e-t5dANuiQfYCnqFBSD8xIvuVaczP_kQq9jXsbnMux6em41LVLxQItnijJ8yg11VATUgYkRwV9yxUoLbxUz8Ei0UrXW52s01R2I_liCr2c5jy2DzT2SXccrzSW2x6_mCsu2eX-_IceHlP85c29RZdIdNmShf69raRofHQ?purpose=inline)

**PyTorch Distributed**

[Documentation](https://docs.pytorch.org/docs/stable/distributed.html?utm_source=chatgpt.com)

DDP synchronises gradients across replicas. FSDP shards training state and model parameters across workers.

Useful when each participant itself consists of multiple GPUs or machines.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch 2.15 documentation+1



[DeepSpeedの使い方をまとめてみた｜福田 渉  | 日本テクノトレード CEO](https://images.openai.com/static-rsc-4/NPuqeae44cK0OFMP1zv0phlnmoP73qJ9kSTbDaUMZI97yx_WI97c5_pABEFfrDX-nmYE9n-R2oMnmQgJtsjYMisFGTWLCsgKC-pLunElLLwHg-OixuqgBPVKiTPjo7Ixur_4ixBbIVmOrmclGgRtzfjpsrMHgHYrIk6KW6LIiv0?purpose=inline)

**DeepSpeed**

[Documentation](https://www.deepspeed.ai/?utm_source=chatgpt.com)

ZeRO partitions optimizer states, gradients and parameters.

Its stages reduce replicated memory requirements and enable larger models to be trained across devices.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



[Megatron-Core | NVIDIA Developer](https://images.openai.com/static-rsc-4/tICMlLzTiSkCXPryckj-XfFu0XV7IT6fnUrgQ6sswXTYpixnKbBmMrLoC3P7yBKwwZ7RKb5KBkZUQRrGzXLTEkDWy3kcBdqVZ35JjoU3wrYVzNbOZIjV9e4ISo6FMS5tbxbUvlf8niyo_CA2smgnlcaQBV_24TgidM220pkn9gk?purpose=inline)

**Megatron Core**

[Documentation](https://docs.nvidia.com/megatron-core/developer-guide/latest/?utm_source=chatgpt.com)

Supports data, tensor, pipeline, context and expert parallelism.

These techniques are concerned with dividing the computation and memory of a model across multiple devices, including very large GPU clusters.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

Megatron Core



[Easily Debug Ray Applications with Ray Distributed Debugger](https://images.openai.com/static-rsc-4/icZabAUJQqmyZCIZCo6b-_FOaVZmIFHSDjivQcm-bFQgd7hw2p076lpRL9jkwTF8VweGj5IWvCdlGsvGfvOaJnM7_k7brOlxkDyVx0qlVgb1ZcHjYeDdFboAy5MgqpxmqaZZhvCCwtnmui6mmq_cLa-biTCKfSm5SIxlHU3eX2c?purpose=inline)

**Ray Train**

[Documentation](https://docs.ray.io/en/latest/train/?utm_source=chatgpt.com)

Ray Train exposes worker processes, resource scaling configurations and training functions.

Of particular interest are Ray placement groups, which support gang scheduling: reserving all required resources across a group of nodes atomically before a distributed training job begins.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.ray.io\&sz=32)

Ray 2.58.0+1



It also provides worker fault tolerance and checkpoint-based recovery.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.ray.io\&sz=32)

Ray 2.59.0+1



[Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning阅读笔记-CSDN博客](https://images.openai.com/static-rsc-4/1aqaE6DbQaW3Tw_i3EelvDNE8OD9Zi1qHoY4diX2NsNcx2-XW8yKXzn5GnrEi1WnVt4AG51UbCdZCIKtWK3QqNLaMr4KoBiAHtc8YGBtAfAmKuczzMhHsjisa8rHUBDIN9_zN_M6bl7WVceLBbyE9v-7-0gOsIo-4Es2gIh34DQ?purpose=inline)

**Alpa**

[Research paper](https://research.google/pubs/alpa-automating-inter-and-intra-operator-parallelism-for-distributed-deep-learning/?utm_source=chatgpt.com)

Alpa is an important research reference for automatically generating distributed execution plans combining inter-operator and intra-operator parallelism.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://research.google\&sz=32)

Google Research



### **How these frameworks fit into the larger picture**

Suppose four organisations want to train the same large model.

Each organisation has a cluster containing eight GPUs.

We can have:

**Global federated coordinator**

Participant scheduling, versioning and aggregation

**Organisation A**

Local FL agent

8 GPUs · local DDP/FSDP

**Organisation B**

Local FL agent

8 GPUs · local DDP/FSDP

**Organisation C**

Local FL agent

8 GPUs · local DDP/FSDP

**Organisation D**

Local FL agent

8 GPUs · local DDP/FSDP

Each organisation trains locally; only compatible model updates or other agreed contributions cross the federation boundary.

This is a hierarchical architecture:

- Intra-site distributed training: PyTorch DDP, FSDP, DeepSpeed or Megatron.
- Inter-site federated training: Flower, APPFL, FLARE or another FL coordinator.
- Global aggregation: FedAvg, FedBuff, FedCompass or another compatible strategy.

**This distinction matters enormously when the backbone is large.**

Federated learning alone does not distribute one enormous model's parameter memory across unrelated participants. If each participating site cannot accommodate the model, we need model parallelism inside the site, or another explicitly designed split/model-partitioned learning method.

# **8. The black-box backbone problem**

This is arguably the most important architectural constraint in your proposed framework.

You want to support arbitrary model backbones.

For example:

- CNN.
- Vision Transformer.
- Transformer/LLM.
- Reinforcement-learning policy.
- XGBoost.
- Custom research architecture.
- A model implemented in a completely different ML framework.

The orchestrator should not need to know how the model performs forward propagation, backpropagation or optimisation.

However, we need to be very careful about what *black box* means.

## **8.1 There are three possible interpretations of a black-box model**

**Level 1: Completely opaque training application**

The framework invokes:

```
result = model_application.train(task)
```

It receives an output artifact and metrics.

It cannot inspect parameters, gradients or model structure.

Insufficient for universal FedAvg

The framework cannot independently calculate a meaningful average of arbitrary opaque model artifacts.

**Level 2: Opaque model implementation, exposed state interface**

The framework cannot inspect the model's internal computational graph, but the adapter can:

```
parameters = adapter.export_parameters()adapter.load_parameters(parameters)
```

The framework sees a standardised parameter representation.

Recommended baseline

The model can still be implemented in any supported backend.

**Level 3: Explicit optimisation/update interface**

In addition to parameter export/import, the backend can expose:

```
update = adapter.compute_update()adapter.apply_global_update(update)
```

This supports more sophisticated strategies involving gradients, deltas and server-side optimisation.

Most flexible

It also provides the most information to the scheduling and aggregation layers.

The important distinction:

**You can make the orchestration model-agnostic, but you cannot make model aggregation mathematically independent of model semantics.**

For example, suppose two models have different parameter shapes:

\\[ \theta_A\in\mathbb{R}^{100\times20} \\]

\\[ \theta_B\in\mathbb{R}^{200\times20} \\]

There is no direct element-wise averaging operation.

Even equal-shaped models can have parameter symmetries. For instance, two neural networks can represent equivalent functions despite having differently permuted hidden units. Directly averaging their parameters can produce a model with worse behaviour.

Therefore, ordinary FedAvg requires compatible parameter representations, not merely arbitrary files with the same architecture name.

For different architectures, alternatives include:

- Federated distillation using model outputs.
- Shared subnetwork or common-head aggregation.
- Adapter/LoRA aggregation where the shared adapter structure is compatible.
- Explicitly defined representation alignment.
- Split learning or other collaborative training approaches.

These should be treated as separate aggregation strategies, not silently handled as ordinary parameter averaging.

## **8.2 The abstraction I would implement**

I would introduce two independent interfaces.

**A. Model/Training Adapter**

This owns the model-specific operations.

```
class ModelAdapter:    def load_snapshot(self, snapshot):        ...    def train(        self,        local_data,        training_budget,        cancellation_token    ):        ...    def checkpoint(self):        ...    def resume(self, checkpoint):        ...    def export_update(self, base_snapshot):        ...    def evaluate(self, dataset):        ...
```

The orchestration framework only calls this interface.

It does not know whether the underlying implementation uses PyTorch, JAX or something else.

**B. Aggregation Strategy**

This owns the mathematical interpretation of the updates.

```
class AggregationStrategy:    def validate(self, current_model, updates):        ...    def aggregate(        self,        current_model,        updates    ):        ...    def get_strategy_state(self):        ...    def restore_strategy_state(self, state):        ...
```

Possible implementations:

```
FedAvgStrategy
FedAdamStrategy
FedAsyncStrategy
FedBuffStrategy
FedCompassStrategy
FedProxStrategy
CustomAggregationStrategy
```

Notice that training and aggregation are separate.

The scheduler should also be independent of both.

This separation prevents a significant architectural mistake: embedding the scheduler directly into the model training implementation.

## **8.3 The update envelope**

The most important communication abstraction is not simply a serialized model file.

It is an update envelope containing the information required to determine whether the contribution is valid.

For example:

```
UpdateEnvelope = {    "run_id": "...",    "task_id": "...",    "participant_id": "...",    "attempt_id": "...",    "base_model_version": 100,    "model_spec_hash": "...",    "parameter_schema_hash": "...",    "update_type": "parameter_delta",    "payload_reference": "...",    "num_samples": 12000,    "local_steps": 450,    "training_duration": 120.5,    "optimizer_metadata": {},    "metrics": {},    "created_at": "...",    "signature": "..."}
```

The exact metadata depends on the strategy.

For example, `local_steps` is important for FedNova, but not every aggregator uses it.

Similarly, a secure aggregation protocol might prevent the server from inspecting individual update payloads.

The envelope provides a stable protocol between the worker and the orchestration system.

The payload itself can be streamed or stored externally rather than being transmitted as one enormous network message.

## **8.4 Three levels of model compatibility**

I would explicitly distinguish these in the framework:

| Capability            | Required model interface                 | Supported operation             |
| --------------------- | ---------------------------------------- | ------------------------------- |
| Training-only         | `train`, `checkpoint`, `export_artifact` | Execute opaque jobs             |
| Parameter aggregation | `load_parameters`, `export_parameters`   | FedAvg-style strategies         |
| Update aggregation    | `export_gradients` or `export_delta`     | Gradient/delta-based strategies |

This is how you make the framework extensible without promising something technically impossible.

# **9. Designing the actual scheduler**

Now let's combine the ideas from:

- Operating-system scheduling.
- SSP.
- FedBuff.
- FedCompass.
- Oort.
- TiFL.
- Parameter servers.

I would not design a simple FIFO scheduler.

The framework needs a **multi-level, resource-aware, version-aware scheduler**.

## **9.1 First separate the different types of state**

A participant and its training assignment are not the same thing.

For example, a participant could be connected but not currently executing any task.

Another might be executing one task while having additional capacity.

A third could have completed training but not yet uploaded its update.

Represent these separately.

**Participant state**

```
OFFLINE
  |
REGISTERED
  |
AVAILABLE
  |
BUSY
  |
AVAILABLE
```

**Training task state**

```
CREATED
   |
QUEUED
   |
RESERVED
   |
DISPATCHED
   |
RUNNING
   |
CHECKPOINTING
   |
UPDATE_READY
   |
UPLOADING
   |
COMPLETED
```

Additional terminal states:

```
FAILED
EXPIRED
CANCELLED
REJECTED
```

Importantly, `COMPLETED` should not mean that the update has already been incorporated into the global model.

That is a separate lifecycle.

**Update state**

```
RECEIVED
   |
VALIDATING
   |
BUFFERED
   |
AGGREGATING
   |
COMMITTED
```

Or:

```
REJECTED
STALE
DUPLICATE
```

This distinction gives us much better control over failures, retries and observability.

## **9.2 The scheduling pipeline**

\#chatgpt-mermaid-\_r_38i\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_38i\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_38i\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_38i\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_38i\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_38i\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_38i\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_38i\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_38i\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_38i\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_38i\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_38i\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_38i\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_38i\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_38i\_ p{margin:0;}#chatgpt-mermaid-\_r_38i\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_38i\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_38i\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_38i\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_38i\_ .label text,#chatgpt-mermaid-\_r_38i\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_38i\_ .node rect,#chatgpt-mermaid-\_r_38i\_ .node circle,#chatgpt-mermaid-\_r_38i\_ .node ellipse,#chatgpt-mermaid-\_r_38i\_ .node polygon,#chatgpt-mermaid-\_r_38i\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_38i\_ .rough-node .label text,#chatgpt-mermaid-\_r_38i\_ .node .label text,#chatgpt-mermaid-\_r_38i\_ .image-shape .label,#chatgpt-mermaid-\_r_38i\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_38i\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_38i\_ .rough-node .label,#chatgpt-mermaid-\_r_38i\_ .node .label,#chatgpt-mermaid-\_r_38i\_ .image-shape .label,#chatgpt-mermaid-\_r_38i\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_38i\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_38i\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_38i\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_38i\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_38i\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_38i\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_38i\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_38i\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_38i\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_38i\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_38i\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_38i\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_38i\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_38i\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_38i\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_38i\_ .icon-shape,#chatgpt-mermaid-\_r_38i\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_38i\_ .icon-shape p,#chatgpt-mermaid-\_r_38i\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_38i\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_38i\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_38i\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_38i\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_38i\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_38i\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_38i\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_38i\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_38i\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_38i\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_38i\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_38i\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_38i\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_38i\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_38i\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_38i\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_38i\_ .node rect,#chatgpt-mermaid-\_r_38i\_ .node circle,#chatgpt-mermaid-\_r_38i\_ .node ellipse,#chatgpt-mermaid-\_r_38i\_ .node polygon,#chatgpt-mermaid-\_r_38i\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_38i\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_38i\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_38i\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_38i\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_38i\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Federation Job CreatedParticipant RegistryAdmission & ResourceSchedulerParticipant SelectionTraining Task QueueReserve ParticipantResourcesIssue Versioned TrainingLeaseLocal Model TrainingCheckpoint / Export UpdateUpdate Ingress QueueValidate and DeduplicateStaleness / Policy CheckAggregation BufferAggregation StrategyVersioned Model CommitPublish New Model Snapshot

The architecture has a feedback loop.

After aggregation, the updated model becomes available for subsequent tasks.

However, existing jobs are not automatically interrupted.

They continue using their original snapshots unless the chosen training protocol explicitly supports model refresh or restart.

This detail will become important when discussing context switching.

## **9.3 Participant selection: which nodes should receive work?**

A good scheduler should not select a participant based on GPU speed alone.

Consider the following attributes.

| Attribute                | Why it matters                          |
| ------------------------ | --------------------------------------- |
| Compute throughput       | Predict training duration               |
| Available GPU memory     | Check model compatibility               |
| CPU/RAM availability     | Determine whether execution is possible |
| Network throughput       | Estimate download and upload time       |
| Network latency          | Communication overhead                  |
| Availability probability | Estimate completion probability         |
| Failure history          | Determine assignment risk               |
| Data utility             | Estimate contribution to training       |
| Participation history    | Prevent unfair selection                |
| Current model version    | Determine update freshness              |

You could formulate a selection score:

\\[ Score_i = \frac{ U_i\cdot R_i\cdot F_i\cdot D_i }{ T_i^{train}+T_i^{comm}+T_i^{queue}+\epsilon } \\]

Where:

- \\(U_i\\): estimated statistical utility.
- \\(R_i\\): reliability.
- \\(F_i\\): fairness or participation credit.
- \\(D_i\\): suitability under the current staleness policy.
- \\(T_i^{train}\\): predicted training time.
- \\(T_i^{comm}\\): predicted communication time.
- \\(T_i^{queue}\\): predicted queue delay.

This is a proposed composite scoring function, not an existing algorithm with established convergence guarantees.

It borrows the statistical/system utility distinction from Oort, the resource-awareness of FedCS, and the adaptive performance grouping of TiFL.

**Do not permanently select only the highest-scoring nodes.**

That would create selection bias.

Some useful protections are:

- Minimum participation quotas.
- Random exploration.
- Priority aging.
- Per-participant rate limits.
- Minimum data-distribution coverage.
- Fairness credits for under-selected nodes.

For example, if participant A has repeatedly been selected, its relative scheduling priority can decrease until other participants receive opportunities.

This is analogous to fairness mechanisms in CPU and network schedulers.

## **9.4 Assigning work: round-robin is not enough**

Once participants are selected, the framework must decide how much work to assign.

There are several possible forms of training budget:

| Budget type     | Interpretation                            |
| --------------- | ----------------------------------------- |
| Time budget     | Train for a maximum duration              |
| Step budget     | Perform a fixed number of optimizer steps |
| Epoch budget    | Complete a fixed number of local epochs   |
| Sample budget   | Process a defined number of samples       |
| Adaptive budget | Scheduler calculates the amount of work   |

For heterogeneous devices, I would investigate an adaptive step budget.

Suppose the target completion window is \\(T\\).

For participant \\(i\\), estimate training throughput \\(r_i\\) in optimizer steps per second.

Then:

\\[ Q_i = \operatorname{clip} (r_iT,Q\_{\min},Q\_{\max}) \\]

For example:

- Node A: 100 steps/sec.
- Node B: 30 steps/sec.
- Node C: 10 steps/sec.

For a 10-second target window:

\\[ Q_A=1000,\quad Q_B=300,\quad Q_C=100 \\]

This is the basic intuition behind computing-power-aware work allocation.

However, don't blindly maximise training steps.

A participant with non-IID data may drift away from the global objective if it performs too much local optimisation.

That is why FedNova and FedProx become relevant to the scheduler's decisions.

The scheduler should pass the actual workload metadata to the aggregation strategy.

## **9.5 Update scheduling: when should the model actually change?**

This is where the global training policy is selected.

I would support at least four policies.

| Policy                | Behaviour                            | Good starting use case                         |
| --------------------- | ------------------------------------ | ---------------------------------------------- |
| Strict synchronous    | Wait for selected cohort             | Predictable, small cohort                      |
| Deadline synchronous  | Wait until threshold or deadline     | Variable availability                          |
| Fully asynchronous    | Aggregate as updates arrive          | Low-latency updates                            |
| Buffered asynchronous | Aggregate after K updates or timeout | High concurrency and reduced straggler waiting |

The fourth is especially interesting for your problem.

One useful design is:

\\[ \operatorname{CommitTrigger} = \begin{cases} \text{Buffer size}\geq K\\\ \text{OR timeout}\geq W \end{cases} \\]

Where:

- \\(K\\) is the aggregation buffer threshold.
- \\(W\\) is its maximum waiting duration.

This is a proposed extension of buffered aggregation.

A timeout allows aggregation to proceed even when a low participation rate prevents the buffer from filling quickly.

The minimum number of updates required for privacy-preserving aggregation must still be respected.

# **10. Context switching, preemption and handovers**

This is the part where the OS analogy needs the most careful treatment.

An operating system can context-switch between CPU processes relatively cheaply.

But a model training process may hold substantial state:

- Model weights.
- Optimiser states.
- Gradient accumulation buffers.
- Learning-rate scheduler state.
- Random-number generator state.
- AMP/scaler state.
- Data-loader position.
- Dataset sampling state.
- Distributed training state, where applicable.

For example, an Adam optimiser maintains two moving averages for each parameter.

Saving the model weights alone does not preserve the complete optimiser state.

If we stop a participant's training process and later restart it with only the model snapshot, we may not actually be resuming the same training process.

This is an important distinction from conventional CPU context switching.

## **10.1 Three different preemption policies**

**A. Non-preemptive local training**

Once a participant starts a training assignment, it runs until completion, failure or a deadline.

The scheduler only controls when the next assignment begins.

This is the simplest implementation.

**B. Cooperative preemption**

The worker periodically reaches safe points in the training loop.

For example:

```
Forward pass
    |
Backward pass
    |
Optimizer step
    |
Checkpoint-safe boundary
    |
Check cancellation request
    |
Continue or suspend
```

The scheduler can request a pause, and the worker saves its local training state before stopping.

This is probably the best approach for an initial implementation.

**C. Process-level migration**

The system attempts to transfer a running training process to another machine.

This is considerably harder.

A training process may contain GPU state, active kernels, CUDA allocations, open files, local dataset state and device-specific context.

Transferring it to a completely different machine is not equivalent to moving an ordinary task between CPU cores.

I would not make transparent live migration a core requirement.

Instead, use checkpoint-and-resume.

## **10.2 What exactly should a checkpoint preserve?**

I would distinguish two checkpoints.

**Global checkpoint**

```
Global model parameters
Server optimiser state
Aggregation strategy state
Global model version
Training configuration
Aggregation history
```

**Participant checkpoint**

```
Local model state
Local optimiser state
Local scheduler state
RNG states
Data sampler position
Gradient accumulation state
Local training progress
Base model version
```

For model-parallel jobs, checkpointing can involve multiple shards.

Ray Train's distributed checkpointing approach is a useful reference: workers upload their checkpoint shards independently rather than gathering the complete model on one worker.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.ray.io\&sz=32)

Ray 2.60.0



### **The critical insight about handover**

There are two different types of handover.

**Training handover:** pause or restart a particular participant's work.

**Model handover:** distribute a newly committed global model version to participants.

These should be separate mechanisms.

There is an additional federated-learning constraint.

Suppose Hospital A owns a private dataset and is halfway through training.

If Hospital A disconnects, the scheduler cannot simply transfer the unfinished task to Hospital B.

Hospital B does not have Hospital A's training data.

The scheduler can:

- Retry on Hospital A after reconnection.
- Resume from a permitted local checkpoint at Hospital A.
- Mark the assignment failed or expired.
- Select another participant for a new assignment.

It cannot assume that the original participant's training state and data can migrate.

This is one of the reasons federated task scheduling differs from ordinary cluster scheduling.

## **10.3 Leases instead of long-lived locks**

Another concept worth borrowing from distributed systems is the lease.

When a node receives an assignment, it receives a lease with an expiration time.

Conceptually:

```
TrainingLease = {    "task_id": "...",    "participant_id": "...",    "base_version": 100,    "issued_at": "...",    "expires_at": "...",    "lease_epoch": 17}
```

The worker periodically sends a heartbeat.

The coordinator tracks the lease status.

If the participant disappears:

1. Its lease expires.
2. The task is marked as lost or recoverable.
3. Any late result from the expired attempt is checked against the task state.
4. The task may be retried, resumed or discarded.

Use a unique `attempt_id` and a monotonically increasing lease epoch to prevent results from old executions being accepted after a retry.

**The lease should reserve the assignment, not lock the global model.**

This is a particularly useful distinction.

# **11. The authoritative model: design the commit protocol properly**

We have now identified the actual shared resource.

It is the authoritative global model state.

I would design this as a single-writer state transition per model training run, with multiple workers feeding it concurrently.

That does not mean the entire aggregation must execute on one CPU core.

The numerical computation can be distributed or parallelised. The final publication of the new authoritative version needs a well-defined ordering and commit boundary.

## **11.1 Why we need versioning**

Consider:

```
Model v100
   |
   +------ Node A starts training
   |
   +------ Node B starts training
   |
   +------ Node C starts training

Node A finishes
   |
   v
Model v101 published

Node B finishes
   |
   v
Model v102 published

Node C finishes
   |
   v
Model v103 published
```

The critical issue is that all three nodes trained against version 100.

The scheduler must not lose that information.

Every update must identify its base model.

The aggregation strategy then makes the decision:

- Accept.
- Accept with a staleness penalty.
- Buffer.
- Reject as too stale.
- Require retraining.

## **11.2 Use a durable update log**

A robust implementation should avoid relying exclusively on in-memory queues.

I would introduce:

**Model Version Store**

Contains immutable model snapshots.

```
model-v100
model-v101
model-v102
```

**Update Log**

Contains accepted update records.

```
update-A-001
update-B-001
update-C-001
```

**Aggregation State**

Contains information about the buffer and the aggregation operation.

```
buffer_id
included_update_ids
strategy_config
parent_model_version
aggregation_status
```

**Global Model Pointer**

Identifies the currently authoritative model version.

```
current_model_version = 103
```

At aggregation time:

1. Obtain the current global model state.
2. Select a valid set of updates.
3. Apply the configured strategy.
4. Write the candidate model artifact.
5. Commit the new version and its update membership.
6. Atomically advance the authoritative version pointer.
7. Acknowledge the consumed updates.

This resembles a database transaction with a write-ahead log and optimistic concurrency control.

The benefit is that if the aggregator crashes, the system can recover using durable metadata instead of guessing which updates were already applied.

### **An important implementation detail**

Network delivery is naturally prone to retries.

A client may upload an update successfully but fail to receive the acknowledgement.

It may therefore submit the update again.

Do not attempt to guarantee exactly-once network delivery.

Instead, design for:

\\[ \text{At-least-once delivery} + \text{Idempotent update acceptance} \\]

Give each update a globally unique identifier, persist it and reject duplicate application.

Then use an atomic database commit for the global model transition.

This is a much more practical reliability model.

## **11.3 Why this should not be implemented using only a mutex**

A mutex can prevent simultaneous modification within one process.

It does not provide:

- Recovery after a process crash.
- Durable ordering.
- Duplicate detection.
- Replicated coordinator state.
- Model version history.
- Safe retry semantics.
- Atomic publication of model artifacts.

For a serious multi-node system, we need a transactional state-management design.

A possible architecture is:

```
                     Model Training Run
                             |
                    Aggregator Actor
                      (single writer)
                             |
                 Aggregation computation
                             |
                  Candidate model artifact
                             |
               Durable metadata transaction
                             |
                  Atomic version publication
```

Different training runs can have independent aggregation actors.

For an extremely large model, the parameter state and aggregation computation can be sharded, with a version manifest defining the consistent global snapshot.

# **12. Three additional problems that the scheduler cannot solve by itself**

There are three important issues that can make an apparently efficient scheduler produce a poor federated model.

## **12.1 Statistical heterogeneity**

Imagine four organisations training a shared vision model.

- A has mostly indoor images.
- B has mostly outdoor images.
- C has mostly low-light images.
- D has mostly night-time driving images.

Their local data distributions are different.

This is called non-IID data.

A fast scheduler might repeatedly select A and B because they have more available GPUs.

But that might reduce the representation of C and D in the global training process.

This is why scheduling and model optimisation must communicate.

Relevant algorithms:

| Algorithm | What it addresses                            |
| --------- | -------------------------------------------- |
| FedProx   | Limits local deviation from the global model |
| SCAFFOLD  | Corrects client drift                        |
| FedNova   | Accounts for unequal local work              |
| FedOpt    | Changes global server optimisation           |

These algorithms should be configurable independently of the infrastructure wherever their mathematical assumptions permit.

## **12.2 Privacy and security**

Federated learning keeps raw datasets distributed, but that does not automatically guarantee privacy.

Model updates and gradients may themselves reveal information about training data.

Three important security mechanisms are:

**Secure aggregation**

The server receives a combined contribution without necessarily seeing individual client updates.

The foundational paper is Bonawitz et al., *Practical Secure Aggregation for Privacy-Preserving Machine Learning* (CCS 2017).&#x20;

[image](https://www.google.com/s2/favicons?domain=https://research.google\&sz=32)

Google Research



**Differential privacy**

Adds calibrated noise to contributions to provide formal privacy protection.

**Participant and model security**

Requires authentication, authorised jobs, transport security, local policy enforcement and protection against malicious updates.

NVIDIA FLARE's security documentation explicitly discusses data leakage, model poisoning, backdoors, participant authentication and local resource/privacy policies.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://nvflare.readthedocs.io\&sz=32)

NVIDIA FLARE 2.9.0 documentation



There is an important trade-off here:

If secure aggregation prevents the server from seeing individual updates, individual outlier detection becomes more difficult.

For example, a server cannot simply inspect each contribution and reject an obviously malicious update if it only receives an encrypted aggregate.

Therefore, privacy, robust aggregation and update scheduling need to be designed together.

## **12.3 Communication and model size**

Consider a model with one billion parameters.

At FP32:

\\[ 1B\times4\text{ bytes}=4\text{ GB} \\]

Transferring a full model snapshot and a full model update to every participant can become prohibitively expensive.

Potential solutions include:

- FP16/BF16 or other supported lower-precision representations.
- Quantisation.
- Sparsification.
- Compression.
- Low-rank adapters.
- Parameter-efficient fine-tuning.
- Hierarchical aggregation.
- Streaming model transfer.

APPFL provides compression components, while FLARE 2.9.0 documents streaming transfer for large-model training.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://appfl.ai\&sz=32)

appfl.ai+1



This is also why communication scheduling deserves a separate layer.

A participant may have plenty of GPU capacity but very poor upload bandwidth.

It might be beneficial to allocate a smaller training budget or a more compact update format to that participant.

# **13. What type of federation are we actually designing?**

There is another important distinction that determines the entire scheduling policy.

## **Cross-silo versus cross-device**

[Buy Server Racks & Networking Racks in India | Fast Quotes & Custom Builds | Eterna Global Solutions](https://images.openai.com/static-rsc-4/tcz90rsCh9cR3ffh6PU1MS7gWSmhapC58I891i-MvHEb4CO54R4R054tAcIGQ7DILmX9XvFro4_Wg1NFbH084LJ3znG0qS7fvGZzEdy6tWOw8bo5ka6-nHhIhvYuOjPJNppmOucFiPmo8q9jADGcPHu5iSZouCxI6OPYziKv4Qc?purpose=inline)

**Cross-silo FL**

Organisations, laboratories, hospitals or companies

- Relatively small participant population.
- More capable hardware.
- Generally more reliable availability.
- Local GPU clusters are possible.
- Greater emphasis on governance and security.

[A bachelor's degree in Internet of Things is born | Observatory - Institute for the Future of Education](https://images.openai.com/static-rsc-4/h31p2XWg7UFeEMhJqoMTAqa5ptev-W9XDhFX3vt7ssezRN9PhwyMxX4RN0Tka_1q3Xy1zJSOYFd6hZ-D78ZfPLQzZEEwOOzt8yjOMM48bLPQX-tbq6WwuFiJpNZxFsD9XExafOiCw6N5xhoLLxrLLFDi75fCIJG6qZNoAuJUqi8?purpose=inline)

**Cross-device FL**

Phones, IoT devices, vehicles and edge devices

- Potentially millions of participants.
- High availability variability.
- Frequent disconnections.
- Limited resources.
- Strong emphasis on scalable participant selection and dropout tolerance.

These are materially different deployment environments.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.cloud.google.com\&sz=32)

Google Cloud Documentation+1



Your description sounds more naturally aligned with **cross-silo or hybrid cross-silo FL**, where participating nodes have enough computational capability to execute substantial local training workloads.

I would start there.

However, I would design the participant agent so that unreliable edge participants can be supported later without changing the global aggregation protocol.

# **14. Proposed framework architecture**

Now let's combine everything into one architecture.

I would call this a *federated training orchestration runtime* rather than merely a federated learning library.

The distinction matters because the scheduler, resource manager, communication layer and aggregation system are first-class components.

## **14.1 High-level architecture**

\#chatgpt-mermaid-\_r_3av\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_3av\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_3av\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_3av\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_3av\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3av\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_3av\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_3av\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_3av\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_3av\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_3av\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_3av\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3av\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3av\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_3av\_ p{margin:0;}#chatgpt-mermaid-\_r_3av\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3av\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3av\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3av\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_3av\_ .label text,#chatgpt-mermaid-\_r_3av\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3av\_ .node rect,#chatgpt-mermaid-\_r_3av\_ .node circle,#chatgpt-mermaid-\_r_3av\_ .node ellipse,#chatgpt-mermaid-\_r_3av\_ .node polygon,#chatgpt-mermaid-\_r_3av\_ .node path{fill:rgb(9, 23, 44);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_3av\_ .rough-node .label text,#chatgpt-mermaid-\_r_3av\_ .node .label text,#chatgpt-mermaid-\_r_3av\_ .image-shape .label,#chatgpt-mermaid-\_r_3av\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_3av\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_3av\_ .rough-node .label,#chatgpt-mermaid-\_r_3av\_ .node .label,#chatgpt-mermaid-\_r_3av\_ .image-shape .label,#chatgpt-mermaid-\_r_3av\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_3av\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_3av\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3av\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3av\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_3av\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_3av\_ .edgeLabel{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_3av\_ .edgeLabel p{background-color:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_3av\_ .edgeLabel rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_3av\_ .labelBkg{background-color:rgba(0, 0, 0, 0.5);}#chatgpt-mermaid-\_r_3av\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_3av\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3av\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3av\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_3av\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_3av\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_3av\_ .icon-shape,#chatgpt-mermaid-\_r_3av\_ .image-shape{background-color:rgb(0, 0, 0);text-align:center;}#chatgpt-mermaid-\_r_3av\_ .icon-shape p,#chatgpt-mermaid-\_r_3av\_ .image-shape p{background-color:rgb(0, 0, 0);padding:2px;}#chatgpt-mermaid-\_r_3av\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_3av\_ .image-shape .label rect{opacity:0.5;background-color:rgb(0, 0, 0);fill:rgb(0, 0, 0);}#chatgpt-mermaid-\_r_3av\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_3av\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_3av\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_3av\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_3av\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_3av\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_3av\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3av\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_3av\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_3av\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_3av\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_3av\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_3av\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_3av\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_3av\_ .node rect,#chatgpt-mermaid-\_r_3av\_ .node circle,#chatgpt-mermaid-\_r_3av\_ .node ellipse,#chatgpt-mermaid-\_r_3av\_ .node polygon,#chatgpt-mermaid-\_r_3av\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_3av\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_3av\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_3av\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_3av\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_3av\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}UPDATE AND MODEL COORDINATION PLANEPARTICIPANT / EXECUTION PLANECONTROL PLANEUpdate IngressValidation & DeduplicationStaleness ControllerAggregation BufferPluggable AggregationStrategyModel Version StoreDurable Update / Commit LogPersistent Participant AgentLocal Resource ManagerIsolated Training ExecutorModel / Training AdapterLocal Checkpoint StoreFederation ManagerParticipant RegistryResource MonitorAdmission & ParticipantSchedulerDurable Training Task Queue

The architecture has three logical planes.

### **A. Control plane**

Responsible for deciding what should run and where.

Components:

- Federation Manager.
- Participant Registry.
- Resource Monitor.
- Admission Controller.
- Scheduling Policy.
- Task Queue.
- Lease Manager.

This is analogous to a cluster scheduler.

It should not need to understand the internals of the neural network.

### **B. Execution plane**

Responsible for performing local training.

Components:

- Persistent participant agent.
- Local resource manager.
- Training executor.
- Model adapter.
- Checkpoint manager.
- Local dataset access.

This is where user-defined training code executes.

An isolated training process should not have unrestricted access to the coordinator's infrastructure.

### **C. Update and model coordination plane**

Responsible for converting completed work into global model versions.

Components:

- Update ingress.
- Validation and deduplication.
- Version/staleness controller.
- Aggregation buffer.
- Aggregation strategy.
- Model version store.
- Durable commit log.

This plane owns the authoritative model transition.

The three planes should communicate through explicit messages and persisted state rather than direct, tightly coupled calls wherever possible.

# **15. A more detailed scheduling algorithm**

Here is the scheduling policy I would investigate first.

The objective should not be merely maximum training throughput.

It should be:

\\[ \boxed{ \text{Minimise time-to-target-model-quality} } \\]

subject to resource, privacy, fairness and consistency constraints.

This is a more useful objective than maximising the number of completed training jobs.

## **Phase 1 — Participant profiling**

Each participant reports its capabilities.

For example:

```
ParticipantProfile = {    "participant_id": "node_A",    "cpu_cores": 32,    "ram_gb": 128,    "gpu_count": 4,    "gpu_memory_gb": 48,    "network_bandwidth_mbps": 500,    "estimated_steps_per_second": 80,    "availability_probability": 0.96,    "max_concurrent_tasks": 1,    "supported_model_formats": ["..."],}
```

This is an illustrative profile.

The participant reports resource information, but the central scheduler should treat these as potentially inaccurate, not as trusted facts.

The agent maintains the actual local GPU allocation.

## **Phase 2 — Admission control**

Before a participant enters the ready queue:

1. Confirm it is authenticated.
2. Check whether its model adapter is compatible.
3. Check whether sufficient resources are available.
4. Check local privacy and execution policies.
5. Check whether the participant has exceeded concurrency quotas.
6. Check whether the job has sufficient available budget.

Only then should it become eligible.

This is similar to OS admission control and cluster job scheduling.

## **Phase 3 — Participant selection**

Calculate the participant priority using:

- Statistical utility.
- Predicted runtime.
- Communication overhead.
- Availability.
- Fairness credits.
- Previous selection frequency.

Select an appropriate cohort.

Don't necessarily select the globally highest scores. Enforce diversity and fairness constraints.

## **Phase 4 — Work allocation**

Determine the training budget for every selected participant.

For example:

```
Node A: 500 steps
Node B: 250 steps
Node C: 100 steps
```

The budgets depend on estimated throughput and the target completion window.

The aggregation strategy receives the corresponding work metadata.

## **Phase 5 — Dispatch**

Dispatch a training task with:

```
Task = {    "task_id": "...",    "base_model_version": 100,    "training_budget": {        "type": "steps",        "value": 500    },    "deadline": "...",    "lease_id": "...",    "checkpoint_policy": {        "enabled": True    }}
```

The participant downloads or retrieves the immutable model snapshot and begins local training.

## **Phase 6 — Update ingestion**

Completed nodes submit their updates.

The coordinator:

- Verifies the participant.
- Verifies the task and lease.
- Verifies the model specification.
- Checks the payload format.
- Deduplicates the update.
- Measures staleness.
- Applies privacy and security requirements.

A failed validation should not reach aggregation.

## **Phase 7 — Aggregation**

Apply one of the configured update policies:

```
SyncAggregation
AsyncAggregation
BufferedAggregation
CompassAggregation
CustomAggregation
```

The strategy produces a candidate new global model.

## **Phase 8 — Atomic publication**

Commit the new global version.

The scheduler can now distribute that version to future assignments.

This completes one model-state transition, not necessarily one traditional FL round.

# **16. The research gap: what is missing from existing frameworks?**

This is where I think your proposed work becomes more interesting.

We should be careful not to claim that no one has previously worked on distributed scheduling for federated training.

That would be incorrect.

We have:

- Oort for system- and utility-aware participant selection.
- TiFL for performance-based participant grouping.
- FedCS for resource-aware selection.
- FedCompass for adaptive local workload allocation.
- FedBuff for buffered asynchronous aggregation.
- APPFL for pluggable synchronous/asynchronous schedulers.
- FATE for state-driven distributed job scheduling.
- NVIDIA FLARE for process-isolated job orchestration and HPC integration.

There is a substantial prior art base.

However, looking across these systems, I see an interesting architectural opportunity.

## **16.1 Existing work is distributed across different layers**

Consider what each family of approaches primarily addresses:

| Problem                                                    | Existing approach                  |
| ---------------------------------------------------------- | ---------------------------------- |
| Which participants should work?                            | Oort, TiFL, FedCS                  |
| How much work should they perform?                         | FedCompass, FedProx, FedNova       |
| When should their updates be combined?                     | FedAsync, FedBuff                  |
| How do we execute federated workflows?                     | Flower, FLARE, APPFL               |
| How do we maintain durable job state?                      | FATE, FLARE, Flower infrastructure |
| How do we scale the underlying neural-network computation? | DDP, FSDP, DeepSpeed, Megatron     |

What I would investigate is a unified runtime that combines these concerns under an explicit scheduling and consistency model.

## **16.2 The potential research contribution**

I would formulate the proposed system as:

**A resource-aware, preemptible, staleness-controlled scheduling runtime for heterogeneous federated model training.**

Its differentiating features could be:

**1. Model-independent training orchestration**

The scheduler treats the backbone as an adapter-driven application.

**2. Persistent, multi-level scheduling**

It manages job admission, participant selection, local resource allocation and update aggregation independently.

**3. Checkpoint-aware cooperative preemption**

It can request suspension at safe training boundaries and resume from complete local training state.

**4. Version-aware update acceptance**

It tracks the model version against which every local update was computed.

**5. Adaptive aggregation**

It supports buffered, asynchronous and semi-asynchronous policies.

**6. Fair resource allocation**

It balances throughput, statistical utility and participant fairness.

**7. Durable fault recovery**

It uses leases, retry policies, idempotent update ingestion and atomic global model commits.

The important thing is that this should be an extension of known approaches, not a claim that we have invented all the individual mechanisms.

# **17. What should the initial implementation actually contain?**

I would not attempt to implement all these ideas together.

Start with the smallest architecture capable of testing the central hypothesis.

## **Suggested implementation**

**Version 1 — Core runtime**

Build first

| Component         | Initial implementation        |
| ----------------- | ----------------------------- |
| Model interface   | Adapter-based                 |
| Worker            | Persistent participant agent  |
| Local training    | Isolated process              |
| Communication     | gRPC                          |
| Task queue        | Durable database-backed queue |
| Global model      | Immutable snapshots           |
| Aggregation       | FedAvg                        |
| Scheduling        | Resource-aware FIFO/priority  |
| Recovery          | Heartbeats and leases         |
| Update validation | Version and schema checks     |

**Version 2 — Distributed scheduling**

Add:

- Buffered asynchronous aggregation.
- Maximum staleness.
- Adaptive local-step budgets.
- Multiple concurrent training assignments.
- Cooperative checkpoint-based preemption.
- Priority aging and fairness.

  **Version 3 — Research-oriented scheduling**

Add:

- Utility-aware participant selection.
- FedCompass-inspired work allocation.
- Adaptive aggregation windows.
- Statistical heterogeneity handling.
- Secure aggregation and differential privacy.
- Hierarchical aggregation for multi-node clusters.

## **17.1 Baselines for experimentation**

A new scheduling policy needs meaningful comparisons.

I would use:

| Baseline                | Purpose                                       |
| ----------------------- | --------------------------------------------- |
| Synchronous FedAvg      | Correctness and basic performance             |
| Async FedAsync          | Measure staleness effects                     |
| FedBuff                 | Measure buffered asynchronous execution       |
| FedCompass              | Measure computing-power-aware work allocation |
| Oort-inspired selection | Measure participant selection quality         |
| Proposed scheduler      | Evaluate the combined approach                |

For the implementation, **APPFL is an excellent starting research reference** because it already exposes the scheduler and aggregator interfaces.

Flower is another excellent choice if cross-framework support is an immediate priority.

For a production-oriented HPC reference, study NVIDIA FLARE.

You should not necessarily fork all three. First identify which abstraction is missing from each and build a small prototype proving that the proposed policy adds value.

# **18. How to evaluate whether the proposed scheduler is actually better**

This is important because a scheduler can improve hardware utilisation while making model convergence worse.

You need to measure both system performance and ML performance.

## **18.1 System-level metrics**

| Metric                  | What it tells us                            |
| ----------------------- | ------------------------------------------- |
| Training throughput     | Completed local training tasks per second   |
| Update throughput       | Accepted updates per second                 |
| Model commit throughput | Published model versions per unit time      |
| GPU utilisation         | How effectively available compute is used   |
| Queue waiting time      | How long assignments remain unexecuted      |
| Participant utilisation | How effectively participants are utilised   |
| Communication overhead  | Bytes transferred per update                |
| Checkpoint overhead     | Time and bandwidth spent saving state       |
| Recovery time           | Time required to recover after node failure |

## **18.2 ML-level metrics**

| Metric                        | What it tells us                                                    |
| ----------------------------- | ------------------------------------------------------------------- |
| Time-to-accuracy              | Time required to reach a target accuracy                            |
| Final accuracy/loss           | Actual quality of the resulting model                               |
| Convergence stability         | Whether training becomes unstable                                   |
| Update staleness              | Age of the model snapshot used for an update                        |
| Client contribution diversity | Whether the system is favouring a subset                            |
| Non-IID robustness            | Ability to handle heterogeneous data                                |
| Fairness                      | Whether participants receive reasonable participation opportunities |

A useful fairness measure is Jain's fairness index:

\\[ J(x_1,\ldots,x_n) = \frac{(\sum_i x_i)^2} {n\sum_i x_i^2} \\]

Here, \\(x_i\\) can represent the number of training opportunities received by participant \\(i\\).

A value close to one indicates relatively equal participation.

This metric should be interpreted carefully: equal participation is not necessarily optimal when nodes have very different capacities or data contributions.

## **18.3 Suggested experimental scenarios**

I would evaluate at three levels.

**Experiment A — Controlled heterogeneous cluster**

Initial validation

10–20 participants with deliberately different compute speeds.

Test synchronous, asynchronous and buffered aggregation.

Introduce artificial communication delays and participant failures.

**Experiment B — Federated organisation simulation**

Scheduler evaluation

50–100 participants with:

- Different GPU capabilities.
- Different local dataset sizes.
- Non-IID data distributions.
- Different network bandwidth.
- Different availability patterns.

Compare FedBuff, FedCompass and your proposed scheduler.

**Experiment C — Large-scale simulation**

Scalability validation

Simulate 1,000–10,000 participants.

Measure scheduling overhead, queue throughput, update ingestion and coordinator scalability.

Use realistic workload distributions and failure traces rather than assigning all simulated participants identical characteristics.

For this, one particularly useful reference is **FedScale**.

Its paper provides a realistic dataset and scalable runtime for federated learning research.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research



Its published runtime documentation describes a parameter-server-based GPU simulation setup that evaluated aggregation of 1,300 simulated participants using 68 GPUs.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



This is worth studying instead of building your own complete federated simulator immediately.

# **19. Prioritised research reading list**

Rather than reading every FL paper, I would follow this order.

These are the most useful resources for understanding the system you are trying to develop.

## **Priority 1 — Understand the central architecture**

**1. FedBuff — Buffered Asynchronous Aggregation**

Nguyen et al., AISTATS 2022

[Read paper](https://proceedings.mlr.press/v151/nguyen22b.html?utm_source=chatgpt.com)

Understand concurrency, buffers, aggregation and secure aggregation.

**2. FedCompass**

Li et al., ICLR 2024

[Read paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a9f3457fa97f106f1756885237787789-Abstract-Conference.html?utm_source=chatgpt.com)

Understand compute-aware scheduling and adaptive local work.

**3. Oort**

Lai et al., OSDI 2021

[Read paper](https://www.usenix.org/conference/osdi21/presentation/lai?utm_source=chatgpt.com)

Understand participant selection using statistical and system utility.

## **Priority 2 — Understand distributed consistency**

**4. Stale Synchronous Parallel Parameter Server**

Ho et al., NeurIPS 2013

[Read paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4230489/?utm_source=chatgpt.com)

Understand bounded staleness, logical clocks and consistency.

**5. DistBelief — Large Scale Distributed Deep Networks**

Dean et al., NeurIPS 2012

[Read paper](https://papers.neurips.cc/paper/4687-large-scale-distributed-deep-networks?utm_source=chatgpt.com)

Understand asynchronous parameter servers and Downpour SGD.

**6. Hogwild!**

Recht et al., NeurIPS 2011

[Read paper](https://proceedings.neurips.cc/paper/2011/hash/218a0aefd1d1a4be65601cc6ddc1520e-Abstract.html?utm_source=chatgpt.com)

Understand when locks can be avoided and why sparse-update assumptions matter.

## **Priority 3 — Understand FL convergence**

**7. FedNova**

[Read paper](https://proceedings.neurips.cc/paper_files/paper/2020/hash/564127c03caab942e503ee6f810f54fd-Abstract.html?utm_source=chatgpt.com)

**8. FedProx**

[Read paper](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html?utm_source=chatgpt.com)

**9. SCAFFOLD**

[Read paper](https://proceedings.mlr.press/v119/karimireddy20a.html?utm_source=chatgpt.com)

These three will help prevent you from treating a scheduler's allocation of work as independent of optimisation correctness.

## **Priority 4 — Understand actual implementations**

**10. APPFL architecture**

[Read paper](https://arxiv.org/abs/2409.11585?utm_source=chatgpt.com) · [Documentation](https://appfl.ai/en/latest/?utm_source=chatgpt.com)

**11. Flower architecture**

[Read architecture](https://flower.ai/docs/framework/1.40/en/explanation-flower-architecture.html?utm_source=chatgpt.com) · [Source repository](https://github.com/flwrlabs/flower?utm_source=chatgpt.com)

**12. NVIDIA FLARE architecture**

[Read architecture](https://nvflare.readthedocs.io/en/main/system_architecture/system_architecture.html?utm_source=chatgpt.com) · [Version 2.9 developments](https://nvflare.readthedocs.io/en/main/release_notes/flare_290.html?utm_source=chatgpt.com)

**13. OpenFL component architecture**

[Read architecture](https://openfl.readthedocs.io/en/latest/developer_guide/structure/components.html?utm_source=chatgpt.com)

# **20. My final architectural recommendation**

After looking at these different fields, I would make five decisions before beginning implementation.

## **Decision 1: Do not use the global model as a long-lived critical section**

Use immutable global model snapshots.

Participants train independent copies concurrently.

Only the authoritative model transition needs controlled commit semantics.

## **Decision 2: Separate training scheduling from aggregation scheduling**

Have at least:

- A training task queue.
- A participant/resource scheduler.
- An update ingress queue.
- An aggregation buffer.

The participant scheduler controls execution.

The aggregation scheduler controls changes to global state.

## **Decision 3: Use a version-aware buffered asynchronous architecture as the initial target**

I would begin with:

\\[ \boxed{ \text{Resource-aware selection} + \text{FedCompass-inspired work allocation} + \text{FedBuff-style aggregation} } \\]

Add a maximum staleness policy.

This is a proposed combination of established ideas, not a claim that it already has the convergence guarantees of either paper individually. The interaction must be evaluated mathematically and experimentally.

## **Decision 4: Make preemption cooperative, not transparent**

Start by supporting:

- Training-step boundaries.
- Checkpoint requests.
- Lease expiry.
- Resume from local checkpoints.
- Safe cancellation.

Do not start with arbitrary GPU process migration.

## **Decision 5: Define the model compatibility contract before writing the scheduler**

Without this, you will eventually find yourself implementing model-specific assumptions throughout the infrastructure.

A model can be opaque internally, but the training and aggregation interfaces must expose enough information to produce mathematically meaningful global updates.

## **21. The bigger picture: where I think the project should be positioned**

There are three possible directions:

| Direction                           | Primary focus                                                                              | Main existing references |
| ----------------------------------- | ------------------------------------------------------------------------------------------ | ------------------------ |
| Federated learning framework        | Algorithms and aggregation                                                                 | Flower, APPFL, TFF       |
| Federated distributed runtime       | Job scheduling, resource allocation, fault tolerance                                       | FLARE, FATE, FedML       |
| Federated training operating system | Unified execution, scheduling, preemption, model-state consistency and resource management | Combination of the above |

I find the third direction the most interesting research problem.

The idea is not to build another library implementing FedAvg.

It is to build an execution runtime that treats federated model training as a managed, distributed computational resource.

The analogy is not that a neural network behaves like a CPU process.

It is that **a federated training workload has execution state, resource requirements, ownership constraints, scheduling decisions, consistency requirements and recovery semantics** — all problems that operating systems and distributed systems have studied extensively.

The framework should use those established ideas while respecting the fundamentally different mathematical behaviour of neural-network optimisation.

### **One final distinction I would preserve throughout the project**

**What is shared?**

A logical global model and its version history.

**What is independent?**

Local training execution and private datasets.

**What is scheduled?**

Participants, work budgets, resource allocations and update processing.

**What needs consistency?**

The global model's authoritative state transitions.

**What needs recovery?**

Local training state, task assignments, update delivery and model publication.

**My recommendation:** begin by studying APPFL's scheduler/aggregator implementation, FedCompass and FedBuff together. They are the closest existing references to the actual scheduling question. Then study FLARE's job lifecycle and Flower's runtime separation for the underlying execution architecture.

One important research caveat: this is an architecture and literature survey based on official framework documentation and primary research publications, not a line-by-line audit of every repository's current implementation. Before selecting a codebase to extend, its repository activity, licensing, actual scheduler implementation and current deployment limitations should be checked separately.

The most useful next research deliverable would be a component-level design specification for this proposed runtime, including interfaces, data structures, state transitions, scheduling pseudocode and the precise boundaries between model execution and model-state commits.
