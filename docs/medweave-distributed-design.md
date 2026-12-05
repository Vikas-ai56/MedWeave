# MedWeave — Geo-Distributed Design and Completion Plan

Status: design (planning only). Replaces the four-laptop plan with a deployment across several AWS regions.

---

## Contents

1. Background and goals
2. What changes when nodes are in different regions
3. Topology
4. System layers
5. Leader election and failover
6. Training: roles, placement and concurrency
7. Failures during training, including data loss
8. Distributed inference
9. Federated learning algorithms
10. How the design meets the 8 principles
11. Known problems and their fixes
12. Roadmap
13. Completion checklist
14. Open decisions
15. Limitations and claims to avoid

---

## 1. Background and goals

### 1.1 What MedWeave is today
- A split-learning system for a 9-class colorectal histology tile classifier.
- Each hospital keeps its **private input layers (Head)** and **output layers (Tail)**, so its raw images and labels never leave it.
- The **shared middle layers (Backbone)** are trained by a compute peer, which only sees noisy intermediate activations.
- Training currently runs **one hospital at a time** in a fixed ring order.
- The system is **client-server**: one fixed host runs the federated-learning orchestrator, the session coordinator and a relay that forwards all activations. If that host dies, the session ends, and a restart begins again from the first turn.
- **There is no inference path.** The project only trains.

### 1.2 Weaknesses found in the current design
- **A failed turn isn't atomic.** A hospital's private layers are saved before the shared model commits, so a failed turn can leave them one step ahead of the shared model.
- **Duplicate or unexpected messages abort the turn** instead of being safely ignored.
- **Every tensor makes two hops** through the relay, and every message opens a new encrypted connection.
- **Data volume is high.** One training turn moves roughly 2.25 GB of activations and gradients, and the relay doubles that on the wire.
- **Nothing is measured.** No latency, availability or throughput figures are recorded for the distributed behaviour.

### 1.3 Goals for the next phase
- Deploy across **four AWS regions**, one hospital per region, plus a small witness node in a fifth region.
- **No fixed coordinator.** Every node runs the same software and any node can become the elected leader.
- Meet and **measure** all eight principles: horizontal scalability, vertical scalability, reliability, availability, efficiency, concurrency, priority and load balancing.
- **Add distributed inference** with priority handling across several deployed models.
- Allow **several federated-learning algorithms** as interchangeable, comparable strategies.
- Keep the original single-coordinator system working, as the **baseline** for every comparison.

---

## 2. What changes when nodes are in different regions

| Factor | Effect on the design |
|---|---|
| Round trip between regions of roughly 50–250 ms | Every batch exchange between owner and compute provider pays it. Timeouts, deadlines and peer choice must all be based on measured latency. |
| A region is a failure domain | A whole hospital can disappear at once, so the design must keep going without it. |
| Partitions and gray failures | Links can be cut, slow or lossy. Failure detection must tell "slow" from "dead". |
| Clocks differ across regions | Never order events by wall-clock time. Use election terms and log positions; wall clocks are for measurement only. |
| Sending data between regions costs money | Compression, choosing nearby peers and fewer bytes become cost requirements, not just speed improvements. |
| Each region is a separate jurisdiction | Data residency is part of the design: raw data and private layers stay in their home region. |

---

## 3. Topology

```
            Region A                     Region B
        ┌───────────────┐            ┌───────────────┐
        │ Hospital A    │◄──────────►│ Hospital B    │
        │ data          │            │ data          │
        │ private layers│            │ private layers│
        │ voter         │            │ voter         │
        │ serving       │            │ serving       │
        └──────┬────────┘            └──────┬────────┘
               │      ┌──────────────┐      │
               ├─────►│ Witness      │◄─────┤
               │      │ (5th region, │      │
               │      │ votes only,  │      │
               │      │ no data)     │      │
        ┌──────┴────────┐└────────────┘┌─────┴─────────┐
        │ Hospital C    │◄────────────►│ Hospital D    │
        │ Region C      │              │ Region D      │
        └───────────────┘              └───────────────┘

  Control traffic:  elected leader ⇄ all voters (small messages)
  Training data:    data owner ⇄ the compute provider chosen for that turn
  Inference:        users ⇄ their own hospital's region
```

**Why there's a witness.** With four voters, a 2–2 split leaves no majority, so training stops everywhere and only one failure can be tolerated. A fifth voter in a fifth region solves both problems:
- **Two failures can now be tolerated**, because 3 of 5 voters is still a majority.
- **A 2–2 split between the hospitals no longer freezes coordination.** The side that can reach the witness still has a majority.

The witness holds no data and no model, and does no training or serving. It only stores the coordination log and votes. **It never becomes leader.**

---

## 4. System layers

### Layer 1: Membership and failure detection
- Every node sends regular heartbeats to every other node and keeps a live table of round-trip times between regions.
- **Suspicion adapts to each link.** Each link's normal jitter is learned, and a node is suspected only when its silence is unusual for that link. A fixed timeout would falsely flag far, jittery links.
- **Gray-failure detection.** Nodes are judged on actual progress (batch rate, request completions), not only on heartbeats. A node that answers heartbeats but works far below its normal rate is marked **degraded**.

### Layer 2: Coordination (elected leader and shared log)
- The nodes elect a leader through majority-based consensus.
- **All shared decisions are entries in a replicated log.** That covers members, session settings, turn assignments, commits, aborts, evaluations, releases and session status. An entry counts only once a majority has stored it.
- **The leader coordinates and never relays data.** It only assigns work and records outcomes. Training tensors and inference traffic never pass through it.
- **Timing is tuned for long distances.** Heartbeats are slower and election timeouts longer than on a local network. Before starting an election a node checks whether it could win (pre-vote), and a leader that loses contact with its majority steps down.
- **Fencing.** Every instruction carries the current election term, and any message from an older term is rejected.

### Layer 3: Model state
- **The shared model is a chain of numbered, unchangeable versions**, each identified by a fingerprint (hash) of its contents.
- **A new version's file is copied to a majority before its commit is written** to the log, so a committed version always exists somewhere.
- **Version rule.** A new version is accepted only if it was built on a version the active policy allows. In strict mode that means the latest version; in buffered mode, a version within the staleness limit. Rejections are recorded identically on every node.
- **Algorithm state is part of the model state.** Server momentum, adaptive estimates and correction terms are versioned and replicated with the model, so a leader failover can't silently reset them.
- **Private layers are saved in two steps.** During a turn they're held as provisional. They become permanent only when the log shows the turn committed; otherwise they're discarded. This fixes the atomicity weakness in §1.2.
- **Catching up.** A node that rejoins replays the log and fetches missing versions from the **nearest** node that has them.

### Layer 4: Training data path
- **Direct, encrypted connections between data owner and compute provider** (both sides authenticate), with no relay. Connections stay open and are reused.
- **Sequence numbers on every batch exchange.** A duplicate gets the stored answer without training twice, and an out-of-order or old-attempt message is rejected.
- **Retries adapt to each link.** Each link's latency is tracked and timeouts follow it, retries back off with random spacing, and a turn that keeps failing is handed to another provider.
- **A few batches in flight at once** to hide the round-trip time. Each batch in flight adds a little staleness, so the depth is configurable and its effect on accuracy is measured.
- **Compression:** half-precision numbers, scaled first so small gradients don't round to zero, with noise added before compressing. Fewer, larger messages.

### Layer 5: Inference
See §8.

---

## 5. Leader election and failover

### 5.1 How the leader is chosen
- Time is divided into numbered **terms**, and each term has at most one leader.
- Every node starts as a follower and expects heartbeats from the leader.
- A follower that hears nothing for a **randomised** timeout becomes a candidate. It moves to the next term, votes for itself and asks the others for their vote.
- Each node gives **one vote per term**, and only to a candidate whose log is at least as complete as its own. So whoever wins already holds every committed decision.
- A candidate needs a **majority (3 of 5)**. If votes split, everyone retries after a new random wait.
- **Why not "highest ID wins" or "most powerful machine wins":** those rules crown two leaders during a partition. Two majorities of the same five voters always share a node, so majority voting can't.

### 5.2 Choosing a good leader, not just a valid one
Each node gets a **leadership preference score**:
- **Centrality:** low round-trip time to the nearest majority. This matters most, because every commit waits for that majority.
- **Stability:** uptime and recent failure history.
- **Spare capacity:** a node that's busy computing or serving heavily makes a worse leader.

The preferred node gets a shorter election timeout, so it usually wins. If another node wins, it **hands leadership** to the preferred node once things are stable. The witness never leads.

### 5.3 When the leader goes down
1. **Detection.** Followers stop receiving heartbeats, measured against each link's own timeout. Detection takes a few seconds.
2. **Election** runs as in §5.1. The new leader is guaranteed to hold every committed decision.
3. **The new leader establishes authority** by committing an empty entry.
4. **It rebuilds session state from the log:** the current round, finished turns, in-flight turns and the latest release.
5. **It resolves each in-flight turn:**
   - **Owner and provider both alive and working:** it **adopts** the turn and nothing is redone. Training data never went through the leader, so batches kept flowing during the election. Only the final commit had to wait.
   - **Either side gone, or the state is unclear:** it **aborts and reassigns** the turn from the same model version, or from the last paired checkpoint (§7.3).
   - **The old leader committed but didn't confirm:** the log shows the commit, so a resend is answered with "already committed" and nothing is applied twice.
6. **When the old leader returns,** it sees a higher term and becomes a follower. Anything it sends under its old term is rejected.

**Unaffected throughout:** inference in every region, and batch exchanges already in progress.

### 5.4 Harder cases
| Case | Outcome |
|---|---|
| The leader's region is cut off but still running | It can't reach a majority, so it steps down. The majority side elects a new leader, and the cut-off side catches up when the link heals. |
| The leader and one other node fail together | Three voters remain, which is still a majority, so a new leader is elected. |
| A 2–2 split between hospitals | The side with the witness keeps a majority and continues. The other side pauses training but keeps serving inference. |
| Three or more voters lost | No majority. Training pauses until enough voters return; inference continues everywhere it can. |

---

## 6. Training: roles, placement and concurrency

### 6.1 Separating data ownership from computation
| Role | Who can fill it | Work |
|---|---|---|
| **Data owner** | Only the hospital holding the data | Private input and output layers (light), labels, loss |
| **Compute provider** | Any node with capacity, **including the owner itself** | Shared middle layers (the heavy part) |

- If the owner has enough capacity, it computes the middle layers **locally**. That's the best case: no long-distance traffic, and no activations leave the hospital.
- The work is offloaded only when the owner lacks capacity. Offloading is a **resource decision**, not a fixed rule.

### 6.2 Choosing providers by resources
- Every node continuously advertises its capacity: CPU and GPU, memory, current training and serving load, and measured throughput on the shared layers.
- For each owner, the scheduler estimates time per batch on every candidate: compute time at current load, plus round trip, plus transfer time.
- **It picks the fastest candidate that meets the rules** (enough memory, acceptable trust level, not overloaded).
- **A weak node isn't chosen.** For example, if Hospital 3 is too weak to train for Hospital 2, someone else is chosen.
- **A provider that degrades mid-turn** is noticed through its progress rate, and the turn moves to another provider from the last paired checkpoint.
- **If no provider is free,** the turn waits with priority that rises over time. A hospital with useful data is **never dropped** for lack of compute.
- **A weak data owner** gets a **smaller work budget**, not exclusion. Its update records how much work it represents, so the merge weights it fairly.
- A provider can serve **several owners at once** within its capacity budget.

### 6.3 All hospitals train at the same time
- One hospital at a time is the **baseline**, not the target.
- In each round, **every available hospital trains at once**, all starting from the same model version, each with its own provider.
- Work budgets are **sized to capacity**, so all pairs finish at about the same time.
- Finished updates go into an **aggregation buffer**. The leader commits a new version when enough updates have arrived or a deadline passes.
- A **stale update** (built on an older version) is down-weighted by its age, or rejected beyond a staleness limit.
- Round time goes from the **sum** of all turns to roughly the **slowest** one.

---

## 7. Failures during training, including data loss

### 7.1 What can be lost and where it lives
| Asset | Where it lives | If one hospital is lost |
|---|---|---|
| Shared model (all versions) | Copied to a majority before commit | **Not lost**; training continues |
| Coordination log | Majority of voters | **Not lost** |
| That hospital's private layers | Only that hospital | Lost **unless the hospital has its own backup** |
| That hospital's raw data | Only that hospital | Lost to the federation. By design, nobody else ever had a copy. |
| The in-progress turn | Owner and provider memory | Lost, but never committed, so no damage |

### 7.2 Recovery cases
**Case A: the node crashes and its disk survives (the common case).**
1. The leader aborts the in-flight turn. Provisional private layers are discarded, and the shared model is unchanged.
2. The round **continues without that hospital**. Its turn is postponed and evaluation marks it "missing this round".
3. When it returns, it catches up the log and missing versions from the nearest node, settles its provisional saves against the log, and **rejoins at the next round boundary**.

**Case B: the disk is lost (private layers and/or data gone).**
1. **The federation is unharmed.** The remaining hospitals continue, and the hospital is removed through the log after a grace period.
2. **Backup policy:** after every committed turn, each hospital backs up its private layers, encrypted, to **storage it owns in its own region**, and it holds the keys.
3. **With a backup:** restore, catch up, rejoin.
4. **No backup, but the raw data can be restored from the hospital's own systems:** **re-onboard.** Freeze the latest released shared model, train fresh private layers locally, then rejoin. This is fast because the shared layers are already trained.
5. **Raw data permanently gone:** the hospital leaves training and can't serve inference. Its earlier contribution **stays inside the shared model**; removing it would need machine unlearning, which is out of scope.

### 7.3 Losing less work in long turns
- **Paired mid-turn checkpoints:** every few batches, owner and provider both save their state at the same batch number. The provider's checkpoint is also copied to one other node.
- A replacement resumes from the last paired checkpoint, not from zero.
- The checkpoint interval is tunable: more checkpoint traffic means less lost work.

### 7.4 When the compute provider dies
The owner's data is unaffected. The turn moves to the next-best provider, starting from the last paired checkpoint or from the start version. The owner discards any batches the new provider never received.

### 7.5 When the network separates owner and provider while both are alive
The turn moves to a provider the owner can still reach, resuming from the last paired checkpoint.

---

## 8. Distributed inference

### 8.1 What "multiple models" means
- With one shared model there are already **four deployed models**: the shared middle layers plus each hospital's private layers.
- Each has **several releases**: current, previous (for rollback) and new candidates.
- Later there will be **other tasks or architectures**, such as other tissue types or segmentation.
- A **model registry**, kept in the shared log, records for each model its task, versions, release status, which hospitals have private layers for it, its resource footprint, and its service targets.

### 8.2 How requests are distributed
| Stage | Where it runs | Why |
|---|---|---|
| Input layers | Always at the user's home hospital | The raw image never leaves |
| **Shared middle layers** | **Pooled across all nodes**: local by default, otherwise any node with capacity | Heavy, and the same for every hospital, so this compute can be shared |
| Output layers | Always at the home hospital | The prediction never leaves |

**Request flow:**
1. A user's request goes to their **home region's gateway**.
2. The router looks up the model and version, checks local load, and picks a plan:
   - **All local** (the normal case).
   - **Split:** input layers local, noisy intermediate data to the **least-loaded nearby node** for the middle layers, output layers local.
   - **Another replica of the same hospital** in a second availability zone in the region.
3. **Inference changes no state, so retries are safe.** A slow or failed remote node triggers a retry or a parallel second attempt, capped at a small share of traffic.

### 8.3 Which version is served
- Only **released** versions are served. After each round's evaluation, the leader records a release.
- Nodes load a release in the background and **switch in one step**, so no response mixes versions.
- Every response states the **model version and the node that served it**.
- The previous release is kept for **instant rollback**.

### 8.4 Model placement and rollout
- **Popular models** stay loaded on every node, with more replicas where demand is high.
- **Rarely used models** load on request. Their first-request delay is known, so they're only offered to classes that can tolerate it.
- **Gradual rollout:** a new release goes to research traffic first, then routine traffic, then **urgent traffic last**, with automatic rollback if accuracy or latency gets worse.

### 8.5 Request priority: two levels
**Level 1: clinical urgency (decides first)**

| Class | Example | Deadline target | Rules |
|---|---|---|---|
| **Urgent** | Surgeon waiting on a frozen section during an operation | Sub-second | Strict front of the queue, but **volume-capped** so it can't starve the rest. Requests beyond the cap are handled as routine but keep their deadline. Never sent to another region unless the round trip fits the deadline. May run on two nodes in parallel when slow. |
| **Routine** | Diagnostic biopsy worklist | About a second | Earliest deadline first. May use the pooled middle-layer stage on other nodes. |
| **Batch or research** | Re-scoring an archive | Tens of seconds or more | Uses spare capacity only. Refused first under overload. Never offloaded. |
| **Training** | Background turns | — | Lowest priority on a shared node. Yields between batches when inference is waiting, but keeps a guaranteed minimum share. |

**Level 2: fairness between models and hospitals within each class**
- Each model and each hospital gets a **weighted share** of capacity plus a **reserved minimum**. A flood of requests for one model can't starve another model's users at the same urgency.
- Unused share is lent out and taken back when demand returns.

**Inside the queue:**
- **Ordering by slack:** the deadline minus the expected service time on that particular model.
- **Rising priority over time** as a deadline approaches, so nothing waits forever.
- **Grouping requests** for the same model and version. How long the queue waits to fill a group depends on the class: zero for urgent, a few milliseconds for routine, longer for batch.
- **Refusing early:** if the expected wait already exceeds the deadline, the user gets an immediate "busy, retry after X".
- **Order of dropping work under overload:** batch first, then routine requests over their model's share, then routine within its share. **Urgent within its cap is never dropped.**

**Who sets the priority.** The hospital's clinical system tags each request. The user's credentials set the **highest class they're allowed**. The system may raise a request's priority as its deadline nears, but never beyond what the user is permitted.

### 8.6 Inference during failures
| Failure | Behaviour |
|---|---|
| A remote node fails mid-request | Retry elsewhere or finish locally; the user sees a little extra latency |
| No leader, or a partition | Every region keeps serving its **last release**. Serving never waits for coordination. |
| One serving replica down | The other replica in the same region takes over (needs replicas in two availability zones) |
| The home region is down | That hospital's users can't be served, because its private layers live only there. Stated as a limit. |

### 8.7 Scaling inference
- **Horizontally:** add serving replicas **inside a hospital's own region**, across availability zones, behind a regional load balancer. They're in the same trust boundary, so holding that hospital's private layers is fine.
- **Pooling:** the middle-layer stage is shared across all hospitals' nodes.
- **Vertically:** more cores per node, and larger groups of requests processed together.

---

## 9. Federated learning algorithms

### 9.1 What kind of system this is
MedWeave is a **hybrid of split learning and federated learning**:
- **Shared middle layers:** trained by split learning and, when hospitals train in parallel, **averaged across hospitals**. This is the **SplitFed** pattern. Training one hospital at a time is plain split learning.
- **Private input and output layers:** never averaged. That makes it **personalised FL**, closest to **FedPer, FedRep and LG-FedAvg**.

Every algorithm has to be read as "what does it do to the shared layers, and what does it do to the private layers?"

### 9.2 Where algorithms plug in
| Decision point | What it decides | Algorithm families |
|---|---|---|
| 1. Participant selection | Which hospitals train this round, and which providers they use | Oort, TiFL, FedCS, Power-of-Choice |
| 2. Work allocation | How much each hospital trains | FedCompass |
| 3. Local optimisation | Controlling drift between hospitals with different data | FedProx, SCAFFOLD, MOON |
| 4. Aggregation | How parallel updates are merged | FedAvg, FedNova, FedAdam, FedYogi, FedAvgM |
| 5. Commit timing | When a merge becomes a version | Synchronous, FedAsync, FedBuff |
| 6. Robustness and privacy | Defending against bad updates, limiting leakage | Norm clipping, trimmed mean, median, Krum, secure aggregation, DP-FedAvg |
| 7. Personalisation | What's private and what's shared | FedPer, FedRep, LG-FedAvg, Ditto |

Each decision point is a **pluggable policy**, fixed for a whole training session and recorded in the log when the session starts.

### 9.3 Notes on each family
- **FedAvg** (weighted by sample count): the baseline merge. It's correct only when all updates start from the same version.
- **FedNova:** needed once work budgets vary. It normalises each update by the local work behind it. Without it, capacity-sized budgets bias the model toward hospitals with strong hardware.
- **FedAdam, FedYogi, FedAvgM:** adaptive or momentum steps on the leader, often faster on non-IID data. Their state has to be replicated.
- **Synchronous rounds:** simplest and most accurate, but stalled by the slowest hospital and by failures.
- **FedAsync:** commits on every arrival, weighted by staleness. Fast, but noisy with only four hospitals.
- **FedBuff:** commits after enough updates or a deadline. It handles failures and slow hospitals without stalling.
- **FedCompass:** sizes each budget to measured throughput so everyone finishes together. Use it with FedNova.
- **Oort, TiFL, FedCS:** matter less with four hospitals, where usually all of them take part. They're useful for **choosing the compute provider** and for scaling to more hospitals. They must include fairness so fast hospitals don't dominate.
- **FedProx:** keeps the shared layers from drifting far from their starting version. Cheap, with no extra communication.
- **SCAFFOLD:** corrects drift with correction terms on both the hospital side and the leader side. Stronger, but it doubles the state to store and replicate.
- **MOON:** keeps local and global representations in agreement. A natural fit on the shared layers' output.
- **FedPer, FedRep:** already how MedWeave works. FedRep's head-only training phase is the **re-onboarding procedure** in §7.2.
- **Ditto:** a personal model regularised toward the global one, useful if a hospital's private layers drift too far.
- **Robust aggregation (Krum, median, trimmed mean):** weak with only four participants. Use update-size clipping, structure and version checks, and an outlier hold instead.
- **Secure aggregation:** with four participants the aggregate still reveals a lot, and it conflicts with outlier checks. **Designed only.**
- **DP-FedAvg:** formal privacy at a cost in accuracy. A separate, measured experiment.

### 9.4 How the algorithm choice affects the distributed-systems design
1. **Leader-side strategy state** (momentum, adaptive estimates, correction terms) is part of the replicated model state.
2. **Hospital-side strategy state** (such as SCAFFOLD's hospital-side correction terms) is private state. It follows the same two-step saving and backup rules as the private layers.
3. **Every update carries metadata:** its starting version, sample count, local steps, whether its budget was completed, and any strategy-specific fields.
4. **The commit rule depends on the timing policy:** strict for synchronous rounds, within a staleness limit and weighted by age for buffered or asynchronous ones.
5. **Failover depends on the timing policy.** In buffered mode, updates are logged before they're acknowledged, so a new leader can rebuild the buffer.
6. **The strategy can't change mid-session,** so a new leader can't switch algorithms partway through.

### 9.5 Default stack and experiments
| Decision point | Default | Experiments |
|---|---|---|
| Training mode | Parallel (SplitFed-style) | One-at-a-time split learning as the baseline |
| Commit timing | FedBuff with deadline and staleness limit | Synchronous; FedAsync |
| Work allocation | FedCompass | Equal budgets |
| Aggregation | FedAvg with FedNova normalisation | FedAdam, FedYogi |
| Drift control | FedProx | SCAFFOLD, MOON |
| Selection | All hospitals; providers chosen by speed and latency; fairness | Oort-style with more hospitals |
| Personalisation | Private layers (FedPer/FedRep) | Partly shared input layers; Ditto |
| Robustness | Update-size clipping and outlier hold | Trimmed mean |
| Privacy | Existing activation noise | DP-FedAvg; secure aggregation designed only |

Every experiment uses the same data split, seeds and fault schedule. Report:
- time to reach target accuracy;
- final accuracy **per hospital**;
- bytes and cost per epoch;
- how far training slows and accuracy drops under failures.

---

## 10. How the design meets the 8 principles

| Principle | How the design achieves it | Evidence to collect |
|---|---|---|
| **Availability** | Elected leader; 5 voters tolerate 2 failures; inference continues without a majority; serving replicas within each region | Recovery time after killing the leader in each region; % of requests answered within deadline under a scripted series of failures |
| **Reliability** | Shared log; two-step saving of private layers; abort-and-retry; paired checkpoints; sequence numbers; fencing; backups | Training finishes despite failures; model fingerprints match a fault-free run |
| **Concurrency** | All hospitals train in parallel; buffered commits; a version rule for concurrent submissions; many concurrent inference users | Race test: correct winners and identical copies; speed-up from parallel training and its accuracy cost |
| **Horizontal scalability** | Hospitals join at round boundaries; more serving replicas per region; pooled middle-layer stage | Requests/sec within deadline versus replica count; round time versus number of hospitals |
| **Vertical scalability** | More cores and threads per node; larger request groups | Throughput versus instance size, stated honestly: the model is small |
| **Efficiency** | Direct owner–provider path; nearest provider; local compute when possible; batches in flight; compression; reused connections | Bytes, time and cost per epoch, before and after |
| **Priority** | Urgency classes with caps; slack ordering; rising priority; fair shares between models; refusing early; order for dropping work | Latency per class at 0.5×, 1× and 2× load; urgent latency stays flat |
| **Load balancing** | Resource- and latency-aware provider choice; least-loaded routing for inference; regional load balancers | How traffic shifts when one region is deliberately slowed |

---

## 11. Known problems and their fixes

| # | Problem | Fix |
|---|---|---|
| 1 | False failovers from network jitter | Suspicion tuned per link, pre-vote, longer timeouts |
| 2 | A far-away leader slows every commit | Leader preference toward the most central region, then handover |
| 3 | An even number of voters freezes during a split | The witness voter |
| 4 | An old leader comes back and issues commands | Fencing by term |
| 5 | A region that's slow but alive (gray failure) | Watch progress rates; route training and inference around it |
| 6 | A whole region is lost | Its turns are postponed and the others continue; its inference is down unless it has replicas in another availability zone |
| 7 | Retries produce duplicates | Retried delivery where each message only takes effect once (sequence numbers, attempt IDs) |
| 8 | Mismatched state after a crash | The log decides what's real; provisional saves are settled against it |
| 9 | Transfer bills between regions | Compression, near providers, local compute, reporting cost per epoch |
| 10 | Clock skew corrupts measurements | Measure from one observer process; never compare timestamps across regions |
| 11 | Training slows inference on a shared node | Reserved serving capacity; training yields; a guaranteed share for training |
| 12 | Version mix-ups during a model swap | Switch in one step; tag every response with its version; keep a rollback |
| 13 | Postponed turns bias the model | Track participation and evaluate per hospital; fairness in selection |
| 14 | Traffic over the public internet | Mutual TLS, private links between regions, encryption at rest |
| 15 | Privacy leakage through activations and gradients | Noise; run real attacks (§13.8); claim nothing unproven |
| 16 | Hard to debug across regions | IDs that follow each turn, batch or request; one failure timeline |
| 17 | Unsafe membership changes | One change at a time through the log, at round boundaries |
| 18 | A poisoned or broken update | Structure and version checks, size clipping, outlier hold |
| 19 | A bad release | Gradual rollout with automatic rollback |
| 20 | Algorithm state lost on failover | Replicated with the model state |

---

## 12. Roadmap

1. **Groundwork:** private connectivity between regions, node identities and certificates, measuring latency and bandwidth between all regions, the observability layer, a fault-injection toolkit. Measure the network first, because every timeout and deadline depends on it.
2. **Coordination layer:** election, the shared log, the witness, leader preference and handover, rebuilding state from the log.
3. **Model state:** the version chain, copying versions before commit, two-step saving of private layers, catching up, backups.
4. **Training over long distances:** direct path and choosing nearby providers, ignoring duplicates, then batches in flight and compression, then parallel training with buffered commits and the default algorithm stack.
5. **Inference:** registry, releases and switching, the stage-split pipeline and router, priority scheduling, offloading to nearby regions, serving replicas within each region, gradual rollout.
6. **Hardening:** work through every problem in §11 with deliberate fault injection until each one has a demonstrated fix.
7. **Evaluation:** the experiments for the eight principles and the algorithm comparisons, against the original single-coordinator baseline.

---

## 13. Completion checklist

★ = needed for the project to count as complete. Unmarked = makes it stronger.

### 13.1 Foundations and specification
- ★ Update the project specification for the distributed, leaderless design.
- ★ Written system model: failure types, trust assumptions, number of failures tolerated.
- ★ A decision record for every major choice, with the alternatives rejected.
- ★ Message contracts between components, versioned.
- A shared glossary.

### 13.2 Infrastructure and deployment
- ★ Repeatable setup and teardown scripts for every region.
- ★ Private connectivity between regions; firewall rules; only the gateways public.
- ★ Service discovery by name, so a replaced VM rejoins cleanly.
- ★ The witness node in a fifth region.
- A global entry point routing users to their home region.
- Mixed instance types across regions, for real hardware differences.
- Container images built once and signed, deployed identically everywhere.
- Cost controls: budget alerts, automatic shutdown when idle, tracking of transfer costs.

### 13.3 Upgrades and versioning
- ★ Rolling upgrades while the cluster keeps running, so nodes on different versions must work together.
- ★ Protocol version reported between nodes; incompatible nodes rejected cleanly.
- Safe changes to the log format across upgrades.
- Configuration changes applied through the shared log.

### 13.4 Coordination and consistency
- ★ Election, shared log, witness.
- ★ Fencing, pre-vote, leader stepping down when it loses its majority.
- ★ Leader preference and handover.
- ★ Membership changes one at a time.
- Log compaction and snapshots.
- Every read says whether it shows committed or locally cached state.

### 13.5 Training system
- ★ Owner and provider roles separated; providers chosen by resources.
- ★ Parallel training with buffered commits, capacity-sized budgets, normalised merging, drift control.
- ★ Paired mid-turn checkpoints, resuming, handing work to another provider.
- ★ Turn-level atomicity between private layers and the shared model.
- ★ Algorithm state replicated with the model.
- Session lifecycle: start, pause, resume, cancel, change settings between rounds.
- Several training jobs at once, with admission and quotas.
- Federated hyperparameter handling: learning-rate schedules, early stopping on federated validation.
- Reproducibility checked by model fingerprints.

### 13.6 Inference system
- ★ Model registry, releases, switching in one step, rollback.
- ★ Stage-split pipeline and router.
- ★ Two-level priority, refusing early, order for dropping work.
- ★ Serving replicas within each region, across availability zones.
- Gradual rollout and shadow testing with automatic rollback.
- Model placement driven by demand.
- Input validation: type, size and resolution limits; corrupted images rejected.
- Rate limiting and abuse protection on public gateways.
- Resumable batch-inference jobs that use spare capacity only.

### 13.7 Model quality and clinical safety
- ★ Evaluation per hospital and per class, with confusion matrices.
- ★ Baselines: centralised training (upper bound), each hospital alone (lower bound), the original single-coordinator system.
- ★ Calibration: reported confidence matches real accuracy.
- ★ Uncertainty and abstention: "not confident, refer to a pathologist".
- Out-of-distribution detection (wrong tissue, blur, unusual stain).
- Explanation heatmaps.
- Drift monitoring in production, per hospital.
- Pathologist corrections fed back as new labelled data.
- A model card for every release.
- Human clinical sign-off, or a quorum of reviewers, before release.

### 13.8 Privacy
- ★ Written threat model for the compute provider, the leader, other hospitals and inference users.
- ★ Run real attacks (reconstructing images from activations, inferring labels from gradients) and report how much the noise protects.
- Privacy-budget accounting if formal differential privacy is added.
- Testing for leakage through inference (membership inference, extracting a hospital's private layers).
- Machine unlearning plan and an honest statement of its limits.
- Data residency map: what lives in which region and jurisdiction.

### 13.9 Security
- ★ Distributed trust: certificate authorities per hospital, cross-trusted, or one jointly controlled by the consortium.
- ★ Certificate rotation and immediate revocation.
- ★ Role-based access for clinicians, hospital admins, consortium admins and auditors.
- ★ Tamper-evident, replicated audit trail.
- Secrets in a secrets service, never in images or configuration files.
- Encryption at rest, with each hospital holding its own keys.
- Update validation against poisoning.
- Dependency and image scanning; pinned versions.

### 13.10 Data management
- ★ Realistic non-IID split across hospitals (class balance, stain differences).
- ★ Agreed data standard (input size, colour handling, labels, preprocessing), checked when a hospital joins.
- ★ Test data defined: held-out sets per hospital plus an external set no one trains on.
- Stain normalisation done locally, compared with leaving it out.
- Data versioning per session.
- Data quality checks: label noise, duplicates, corrupted tiles.

### 13.11 Observability and operations
- ★ Node metrics: role, term, log position, progress, queue depths, latency per class, bytes.
- ★ Tracing across regions, with one ID per turn, batch or request.
- ★ Failure timeline: fault, detection, election, recovery, first successful action.
- ★ A service-level target for each principle, with alerts.
- Runbooks for every failure scenario.
- Backup and restore drills: destroy a node, rebuild it from backups, and time it.
- Soak tests running for several days.

### 13.12 Testing and verification
- ★ Simulated-network tests of coordination under thousands of random failure and partition schedules: never more than one leader per term, committed state never lost.
- ★ Consistency checking of recorded histories, in the style of Jepsen.
- ★ Fault-injection campaigns on the real cluster: kill a node, slow a link, drop packets, partition, crash mid-commit, fill a disk, skew a clock.
- ★ Equivalence: the fault-free distributed run matches a single-process run.
- Load tests at 0.5×, 1×, 2× and 5× capacity, and with more hospitals.
- Rolling-upgrade tests while training and serving.

### 13.13 User-facing interfaces
- ★ Clinician interface: upload a tile; see the prediction, confidence, explanation, model version and a refer flag.
- ★ Consortium admin console: health, members, sessions, releases, approvals.
- Hospital admin view: its own data status, contribution, model metrics, backups.
- Fault-injection controls in the dashboard for demos.

### 13.14 Governance and fairness across hospitals
- Onboarding and offboarding: identity, certificates, data compatibility, a warm start on private layers.
- Contribution accounting, for example by how accuracy changes without a hospital.
- Fairness reporting: participation and accuracy per hospital.
- Decision rights for starting training, changing algorithms, releasing and removing members, ideally by quorum.

### 13.15 Evaluation and reporting
- ★ An experiment for each principle, repeated several times with the spread reported.
- ★ The FL algorithm comparison.
- ★ A limitations section (§15).
- ★ Final report, architecture document, results document, demo video.
- Viva preparation: safety arguments, failure walkthroughs, privacy limits, algorithm trade-offs.
- A paper write-up, if the evaluation is rigorous.

### 13.16 Team process
- ★ One owner per area, with clear boundaries agreed up front.
- ★ Regular full integration on the multi-region cluster.
- Code review and a shared definition of done: tested, documented, measured.

---

## 14. Open decisions

1. **Witness node:** a fifth small VM in a fifth region (recommended), or accept tolerating only one failure.
2. **Consensus:** a proven consensus implementation, or a self-written one for learning value.
3. **Parallel training:** a core research goal needing accuracy evidence, or a stretch goal.
4. **Inference replicas:** extra VMs per region for horizontal scaling and availability within each region, or one node per region with the limits stated.
5. **Federated-learning orchestrator role:** baseline only (recommended), or kept in the distributed path.
6. **Partly shared input layers:** keep the private layers fully private, or share some of the input layers to help new hospitals.
7. **Formal differential privacy:** include it as a measured experiment, or leave it out of scope.
8. **Who approves releases:** a single clinical reviewer, or a quorum across hospitals.

---

## 15. Limitations and claims to avoid

- **Tolerates up to two voter failures** (with the witness), not "any failure".
- **Not resistant to malicious nodes.** The trust model is honest-but-curious.
- **No formal privacy guarantee** unless differential privacy is added and accounted for. Noise on activations doesn't stop gradients from revealing labels to the compute provider.
- **Inference inputs are protected only in the sense that raw images aren't sent.** Intermediate data might be invertible, and no claim is made beyond what the attack experiments show.
- **Losing a region takes down that hospital's inference** unless it has serving replicas in another availability zone.
- **A hospital's past contribution can't be removed** from the shared model without unlearning.
- **Delivery is "at least once", with each message taking effect once.** Don't claim "exactly-once delivery".
- **Duplicates and reordering are handled at the message level.** Packet-level problems are TCP's job.
- **Availability results hold only for the stated fault schedule.** Don't present them as "nines" or extrapolate to real deployments.
- **Not a medical device.** Urgent, routine and batch are a scheduling demonstration on a public benchmark dataset.
- **Anything designed but not built and measured is labelled "designed only".**
