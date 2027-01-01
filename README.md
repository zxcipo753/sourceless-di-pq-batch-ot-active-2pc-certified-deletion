# Sourceless Device-Independent Post-Quantum Batch Oblivious Transfer, Active Two-Party and Multiparty Computation, and Bilateral Non-Malleable Certified Deletion in General Operator Algebras

Qian Peng and Peiwei Wu · January 1, 2027 · v1.2.1

[First release](https://doi.org/10.5281/zenodo.25856595) · [Concept DOI](https://doi.org/10.5281/zenodo.25856594) · [Source repository](https://github.com/zxcipo753/sourceless-di-pq-batch-ot-active-2pc-certified-deletion)

## Reading the release

`main.pdf` is the typeset paper in the compiled distribution. `main.tex` contains the manuscript and bibliography in one file. `verify.py` runs the finite checks independently of the paper build.

The protocols use trusted private classical controllers, fresh coins, isolated quantum laboratories and timed authenticated classical links. The controllers need no promise about the source. The statistical results allow arbitrary normal states in commuting von Neumann algebras, including type III algebras, without a dimension bound or a tracial approximation.

## Two-party transfer, computation and deletion

- **Sections 1–4** develop the classical setup, public-key encryption with everlasting certified deletion, verification procedures and ordered operator estimates.
- **Sections 5–7** give batch string OT, protection of public traffic and active two-party computation with abort from one offline batch. A receiver gets one whole string per pair. Against a corrupt physical receiver efficient through certification, the comparison is statistical with unrestricted later observation. Against a corrupt physical sender, the comparison is computational through the final test. Reversing a bit call preserves these physical roles.
- **Sections 8–9** show that under the purification and completion hypotheses both statistical errors cannot vanish with small delivery error. A separate option lets the receiver certify erasure of both alternatives before delivery and receive the actual openings without a message output. The holder's opt-in uses its permitted view. No additional qualification gets access to the chosen plaintext.

### Three bilateral guarantees in Sections 10–14

1. **Statistical erasure privacy (B1).** Fix the marked directions $S$ before execution. Both nominations remain in the same prior, with $M_j^0=M_j^1$ for $j\notin S$. Only marked payloads are replaced by zeros in simulation. Keep branches where no marked Read key was sent, including interruptions. At the honest issuer's erasure decision the comparison retains the true opening, residual systems and original event mass, even if a final signature never arrives.
2. **Computational public integrity (B16–B18).** Non-malleability covers the exact endorsed classical record, including the peer's final signature. Designate the honest issuing instances and authenticate their roots. The bound averages over fresh keys sampled in the experiment. It need not hold conditional on each realized key. Presentations and record lengths are polynomially bounded, and conflicting openings require exhibited witnesses. A presented Erase receipt incurs the additional public integrity error. It cannot prove final packet arrival, private behavior, or erasure after Read.
3. **Private recognition.** A local fingerprint uses $O(\lambda)$ bits per completed record. Even with unbounded computation the error is at most $QN_{\rm rec}2^{-\lambda}$ for $Q$ adaptive presentations of length at most $N_{\rm rec}$, both polynomially bounded.

## Active multiparty computation

Section 15 specifies one stand-alone execution for $k\ge 3$ parties. A nonempty static coalition of up to $k-1$ parties may stop early or submit one input vector, receive only its prescribed outputs and suppress any subset of honest output lists. Each delivered list is whole. With no corruption, the service delivers all results or allows a common abort determined causally by the input-free setup history on the supplied joint state. The simulator has no direct access to honest input registers. The abort can inherit correlations with those inputs from the initial state. This convention also applies to two honest controllers in Sections 6–7.

Honest-to-honest sends arrive unchanged by their deadlines. The synchronized guard schedule preserves inactive slots, failure flags and intervening partial traffic. Input-free preprocessing ends before the first application input registration. There is no fairness, adaptive-corruption, UC or multiparty deletion guarantee.

| Result | What the simulator can do | Sections |
| --- | --- | --- |
| A | Replace the pads on all honest edges jointly, even with one measurement per lab across all peers and rushing on public links. | 16–18 |
| B | Simulate the circuit statistically and straight-line with ideal pairwise bit OT, including multiplication with two corrupt owners. | 19–22 |
| C | Use one random OT batch per edge on rushing links. For serial one-bit coins only, retain dephasing copies and run the full finite reversible response and its adjoint on all touched wires, including private work. No outside interaction occurs during the move. | 23–25 |
| D | Simulate straight-line when one global exchange freezes the dephased corrupt vector $f$ and its residual block before fresh honest contributions can influence either. The simulator reads all of $f$, including addresses and omissions, before constructing honest envelopes. Ordinary endpoints have no advance access. | 26 |

No laboratory is rewound. The two-party proof also uses a two-bit challenge. Its commitment matrix $D$ is separate from Theorem D. Section 27 proves $2\delta+2\epsilon_S+\epsilon_T\ge 1/2$ for classical plain-model OT with rushing. The bound assumes a single forward black-box sender simulator that an ordinary receiver can run through pair submission without special access. The delivery test reads a passive reference copy of the choice, which the simulator cannot access.

[Batra, Chen, Jain and Zhang, §7, Corollary 21](https://arxiv.org/abs/2610.01421v3) already give device-independent computation with abort. The comparison here concerns joint public-link pads and the simulation interfaces in C and D. The single-link proof adapts Part I of [Peng and Wu v2.0.0](https://doi.org/10.5281/zenodo.25856018). The [concept DOI](https://doi.org/10.5281/zenodo.25855272) also links to [v2.1.0](https://doi.org/10.5281/zenodo.25858541).

Computational results assume plain decisional LWE against non-uniform QPT circuits with arbitrary polynomial-qubit advice independent of each fresh instance. All fresh-instance processing through the tested comparison must fit this circuit model, including public verification for receipt integrity. Stops and selected events retain their original probability.

## Running the checks

Use Python 3.8 or newer with assertions enabled. The program uses only the standard library and requires no network or input files. From the release directory run

```sh
OMP_NUM_THREADS=1 python3 -I -B -W error verify.py
```

| Groups | Finite examples | Manuscript |
| --- | --- | --- |
| 1–7 | Transfer margins, conversions, products, packets and aborts | (1)–(14), §7 |
| 8–9 | Erasure coupling and zero-syndrome budgets | (15)–(17), (D12) |
| 10–13, 20, 24–27, 37–38 | Sampling, ordered products, moments and filters, with additional companion examples | (D1)–(D10), (6)–(7) |
| 14–19, 21–23, 28–36 | Supplementary and legacy examples. Group 14 uses a seven-bit quotient, separate from the current greedy code. | §28 |
| 39–46 | Paths, openings, fingerprints and exact receipts, including mixed commands, stops and late presentations | (B2)–(B19), §§11–13 |
| 47–51 | Square game, splitting, repetition, joint extraction and scale | (M1)–(M9) |
| 52–59 | Registration, checked products, two AND gates and an XOR, refresh and selective delivery | (M10)–(M13), §§19–21 |
| 60–66 | OT conversion, rounding, convolution, forcing, missing submissions and resource caps | (M14)–(M18) |
| 67–68 | Frozen-vector translation and one ordered contribution with one output for each nonempty honest set and destination | (M17), (M13) |

All 68 groups are deterministic. Group 50 checks the scale illustration in (M8). Even $k=3$, $b=1$ and $\lambda=128$ give about $2.895\times10^{79}$ square positions per edge, before budgeting full compiler traffic. Group 57 retains a partial last action and the next failed guard. Group 59 samples a fixed control pattern. Group 67 assumes the freeze order. These examples do not prove security, the LWE assumption, asymptotic bounds or claims about arbitrary normal instruments.

## Citation and licenses

See `CITATION.cff` for the preferred preprint citation and `LICENSE` for terms. The manuscript is licensed under CC BY 4.0 and the verification program under the MIT License.

[Contact Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

## AI Disclosure

Qian Peng and Peiwei Wu conceived the research program, formulated the algorithmic framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
