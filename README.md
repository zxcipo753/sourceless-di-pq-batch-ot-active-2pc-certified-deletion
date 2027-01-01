# Sourceless Device-Independent Post-Quantum Batch Oblivious Transfer, Active Two-Party and Multiparty Computation, and Bilateral Non-Malleable Certified Deletion in General Operator Algebras

Qian Peng and Peiwei Wu · January 1, 2027 · v1.2.0

[First release](https://doi.org/10.5281/zenodo.25856595) · [Concept DOI](https://doi.org/10.5281/zenodo.25856594) · [Source repository](https://github.com/zxcipo753/sourceless-di-pq-batch-ot-active-2pc-certified-deletion)

## Reading the release

`main.pdf` is the typeset paper in the compiled distribution. `main.tex` contains the manuscript and bibliography in one file. `verify.py` runs the finite checks independently of the paper build.

The protocols use trusted private classical controllers, fresh coins, isolated quantum laboratories and timed authenticated classical links. The controllers need no promise about the source. The statistical results allow arbitrary normal states in commuting von Neumann algebras, including type III algebras, without a dimension bound or a tracial approximation.

## Two-party transfer, computation and deletion

- **Sections 1–4** develop the classical setup, public-key encryption with everlasting certified deletion, verification procedures and ordered operator estimates.
- **Sections 5–7** give batch string OT, protection of public traffic and active two-party computation with abort from one offline batch. A receiver gets one whole string per pair. Against a corrupt physical receiver efficient through certification, the comparison is statistical with unrestricted later observation. Against a corrupt physical sender, the comparison is computational through the final test. Reversing a bit call preserves these physical roles.
- **Sections 8–9** prove an entropy bound on bilateral everlasting privacy at successful delivery. A separate option lets the receiver certify erasure of both alternatives before delivery and receive the actual openings without a message output.
- **Sections 10–14** give bilateral non-malleable certified deletion. Each holder can read or erase independently. Privacy starts at the honest issuer's erasure decision, even if the last signature never arrives. The comparison retains the true opening, the residual systems and the probability of the event. Public integrity covers the exact classical record, including the last signature, relative to an authentic verification key. A local check uses $O(\lambda)$ private bits per completed record and has error at most $QN_{\rm rec}2^{-\lambda}$ for $Q$ adaptive presentations of length at most $N_{\rm rec}$. Two tight bounds explain the need for authentic identity information and the limits of a fixed preliminary key.

## Active multiparty computation

Section 15 specifies one stand-alone execution for $k\ge 3$ parties. A static coalition of up to $k-1$ parties may stop early or submit one input vector, receive only its prescribed outputs and suppress any subset of honest output lists. Each delivered list is whole. There is no fairness, adaptive-corruption or UC guarantee. Theorem C does not by itself claim $k$-party certified deletion.

| Result | What the simulator can do | Sections |
| --- | --- | --- |
| A | Replace the pads on all honest edges jointly, even with one measurement per lab across all peers and rushing on public links. | 16–18 |
| B | Simulate the circuit statistically and straight-line with ideal pairwise bit OT, including multiplication with two corrupt owners. | 19–22 |
| C | Use one random OT batch per edge on ordinary rushing links. Bounded Watrous rewinding is confined to finite response circuits for serial one-bit classical coin flips. No quantum lab is rewound. | 23–25 |
| D | Simulate straight-line throughout if one global synchronous exchange fixes every corrupt contribution, address and omission before any honest envelope becomes visible to the coalition or anyone who can inform it. | 26 |

Section 27 proves $2\delta+2\epsilon_S+\epsilon_T\ge 1/2$ for classical plain-model OT with rushing. The bound assumes a universal forward black-box sender simulator that an ordinary receiver can run up to pair submission without special access. It leaves other straight-line simulation models open.

Computational results assume plain decisional LWE against non-uniform QPT circuits with arbitrary polynomial-qubit advice independent of each fresh instance. All fresh-instance processing through the tested comparison must fit this circuit model, including public verification for receipt integrity. Stops and selected events retain their original probability.

## Running the checks

Use Python 3.8 or newer with assertions enabled. The program uses only the standard library and requires no network or input files. From the release directory run

```sh
OMP_NUM_THREADS=1 python3 -I -B -W error ./verify.py
```

| Groups | Coverage |
| --- | --- |
| 1–9 | Directional transfer, circuit evaluation, aborts and erasure budgets |
| 10–38 | Sampling, Walsh identities, ordered histories, filters and related encryption calculations |
| 39–46 | Bilateral privacy, delayed openings, fingerprints and two-way receipt checks |
| 47–51 | Square and CHSH tests, commutant splitting, repetition, resampling and extraction |
| 52–59 | Registration, multiplication, output shares and selective delivery |
| 60–66 | OT conversion, rounding, convolution, forcing, event masses and resource bounds |
| 67–68 | Global exchange and three-party output distributions for every nonempty honest set |

Section 28 explains the scope of these examples. Passing the checks does not prove asymptotic security, LWE hardness or claims about arbitrary normal instruments.

## Citation and licenses

See `CITATION.cff` for the preferred preprint citation and `LICENSE` for terms. The manuscript is licensed under CC BY 4.0 and the verification program under the MIT License.

[Contact Qian Peng](mailto:qianpeng@student.unimelb.edu.au)
