# Sourceless Device-Independent Post-Quantum Batch Oblivious Transfer, Active Two-Party Computation, and Bilateral Non-Malleable Certified Deletion in General Operator Algebras

Qian Peng and Peiwei Wu · January 1, 2027 · v1.1.0

[Zenodo concept DOI 10.5281/zenodo.25856594](https://doi.org/10.5281/zenodo.25856594) · [Source repository](https://github.com/zxcipo753/sourceless-di-pq-batch-ot-active-2pc-certified-deletion)

Alice offers Bob pairs of strings. In the batch transfer Bob can obtain one whole string per pair. In the delivery-or-erasure protocol he may instead certify erasure of both alternatives for the whole batch. Erasure precedes delivery. The certificate does not establish that a previously delivered output has been forgotten.

## Bilateral deletion

Alice and Bob can also send one file each. Bob may erase Alice's file while Alice reads Bob's. Each issuer releases the same decryption material on either successful branch. A complete receipt records the exact commands, evidence, openings and signatures in both directions. Privacy starts when an honest issuer accepts erasure and decides to open, even if the last signature never arrives.

| Question | Guarantee | Conditions |
| --- | --- | --- |
| What can a public reader attribute to a party? | Integrity covers the complete classical transcript, including the peer's last signature. | The reader needs that party's authentic verification key. Plain decisional LWE applies through the tested presentation and verification. There is no registration authority or trusted public setup. |
| What can be learned about an honestly issued, erased payload? | Statistical privacy includes the true opening and residual systems. The bound retains the event probability. | Arbitrary normal processing is allowed throughout in commuting von Neumann algebras, including type III algebras and non-Connes-embeddable finite factors, without finite-dimensional or tracial approximation. |
| How can a party recognize its own completed record later? | A local check uses $O(\lambda)$ private bits per record after unbounded later computation. | For $Q$ adaptive presentations of length at most $N$, the false-acceptance probability is at most $Q N 2^{-\lambda}$. |

The protocol assumes isolated laboratories, trusted private classical controllers, fresh coins and authenticated classical links. It allows abort. A receipt proves issuance of the endorsements without guaranteeing delivery of the last packet. General sourceless active multiparty computation for three or more parties remains open.

## Reading the paper

- Sections 1–4 give the classical setup, public-key encryption with certified deletion, verification procedures and ordered operator estimates.
- Sections 5–7 develop directional batch OT, protection of public classical traffic and active two-party evaluation with abort. After certification, simulation for a corrupt physical Bob is statistical. The comparison for a corrupt physical Alice is computational. Section 7.4 distinguishes the straight-line simulation in the ideal bit-OT hybrid from the physical instantiation.
- Sections 8–9 give the entropy obstruction at delivery and the alternative of erasing an entire batch with a private decision by the verifier.
- Sections 10–11 define the bilateral experiments and the signed receipt protocol. Sections 12–13 prove deletion privacy, public integrity, local verification and correctness. Section 13.2 separates an actual release decision from a later public presentation.
- Section 14 proves two limits on attribution and public verification and describes the scope of the finite checks.

## Build and verify

Run the following commands in the directory containing the manuscript. Tectonic may download standard TeX packages on its first run. The bibliography is included in the source. The verifier uses Python 3.8 or newer with assertions enabled and only the standard library.

```sh
tectonic main.tex
python3 -I -B -W error verify.py
```

The verifier runs 46 deterministic groups.

| Groups | What is checked |
| --- | --- |
| 1–9 | Transfer margins, direction reversal, authenticated circuit operations, output order, aborts and erasure budgets |
| 10–38 | Finite Walsh, sampling, history and filter identities, including examples shared with the [companion encryption paper](https://doi.org/10.5281/zenodo.25847832) |
| 39–41 | Bilateral parameters, one-slot operator inequalities and ordered two-slot histories |
| 42–44 | Conditional openings on small fibers, deferred key laws, selective stops, adaptive labels and event masses |
| 45–46 | Finite-field fingerprints and reduced two-way receipt fixtures with each signer in the role using a degenerate primary matrix |

The fixtures test identities and acceptance rules. They cannot establish asymptotic estimates, the security reductions, LWE hardness or a statement about all normal instruments.

To check the distributed files, run `shasum -a 256 -c SHA256SUMS.txt` **before** rebuilding. A local PDF build can have a different timestamp.

## Citation and licenses

The preferred citation in `CITATION.cff` identifies the preprint. The concept DOI covers all releases. The manuscript is licensed under CC BY 4.0 and `verify.py` under the MIT License. See `LICENSE` for the terms.

[Contact Qian Peng](mailto:qianpeng@student.unimelb.edu.au)
