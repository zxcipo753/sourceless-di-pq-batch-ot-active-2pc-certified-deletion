# Sourceless device-independent post-quantum batch oblivious transfer, active two-party computation, and certified delivery-or-erasure in general operator algebras

Qian Peng and Peiwei Wu · January 1, 2027 · Release 1.0.0

Alice offers pairs of strings. Bob can take one whole string from each pair or, in the optional erasure protocol, certify the loss of both alternatives for the entire batch. Erasure replaces delivery. It does not certify that Bob forgot an output he already received.

The security guarantee depends on which physical party is corrupt. After certification, Bob's view admits statistical simulation even under unrestricted later observation. The comparison for Alice is computational. The introduction states the physical isolation, circuit and advice assumptions. The protocols allow abort; they do not guarantee delivery from hostile equipment.

## Reading the paper

- Section 2 proves certified deletion for public-key encryption when the extraction seed is public before certification.
- Sections 3–6 construct batch string transfer and explain how to protect the classical traffic on authenticated public links.
- Section 7 uses one offline batch for active classical two-party computation. Section 7.4 specifies the output order, abort rules and simulator.
- Sections 8 and 9 explain why bilateral everlasting privacy at delivery is impossible under the stated conditions and how certified erasure avoids that requirement.

## Build the manuscript

Run the following command from the directory containing `main.tex`:

```sh
tectonic main.tex
```

The bibliography is part of the source. No separate bibliography file, figures or generated data are needed. Tectonic may download standard TeX packages on its first run.

## Run the finite checks

Use Python 3.8 or newer with assertions enabled. The program uses only the standard library and does not read the manuscript.

```sh
python3 -I -B -W error verify.py
```

The program prints a line for each of 38 check groups and a final count:
- Groups 1–9 (`test_directional_margins` through `test_erase_budgets`) verify the new sourceless two-party transfer, active 2PC compiler, output authentication, and zero-syndrome delivery-or-erasure bounds of Sections 1, 3–7, and 9.
- Groups 10–38 (`test_parameters` through `test_flip_filter`) are retained from the earlier plain-model PKE suite (`doi:10.5281/zenodo.25847832`) and verify shared finite Walsh, operator-moment, and sequential-filter identities.

They do not prove the asymptotic bounds, the security reductions or the computational assumption.

## Citation and licenses

`CITATION.cff` gives the software metadata and a preferred citation for the preprint. `.zenodo.json` describes the publication. The manuscript is licensed under CC BY 4.0 and `verify.py` under the MIT License. See `LICENSE` for the terms.

Correspondence: [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).
