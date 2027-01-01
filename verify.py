#!/usr/bin/env python3
"""Finite checks for oblivious transfer, certified deletion and active computation.

Run with python3 -I -B -W error verify.py. The two-party and multiparty
checks share a runner. They test examples and identities at finite sizes.

Python 3.8+ with assertions enabled. All inputs are local constants or samples
from explicitly seeded private generators. Only the standard library is used.
PW denotes the companion encryption paper cited in the bibliography.
Section 28 and README.md map the group numbers to the manuscript and
identify supplementary examples, including the legacy seven-bit code.
"""
from collections import Counter, defaultdict, namedtuple
from fractions import Fraction as F
from functools import reduce
from itertools import combinations, product
from math import ceil, comb, isqrt
from operator import xor
from random import Random


def total(xs):
    return reduce(xor, xs, 0)


def weight(v):
    return bin(v).count("1")


def ip(a, b):
    return weight(a & b) % 2


def sign(a, b):
    return 1 - 2 * ip(a, b)


def dyadic(t):
    return F(1, 2**t)


def test_parameters():
    u = alpha = dyadic(23)
    s, beta, tau = dyadic(78), dyadic(19), dyadic(62)
    # Delta >= u^2/(16 sqrt(2)) >= u^2/24 by rationalization.
    assert 2 * 16**2 < 24**2 and u*u / 24 > dyadic(51)
    assert alpha * s * dyadic(51) - s*s == 15*s*s > 0
    # 1/2 <= log 2 < 7/10, log(3/2) >= 1/3.
    assert 1 + F(7, 10) + F(7, 10)**2 / 2 + F(7, 10)**3 / 6 > 2
    assert beta / 3 > tau
    assert (dyadic(17) - beta - alpha)/2 > u
    assert (1 + u)/2 < F(4, 5)**2
    assert (F(1, 4) - alpha)/10 > F(1, 50)
    assert 4 * F(7, 32) < 1
    assert tau < dyadic(17)
    assert F(1, 8) - F(2, 128) > F(1, 16)
    for lam in (2**20, 2**24, 2**28):
        n = lam**4
        b = n.bit_length()
        length = 8 * (n // (512*b))
        m = 4*b*length
        k = b*length//2
        assert n//32 <= m <= n//16 and m == 8*k
        assert n//2**17 <= b*length//256
        r = (lam**5-1).bit_length()
        samples = (lam+1)*r + 2*lam
        assert samples*lam**2 < 2**(r-2)
    # The prefix-depth proof uses a fresh polynomial for each accuracy.
    for c, h in product(range(1, 8), repeat=2):
        depth = 2*c+h+4
        power = 4*(depth+c+h+5)
        assert 2*c-depth < -h
        assert depth+2*c+F(1-power, 2) < -h


def test_overlap_and_sampling():
    # A reflection in the Z,X plane with nonzero anticommutator.
    for j in range(1, 13):
        t = F(j, 13)
        d = 2*t/(1+t*t)
        x = (1-t*t)/(1+t*t)
        assert d*d+x*x == 1
        assert (1-x)**2 + d*d <= 4*d*d
        for a, b in product((0, 1), repeat=2):
            diagonal = (1 + (-1)**(a+b)*d)/2
            assert 0 <= diagonal <= (1+abs(d))/2
    # Settings are averaged before any restriction on agreement.
    for m in range(8):
        for errors in range(1 << m):
            acc = F(0)
            for data in range(1 << m):
                wrong = weight(errors & data)
                acc += F(3, 2)**wrong * F(1, 2)**(weight(errors)-wrong)
            assert acc == 1 << m
    # Additional check of the commuting special case.
    for g in range(6):
        for b in range(3):
            q = F(3, 4)
            n = g+b
            assert sum(q**weight(j & ((1 << g)-1)) for j in range(1 << n)) == \
                2**b * (1+q)**g


def test_flag_and_subset():
    # Conditional perpendicular probabilities used by the flag construction.
    for bits in range(3, 7):
        for j in range(bits-1):
            w = range(1 << j)
            choices = range(1 << j, 1 << bits)
            for z in range(1, 1 << bits):
                if z in w:
                    continue
                assert sum((z ^ v) in w for v in choices)*(2**bits-2**j) == \
                    len(choices)*(2**(j+1)-2**j)
                if all(ip(z, v) == 0 for v in w):
                    assert F(sum(ip(z, v) == 0 for v in choices), len(choices)) == \
                        F(2**(bits-j-1)-1, 2**(bits-j)-1)
    # All 4-ary scalar public matrices with three columns.
    acc = F(0)
    for cols in product(range(4), repeat=3):
        buckets = Counter(sum(a for i, a in enumerate(cols) if row >> i & 1) % 4
                          for row in range(8))
        acc += sum((F(buckets[i], 8)-F(1, 4))**2 for i in range(4))
    assert acc / 4**3 == F(3, 4*8)


# The seven-bit Hamming space and its dual give an inner quotient of one bit.
S = (0b1010101, 0b1100110, 0b1111000)
R = 127


def syndrome(v):
    return sum(ip(v, row) << i for i, row in enumerate(S))


def translated(s):
    return total(row for i, row in enumerate(S) if (s >> i) & 1)


def correction(s):
    return 0 if s == 0 else 1 << (s-1)


def decision(v):
    return ip(R, v ^ correction(syndrome(v)))


def test_quotient():
    assert all(syndrome(translated(s)) == 0 for s in range(8))
    assert len(set(translated(s) for s in range(8))) == 8
    assert all(decision(correction(s)) == 0 for s in range(8))
    for v, s, a in product(range(128), range(8), range(2)):
        assert decision(v ^ translated(s) ^ (a*R)) == decision(v) ^ a
        e = correction(s)
        assert ip(v ^ e ^ correction(syndrome(v ^ e) ^ syndrome(v)), R) == ip(v, R)
    # Projection Q in the phase basis. All syndrome shifts preserve its range.
    for pi in range(128):
        good = {z for z in range(128) if decision(z ^ pi) == 0}
        assert len(good) == 64
        assert not good.intersection(z ^ R for z in good)
        for row in S:
            assert {z ^ row for z in good} == good


def mul(x, y):
    # Binary cubic field, with modulus X^3+X+1.
    v = 0
    while y:
        if y & 1:
            v ^= x
        y >>= 1
        x <<= 1
        if x & 8:
            x ^= 11
    return v


def eval_at(p, x):
    v = 0
    for c in reversed(p):
        v = mul(v, x) ^ c
    return v


def solve(matrix, ncols):
    a = [list(row) for row in matrix]
    pivots = []
    for col in range(ncols):
        i = len(pivots)
        pivot = next((k for k in range(i, len(a)) if a[k][col]), None)
        if pivot is None:
            continue
        a[i], a[pivot] = a[pivot], a[i]
        inv = next(x for x in range(1, 8) if mul(a[i][col], x) == 1)
        a[i] = [mul(x, inv) for x in a[i]]
        for k in range(len(a)):
            if k != i:
                a[k] = [x ^ mul(a[k][col], z) for x, z in zip(a[k], a[i])]
        pivots.append(col)
    assert all(any(row[:-1]) or not row[-1] for row in a)
    answer = [0]*ncols
    for i, c in enumerate(pivots):
        answer[c] = a[i][-1]
    return answer


def decode_outer(received):
    # N of degree at most 6 and E(t) = t+e.
    rows = []
    for x, v in enumerate(received):
        powers = [1]
        for _ in range(6):
            powers.append(mul(powers[-1], x))
        rows.append(powers+[v, mul(v, x)])
    sol = solve(rows, 8)
    rem, e = sol[:-1], sol[-1]
    out = [0]*6
    for i in range(5, -1, -1):
        out[i] = rem[i+1]
        rem[i] ^= mul(e, out[i])
    assert not rem[0]
    return out


def test_outer():
    assert set(mul(a, b) for b in range(8) for a in range(1, 8)) == set(range(8))
    # The scalings of the full-field evaluation set are all 1.
    for x in range(8):
        assert reduce(mul, (x ^ y for y in range(8) if x != y), 1) == 1
    for i, j in product(range(6), range(2)):
        assert total(eval_at([0]*(i+j)+[1], x) for x in range(8)) == 0
    for p in ([0]*6, [3, 0, 7, 1, 0, 5], [7, 2, 5, 0, 0, 0]):
        actual = [eval_at(p, x) for x in range(8)]
        for location, error in product(range(8), range(8)):
            word = actual[:]
            word[location] ^= error
            assert decode_outer(word) == p
    # A whole undetectable inner change leaves the outer label untouched.
    assert translated(3) and decision(translated(3)) == 0


def test_interference():
    # Two copies of the inner quotient. The logical rows are mixed by an
    # invertible binary matrix. The normalized V is a signed 4-point column / 2.
    shifts = [0, R | (R << 7), R << 7, R]
    size = 1 << 14
    pi = 91 | (43 << 7)

    def decoder(z):
        v = z ^ pi
        lo, hi = decision(v & 127), decision(v >> 7)
        return lo | ((hi ^ lo) << 1)

    good = [z for z in range(size) if decoder(z) == 0]
    assert len(good) == size//4
    # Each representative and each logical shift occur exactly once.
    seen = set()
    for z in good:
        for a, shift in enumerate(shifts):
            assert decoder(z ^ shift) == a
            seen.add(z ^ shift)
    assert len(seen) == size
    # Integer amplitudes for a vector with two external reference coordinates.
    # P_l uses denominator 4, V_l uses denominator 2, and the uniform
    # branch adds another factor of 1/2. Compute the two paths separately.
    for ref in (0, 1):
        amp = [((i*31 + 9*ref + (i >> 6)) % 17) - 8 for i in range(size)]
        norm = sum(v*v for v in amp)
        loss = sum(amp[z]**2 for z in range(size) if decoder(z))
        prob = residual = kept = 0
        for label in range(4):
            real = [sum(sign(label, a)*amp[z ^ sh] for a, sh in enumerate(shifts))
                    for z in range(size)]
            ideal = [sign(label, decoder(z))*amp[z ^ shifts[decoder(z)]]
                     for z in range(size)]
            prob += sum(w*w for w in real)
            kept += sum(w*w for w in ideal)
            residual += sum((x-y)**2 for x, y in zip(real, ideal))
            # The two columns have the same signed shift law on each orbit.
            for sh_index, sh in enumerate(shifts):
                assert all(real[z ^ sh] == sign(label, sh_index)*real[z] for z in good)
                assert all(ideal[z ^ sh] == sign(label, sh_index)*amp[z] for z in good)
        assert prob == 16*norm
        assert residual == 16*loss
        assert kept == 16*(norm-loss)
    # Marginal phase support alone does not verify a relative sign.
    assert [v*v for v in (1, 1)] == [v*v for v in (1, -1)]
    assert 1*1 + 1*(-1) == 0


def test_layer():
    # All coins of one one-bit cell, keeping the table and both active labels.
    def law(u, v, delta, share):
        counts = Counter()
        for xi, zeta in product(range(2), repeat=2):
            a, b = u ^ xi, v ^ zeta
            for pads in range(256):
                left = [(pads >> i) & 1 for i in range(4)]
                right = [(pads >> (4+i)) & 1 for i in range(4)]
                table = tuple(share ^ ((i//2 ^ xi) & (i%2 ^ zeta) & delta)
                              ^ left[i] ^ right[i] for i in range(4))
                lx = (a, left[2*a], left[2*a+1])
                ly = (b, right[b], right[b+2])
                assert (table[2*a+b] ^ lx[b+1] ^ ly[a+1]) == (share ^ (u & v & delta))
                counts[table, lx, ly] += 1
        return counts

    baseline = [law(0, 0, 0, i) for i in range(2)]
    for u, v, delta, share in product(range(2), repeat=4):
        assert law(u, v, delta, share) == baseline[share ^ (u & v & delta)]
    # A whole affine row. The vector of unmasked shares is uniform
    # conditional only on the XOR of its entries.
    laws = {}
    for matrix, word, h0, h1 in product(range(8), range(4), range(2), range(2)):
        choice = ip(matrix, word | 4)
        result = (h0, h1)[choice]
        count = Counter()
        for coins in range(4):
            shares = coins | (ip(coins, 3) ^ h0) << 2
            hits = shares ^ ((matrix & (word | 4)) if h0 != h1 else 0)
            assert ip(hits, 7) == result
            count[hits] += 1
        assert laws.setdefault(result, count) == count and len(count) == 4
    # Independent affine linear preimages. LHS uses a uniform offset
    # and then a uniform preimage, RHS does these operations in reverse.
    for row, label in product(range(1, 8), range(2)):
        law1 = Counter()
        law2 = Counter()
        for offset in range(2):
            pre = [w for w in range(8) if ip(row, w) ^ offset == label]
            for w in pre:
                law1[offset, w] += F(1, 2*len(pre))
        for w in range(8):
            law2[label ^ ip(row, w), w] += F(1, 8)
        assert law1 == law2
    # Paired branches for one designated header, with a fixed spectator.
    for h, other in product(range(4), repeat=2):
        real = Counter((e, h ^ e, h ^ e ^ 3, other, other) for e in range(4))
        delayed = Counter((a ^ h, a, a ^ 3, other, other) for a in range(4))
        assert real == delayed


# Small exact matrices. No numerical spectral tolerances.
def plus(a, b):
    return tuple(tuple(x+y for x, y in zip(row, col)) for row, col in zip(a, b))


def scale(k, a):
    return tuple(tuple(k*x for x in row) for row in a)


def times(a, b):
    cols = tuple(zip(*b))
    return tuple(tuple(sum(x*y for x, y in zip(row, col)) for col in cols) for row in a)


def mat_sum(lst):
    return reduce(plus, lst)


def gram(a):
    return times(tuple(zip(*a)), a)


def psd(a):
    assert a[0][1] == a[1][0]
    return min(a[0][0], a[1][1]) >= 0 and a[0][0]*a[1][1] >= a[0][1]**2


I = ((1, 0), (0, 1))
Z = ((1, 0), (0, -1))
X = ((0, 1), (1, 0))


def test_effects():
    # Walsh Parseval including all offsets.
    refs = [Z, X, ((F(3, 5), F(4, 5)), (F(4, 5), -F(3, 5))), I]
    assert all(gram(a) == I for a in refs)
    walsh = [scale(F(1, 4), mat_sum(scale(sign(k, j), r) for j, r in enumerate(refs)))
             for k in range(4)]
    assert mat_sum(gram(a) for a in walsh) == I
    # Ordered geometric filters at a noncommuting instance.
    def channel(y):
        return scale(F(1, 4), mat_sum(times(times(r, y), r) for r in refs))

    eta = F(1, 4)
    f = gram(walsh[3])
    assert times(f, channel(f)) != times(channel(f), f)
    a = f
    d = scale(0, I)
    for j in range(6):
        d = plus(d, scale(eta*(1-eta)**j, a))
        a = channel(a)
    assert plus(d, scale(eta-1, channel(d))) == plus(scale(eta, f), scale(-eta*(1-eta)**6, a))

    # PW eq. (16), with a noninjective label map z and 2-by-2 effects.
    effects = [scale(F(1, 2), plus(I, r)) for r in refs]
    omega = list(product(range(4), range(4), range(2)))
    label = [0, 0, 1, 0]
    f = [effects[(x + a + y*(x+1)) % 4] for x, a, y in omega]
    assert all(psd(m) and psd(plus(I, scale(-1, m))) for m in f)
    densities = [[1 if y == label[x] ^ ip(a, r) else -1 for x, a, y in omega]
                 for r in range(4)]
    assert times(densities, tuple(zip(*densities))) == \
        tuple(tuple(len(omega)*int(i == j) for j in range(4)) for i in range(4))
    diffs = [scale(F(1, len(f)), mat_sum(scale(t, e) for t, e in zip(g, f)))
             for g in densities]
    # Freeze the map, word, settings and syndrome. The remaining header
    # consists of the two bits of A and one bit Y. At each delayed value
    # a' = H xor selector the pair (x,A) must still have the product law.
    free = scale(F(1, len(f)), mat_sum(f))
    for r, diff in enumerate(diffs):
        strata = Counter()
        actual = []
        for (x, a, y), effect in zip(omega, f):
            if y == (label[x] ^ ip(a, r)):
                header = (a << 1) | y
                for selector in range(8):
                    strata[header ^ selector, x, a] += 1
                actual.append(effect)
        assert strata == Counter(product(range(8), range(4), range(4)))
        assert scale(F(1, len(actual)), mat_sum(actual)) == plus(free, diff)
    assert any(times(u, v) != times(v, u) for u in diffs for v in diffs)
    second = mat_sum(gram(h) for h in diffs)
    assert psd(plus(I, scale(-1, second)))

    # The additive slack in the count inequality is real.
    p = ((1, 0), (0, 0))
    q = ((F(9, 25), F(12, 25)), (F(12, 25), F(16, 25)))
    assert times(q, q) == q and times(p, q) != times(q, p)
    for root in (1, 2, 4, 8):
        n = root**2
        t = F(9, 25)
        new = scale(1-(1-t)**(2*n), p)
        old = plus(I, scale(-1, p))
        difference = plus(plus(old, new), scale(-1, q))
        assert not psd(difference)
        assert psd(plus(difference, scale(F(1, root), I)))
    # Every assignment to exclusive outcomes for up to six receivers.
    for w in product(range(3), repeat=6):
        for a, b in product(range(4), repeat=2):
            if w.count(1)+w.count(2) >= a+b+1:
                assert w.count(1) >= a+1 or w.count(2) >= b+1


def test_delay_capacity():
    # The early holder retains an immutable classical record. Check an
    # exactly decodable toy channel and the sharp noisy uniform mixture.
    for bits in range(1, 5):
        n = 1 << bits
        for noise in (F(0), F(1, 4), F(1, 2), F(1)):
            p = {(h, c): ((1-noise)*int(h == c)+noise/n)/n
                 for h, c in product(range(n), repeat=2)}
            success = sum(p[h, h] for h in range(n))
            dist = sum(abs(x-F(1, n*n)) for x in p.values())/2
            assert dist == success-F(1, n)
        for count in range(1, n+1):
            coupled = Counter((h, (h+j) % n) for h in range(n) for j in range(count))
            best = sum(max(coupled[h, c] for h in range(n)) for c in range(n))
            assert F(best, n*count) == F(1, count)


def test_syndrome_and_holder():
    # Coherent branch comparison with a two-dimensional remote input.
    # The data vector is given in the phase basis. Resolve every syndrome,
    # use different response bases for the two candidate fields, and keep a
    # two-valued certificate. The subspace thus changes with the response.
    state = [[(z*23 + j*9 + z//5) % 29 - 14 for j in range(2)] for z in range(128)]
    original = sum(v*v for row in state for v in row)
    syndrome_mass = 0
    table = []
    for sigma in range(8):
        # Scale the projected vector by 8, the reciprocal Fourier factor.
        v = [[sum(sign(sigma, t)*state[z ^ translated(t)][j] for t in range(8))
              for j in range(2)] for z in range(128)]
        syndrome_mass += sum(x*x for row in v for x in row)
        table.append(v)
    assert syndrome_mass == 64*original
    for independent, message in product((True, False), range(2)):
        norm_a = norm_b = loss = dropped = 0
        marginal = []
        for v in table:
            for field in range(2):
                logical_sign = sign(field ^ message, 1)
                # Orthogonal response matrices with a common denominator 5.
                rows = ((3, 4), (-4, 3)) if independent or field == 0 else ((0, 5), (5, 0))
                for response, (a, b) in enumerate(rows):
                    pi = (55, 91)[response]
                    amp = [a*x+b*y for x, y in v]
                    kept = [w if decision(z ^ pi) == 0 else 0 for z, w in enumerate(amp)]
                    physical = [amp[z]+logical_sign*amp[z ^ R] for z in range(128)]
                    comparison = [kept[z]+logical_sign*kept[z ^ R] for z in range(128)]
                    norm_a += sum(w*w for w in physical)
                    norm_b += sum(w*w for w in comparison)
                    loss += sum((w-t)**2 for w, t in zip(physical, comparison))
                    # An isometry of the good component, times a uniform bit.
                    assert sum(w*w for w in comparison) == 2*sum(w*w for w in kept)
                    marginal.append(sum(w*w for w in comparison))
                    if field == 0:
                        dropped += sum((x-y)**2 for x, y in zip(amp, kept))
        assert norm_a == original*64*25*4 and norm_b <= norm_a
        assert 0 <= loss <= 4*norm_a
        if independent:
            assert loss == 4*dropped == norm_a-norm_b
        if message == 0:
            old = marginal
        else:
            assert marginal == old


def test_slot_matrices():
    # Rational Pauli directions on a pair of qubits.
    def kron(a, b):
        return tuple(tuple(x*y for x in row for y in other)
                     for row in a for other in b)

    i4 = kron(I, I)
    for t in (F(1, 7), F(1, 3), F(1, 2), F(4, 5)):
        cos = (1-t*t)/(1+t*t)
        sin = 2*t/(1+t*t)
        other = plus(scale(cos, Z), scale(sin, X))
        assert gram(other) == I
        assert plus(times(other, Z), times(Z, other)) == scale(2*cos, I)
        b0 = plus(scale(F(4, 5), Z), scale(F(3, 5), X))
        b1 = plus(scale(F(4, 5), Z), scale(-F(3, 5), X))
        bell = plus(kron(Z, plus(b0, b1)), kron(other, plus(b0, scale(-1, b1))))
        comm_a = plus(times(Z, other), scale(-1, times(other, Z)))
        comm_b = plus(times(b0, b1), scale(-1, times(b1, b0)))
        assert gram(bell) == plus(scale(4, i4), scale(-1, kron(comm_a, comm_b)))
        assert gram(comm_a) == scale(4*(1-cos*cos), I)
        # Verify the factor comparing virtual and actual error counts.
        for parity in (-1, 1):
            actual = scale(F(1, 2), plus(I, scale(parity, other)))
            virtual = scale(F(1, 2), plus(I, scale(parity, X)))
            relative = times(plus(I, virtual), plus(I, scale(-F(1, 2), actual)))
            assert psd(plus(scale((1+cos)**2, I), scale(-1, gram(relative))))


def test_new_budgets():
    # Rational lower bounds for PW (5), (23), (24), (27) and (29).
    gap = F(37, 1000)
    assert F(141421, 100000)**2 < 2
    assert (F(141421, 100000)-4*gap)**2 > F(8, 5)
    assert (2*F(97, 100)-1)**2 < F(9, 10) < (2*F(39, 40)-1)**2
    t, sb = dyadic(7), dyadic(8)
    assert t*gap/(1+t*gap) > t/31
    assert (t/31)/(t/31+F(1, 30)) > F(1, 135)
    assert F(1, 135*80) - t*(F(1, 5000)+t)/2 > 4*dyadic(16)
    r = 2*sb*gap
    bell = r/(16*(1+r)) - sb*(F(1, 5000)+sb)/2
    assert bell > 10*dyadic(20)
    assert F(3, 640) - F(14, 10*1024) > F(3, 1000)
    assert F(9, 250*16) > F(2, 1000)
    assert (2*dyadic(22) + dyadic(11))*F(7, 10) < F(1, 1000)
    assert F(1, 4096) < F(1, 2048) < 1-F(1024, 1025)-F(1, 4096)
    tau = dyadic(62)
    assert tau*F(7, 10) < dyadic(12)/3
    assert (tau + dyadic(25))*F(7, 10) < min(bell, dyadic(10)/3)
    assert 33*dyadic(31) == F(33, 1 << 31) < dyadic(25)
    assert tau*2**32 == F(1, 1 << 30) < dyadic(25)
    assert 5*dyadic(22)*F(7, 10) < dyadic(16)
    # Includes the extra k-bit charge in the positive event of PW Sec. 6.5.
    assert (23+1+F(1, 8)+F(1, 8))*F(7, 10) < 64
    assert F(1, 8)+F(1, 8) < F(1, 2)
    for power in (28, 29, 30, 31, 36, 42, 52):
        lam = 1 << power
        n = lam**4
        b, k = n.bit_length(), n >> 22
        ell = syndrome_length(n, b)
        h0 = lam*(lam+1)*(1+lam*(lam**5-1).bit_length())
        kd = 4*b*(n//(512*b))
        assert (b, k) == (4 * power + 1, 1 << (4 * power - 22))
        assert 0 < ell == outer_length_at_power(4 * power) <= k <= kd
        if power < 30:
            assert h0 > k
        else:
            assert h0 <= k and 2*(h0+k)+ell <= 5*k
        assert 2-6*k+k+2*(k//8) <= -k
        assert n-((n-6*k)-1)+4*k <= 10*k+3
        assert n//2**16 == 64*k
    # Group of GF(2^b) elements x^2+x is exactly the trace kernel at b=3.
    trace = lambda a: a ^ mul(a, a) ^ mul(mul(a, a), mul(a, a))
    assert {trace(x) for x in range(8)} == {0, 1}
    assert {mul(x, x) ^ x for x in range(8)} == {x for x in range(8) if not trace(x)}


def test_batch_pivot():
    # Exhaust all two-bit words at two challenges, including repetitions.
    # Each N has two rows of length two, h ranges over the three nonzero rows.
    mats = list(product(range(4), repeat=2))
    def apply_map(m, w):
        return ip(m[0], w) | (ip(m[1], w) << 1)

    def compose(h, m):
        return (m[0] if h & 1 else 0) ^ (m[1] if h & 2 else 0)

    for r, s in product(range(4), repeat=2):
        reference = Counter((b, u, ip(u, r) ^ b, v, ip(v, s) ^ b)
                            for b, u, v in product(range(2), range(4), range(4)))
        for h in (1, 2, 3):
            law = Counter()
            for x, e, m, n in product(range(4), range(2), mats, mats):
                off1, off2 = x ^ apply_map(m, r), x ^ apply_map(n, s)
                b = ip(h, x) ^ e
                key = (b, compose(h, m), ip(h, off1) ^ e,
                       compose(h, n), ip(h, off2) ^ e)
                law[key] += 1
            assert law == {key: 64*count for key, count in reference.items()}
        # At h=0 both rows vanish. This row cannot be included in PW (20).
        assert set(compose(0, m) for m in mats) == {0}
    # Changing to the other additive share preserves both field equations.
    for p, m0, m1, b in product(range(4), range(4), range(4), range(2)):
        msg = (m0, m1)[b]
        assert {(msg ^ p ^ d, d) for d in range(4)} == \
               {(a, msg ^ p ^ a) for a in range(4)}
    # Invertible pivot transformations on three-bit messages.
    for diff in range(1, 8):
        j = (diff & -diff).bit_length()-1
        def pivot(v):
            high = (v >> j) & 1
            v ^= (diff ^ (1 << j))*high
            return v ^ ((v ^ high) & 1)*(1 | (1 << j))
        assert pivot(diff) == 1
        assert len({pivot(v) for v in range(8)}) == 8
        assert all(pivot(a ^ b) == pivot(a) ^ pivot(b)
                   for a, b in product(range(8), repeat=2))


def test_weighted_rows():
    # The likelihood can tilt the parity. Recompute the mean after the tilt.
    refs = (X, Z, I, scale(-1, Z), scale(-1, X), X, Z, scale(-1, I))
    probs = [F(t, 19) for t in (0, 2, 1, 4, 3, 0, 2, 7)]
    assert sum(probs) == 1
    rows = [mat_sum(scale(sign(x, j)*p, a)
                    for j, (p, a) in enumerate(zip(probs, refs))) for x in range(8)]
    assert mat_sum(gram(w) for w in rows) == scale(8*sum(p*p for p in probs), I)
    assert psd(plus(scale(8*max(probs), I), scale(-1, mat_sum(gram(w) for w in rows[4:]))))
    # Exact conditional Bessel calculation (PW (15)) at an already constrained child.
    omega = [(x, m, n) for x, m, n in product(range(2), range(8), range(8))
             if ip(m, 7) == x]
    effects = [scale(F(1, 2), plus(I, refs[(3*m+n+2*x) % 8])) for x, m, n in omega]
    centered = [[1 if ip(n, y | 4) == x else -1 for x, m, n in omega]
                for y in range(4)]
    assert times(centered, tuple(zip(*centered))) == \
        tuple(tuple(len(omega)*int(i == j) for j in range(4)) for i in range(4))
    cols = [scale(F(1, len(omega)), mat_sum(scale(a, v) for a, v in zip(f, effects)))
            for f in centered]
    assert any(gram(c) != scale(0, I) for c in cols)
    assert psd(plus(scale(F(1, 2), I), scale(-F(1, 4), mat_sum(gram(c) for c in cols))))


def test_adaptive_tapes():
    # Two requests, the second chosen after observing the first reply.
    # Keep the dependence of the reference replies on the request tree.
    ref_sum = real_sum = clipped = removed = retained = light = F(0)
    forced = Counter()
    completed = Counter()
    valid_mass = F(3, 5)
    cap = F(3, 2)
    cutoff = F(1, 5)
    for req, ans, nxt, fin in product(range(2), repeat=4):
        w = F(1+req, 3)*F(1 if nxt == (req ^ ans) else 3, 4)
        forced[ans, fin] += w
        ref = F(2 if ans == req else 1, 3)*F(1 if fin == nxt else 4, 5)
        ref_sum += w*ref
        rel = []
        for row in range(8):
            p = F(4 if ans == ip(req+1, row) else 1, 5)
            p *= F(6 if fin == ip(4 | (nxt << 1) | ans, row) else 1, 7)
            keep = min(p, cap*ref)
            real_sum += w*p/8
            # Also interpret a first reply of one as a charged stop.
            # Sum out all unused continuations into one padded transcript.
            path = (req, ans, 0, 0) if ans else (req, ans, nxt, fin)
            completed[path] += valid_mass*w*p/8
            clipped += w*keep/8
            removed += w*(p-keep)/8
            rel.append(keep/(cap*ref))
        mean = sum(rel)/8
        if mean < cutoff:
            light += w*cap*ref*mean
        else:
            mu = [v/(8*mean) for v in rel]
            assert sum(mu) == 1 and max(mu) <= 1/(8*cutoff)
            retained += w*cap*ref*mean
    assert set(forced.values()) == {1} and sum(forced.values()) == 4
    assert ref_sum == real_sum == 1
    assert sum(completed.values()) == valid_mass
    for req in range(2):
        assert completed[req, 1, 0, 0] == valid_mass*F(1+req, 3)/2
    assert removed > 0 and clipped+removed == 1
    assert light <= cutoff*cap and clipped == light+retained


def test_order_interval():
    # Real 2x2 density with square root diag(3/5,4/5).
    s = ((F(3, 5), 0), (0, F(4, 5)))
    rho = gram(s)
    tr = lambda a: a[0][0]+a[1][1]
    def both(p):
        return (p, plus(I, scale(-1, p)))
    for t in (F(1, 4), F(2, 5), F(3, 4)):
        a, b = (1-t*t)/(1+t*t), 2*t/(1+t*t)
        sector = ((a*a, a*b), (a*b, b*b))
        restricted = [scale(F(2+j, 4), v) for j, v in enumerate(both(sector))]
        nu = [times(times(s, v), s) for v in restricted]
        assert all(psd(v) for v in nu)
        assert psd(plus(rho, scale(-1, mat_sum(nu))))
        middle = sum(tr(times(x, y)) for x, y in zip(nu, restricted))
        upper = sum(tr(times(x, y)) for x, y in zip(nu, both(sector)))
        assert middle <= upper
        for test in (X, Z, I, scale(-1, X)):
            m = both(scale(F(1, 2), plus(I, test)))
            val = sum(tr(times(x, y)) for x, y in zip(nu, m))
            assert val*val <= middle
        # Coarse-graining of a conditional tree commutes with D_rho.
        sinv = ((F(5, 3), 0), (0, F(5, 4)))
        posterior = lambda v: times(times(sinv, v), sinv)
        assert mat_sum(posterior(v) for v in nu) == posterior(mat_sum(nu))


def test_smooth_nodes():
    # Compare the binomial tail with its real-node expansion, exactly.
    for m in range(1, 18):
        for threshold in sorted({1, (m+1)//2, m}):
            c = [0]*(m+1)
            for i in range(threshold, m+1):
                for j in range(m-i+1):
                    c[i+j] += comb(m, i)*comb(m-i, j)*(-1)**j
            assert sum(c) == 1 and sum(abs(t) for t in c) <= 3**m
            u = F(7, 8)
            values = []
            for j in range(10):
                val = sum(comb(m, h)*(u**j)**h*(1-u**j)**(m-h)
                          for h in range(threshold, m+1))
                assert val == sum(t*(u**i)**j for i, t in enumerate(c))
                values.append(val)
            assert all(a >= b for a, b in zip(values, values[1:]))
    # Rational nodes of the degree-two interpolation at 1.
    pts = (F(4, 5), F(0), F(-4, 5))
    w = [reduce(lambda v, j: v*(1-pts[j])/(pts[i]-pts[j]),
                (j for j in range(3) if j != i), F(1)) for i in range(3)]
    assert sum(abs(t) for t in w) == F(17, 8)
    for j in range(80):
        residual = 1-sum(a*x**j for a, x in zip(w, pts))
        assert 0 <= residual <= 1 and (j > 2 or not residual)


def test_sequential_paths():
    # Four temporal steps on one memory qubit. Choose the second pair
    # using the first outcome. Order matters in the answer projections.
    refl = ((F(3, 5), F(4, 5)), (F(4, 5), -F(3, 5)))
    ans = lambda a, v: scale(F(1, 2), plus(I, scale((-1)**a, v)))
    zero = scale(0, I)
    for certificate in range(4):
        # Each history has a matrix polynomial in the mismatch variable v.
        paths = {0: [I]}
        for t in range(4):
            new = {}
            for hist, col in paths.items():
                act, alt = ((refl, Z) if hist & 1 else (Z, X))
                lab = (certificate >> (t % 2)) & 1
                for out in range(2):
                    p = ans(out, act)
                    good = times(p, ans(lab, alt))
                    bad = times(p, ans(1-lab, alt))
                    new[2*hist+out] = [
                        plus(times(good, x), times(bad, y))
                        for x, y in zip(col+[zero], [zero]+col)]
            paths = new
        assert mat_sum(gram(w) for col in paths.values() for w in col) == I
        assert mat_sum(gram(mat_sum(col)) for col in paths.values()) == I
        for v in (F(-3, 5), F(0), F(4, 5)):
            evals = []
            for hist, col in paths.items():
                direct = I
                for t in range(4):
                    prefix = hist >> (4-t)
                    act, alt = ((refl, Z) if prefix & 1 else (Z, X))
                    lab = (certificate >> (t % 2)) & 1
                    meas = ans((hist >> (3-t)) & 1, act)
                    insert = plus(scale((1+v)/2, I), scale((1-v)*(-1)**lab/2, alt))
                    direct = times(meas, times(insert, direct))
                assert direct == mat_sum(scale(v**j, a) for j, a in enumerate(col))
                evals.append(gram(direct))
            assert psd(plus(I, scale(-1, mat_sum(evals))))
        for alt in (X, Z, refl):
            for b in range(2):
                m = ans(b, alt)
                n = ans(1-b, alt)
                assert plus(scale(F(1, 2), plus(m, scale(F(3, 2), n))),
                            scale(F(1, 2), plus(m, scale(F(1, 2), n)))) == I


def test_energy_and_moments():
    # Product coefficient energy in the word-indexed example.
    # v on the unit circle, with a common v at all positions.
    for n in range(1, 18):
        mean = sum(F(comb(n, 2*i)*comb(2*i, i), 4**i)
                   for i in range(n//2+1))
        assert mean == F(comb(2*n, n), 2**n)
        assert mean >= F(2**n, 2*n+1)
    # Unordered commuting simplification would be invalid in PW (28).
    h = (scale(F(1, 8), plus(I, X)), scale(F(1, 8), plus(I, Z)),
         scale(F(1, 8), plus(I, scale(-1, X))))
    assert psd(plus(I, scale(-1, mat_sum(h))))
    assert times(h[0], h[1]) != times(h[1], h[0])
    for degree in (2, 4, 6):
        direct = []
        for signs in product((1, -1), repeat=3):
            a = mat_sum(scale(s, t) for s, t in zip(signs, h))
            direct.append(reduce(times, [a]*degree, I))
        even_words = [reduce(times, (h[i] for i in word), I)
                      for word in product(range(3), repeat=degree)
                      if all(word.count(i) % 2 == 0 for i in range(3))]
        assert scale(F(1, 8), mat_sum(direct)) == mat_sum(even_words)



def test_short_lengths():
    # Check the cost inequality for arbitrary reached indices, without
    # hypothesizing a particular sequence of LWE advantage values.
    for lam in (2, 3, 13, 255, 257, 1024, 2**24+1, 2**31-1):
        for j in range(1, lam.bit_length()):
            n = j*(lam-1).bit_length()
            assert 2**n <= lam**(2*j)
            c = 1+(n+1)*2**n
            h = 2*n+1
            assert 2*c*c*h < lam**(100*j-10)
    # For a fixed user the rows are independent even though within-row
    # isolation events of different users are generally dependent.
    for count, buckets in ((2, 4), (3, 8), (4, 8)):
        rows = list(product(range(buckets), repeat=count))
        lost = [row for row in rows if row.count(row[0]) > 1]
        no_unique = F(len(lost), len(rows))
        assert no_unique == 1-F(buckets-1, buckets)**(count-1)
        assert no_unique <= F(count-1, buckets) <= F(1, 2)
        assert no_unique**6 <= dyadic(6)
    # Every choice of unique indices for a small two-row map.
    for tags in product(list(product(range(2), repeat=2)), repeat=3):
        hits = []
        for j, tag in enumerate(tags):
            unique = [(s, bucket) for s, bucket in enumerate(tag)
                      if all(i == j or other[s] != bucket
                             for i, other in enumerate(tags))]
            if unique:
                hits.append(unique[0])
        assert len(hits) == len(set(hits))
    # A two-challenge instance, two colliding nondesignated share cells
    # and two unique cells in distinct buckets. Observe every branch and
    # the selected releases, including the selector of the reused cell.
    for h, g in product(range(4), repeat=2):
        start = Counter()
        finish = Counter()
        for p, q, x, y, z in product(range(4), repeat=5):
            # p,q use the same ordinary array with selector z.
            s1, s2 = h ^ p, g ^ q
            u, v = s1 ^ x, s2 ^ y
            start[p, p, q, q, u, u ^ 3, v, v ^ 3, z, x, y] += 1
            finish[p, p, q, q, x, x ^ 3, y, y ^ 3, z, x ^ s1, y ^ s2] += 1
            assert (u ^ x ^ p, v ^ y ^ q) == (h, g)
        assert start == finish


def test_word_index_energy():
    # Unnormalized scalar amplitudes have denominator 2*sqrt(2).
    # For the phase i the outcome chosen at each leaf has probability 1.
    for v in (1, -1, 1j, -1j):
        for bit in range(2):
            prob = []
            for a in range(2):
                phi = (1+v)*(1j if a else 1) + \
                      (-1)**bit*(1-v)*(1 if a else 1j)
                squared = int(phi.real)**2+int(phi.imag)**2
                p = F(squared, 8)
                assert p == F(1+(-1)**(a+bit)*int(v.imag), 2)
                prob.append(p)
            assert sum(prob) == 1
    for n in range(1, 6):
        size = 1 << n
        law = [F(2*i+1, size**2) for i in range(size)]
        for t in range(2*size+1):
            # Exact echo retention under a nonuniform reference.
            mass = sum(min(1, t*x) for x in law)/size
            assert mass <= min(F(t, size), 1)
            uniform = sum(min(1, F(t, size)) for _ in range(size))/size
            assert uniform == min(F(t, size), 1)


def test_terminal_matrix_units():
    # Reconstruct a nondiagonal complex matrix unit by the four
    # projectors with phases 1,-1,i,-i, using exact Gaussian integers.
    def twice_projector(z):
        return ((1, z.conjugate()), (z, 1))
    real = plus(twice_projector(1), scale(-1, twice_projector(-1)))
    imag = plus(twice_projector(1j), scale(-1, twice_projector(-1j)))
    unit = plus(real, scale(1j, imag))
    assert unit == ((0, 4), (0, 0))
    assert times(unit, ((1,), (2,))) == ((8,), (0,))



def test_return_domination():
    # Evaluate the transmission bound on a pure state with blocks v_i
    # against a vector with blocks w_i. The identity gives equality.
    def dot(u, v):
        return sum(x*y for x, y in zip(u, v))

    for d in range(2, 7):
        ident = [tuple(int(i == j) for j in range(d)) for i in range(d)]
        for v, w in [(ident, ident)] + [
            ([(i-j, i+j+1) for i in range(d)],
             [(i+k, 2*k-i) for i in range(d)])
            for j, k in product(range(-3, 4), repeat=2)]:
            diagonal = [dot(x, y) for x, y in zip(v, w)]
            actual = sum(diagonal)**2
            pinched = sum(t*t for t in diagonal)
            uniform = F(sum(dot(x, y)**2 for x in v for y in w), d)
            assert actual <= d*pinched and pinched <= d*uniform
            if v is ident:
                assert actual == d*d*uniform and pinched == d*uniform


def walsh(values):
    """Normalized real Walsh transform on a binary cube."""
    a = list(values)
    m = (len(a)-1).bit_length()
    assert len(a) == 1 << m
    for i in range(m):
        for j in range(len(a)):
            if j & (1 << i):
                continue
            k = j ^ (1 << i)
            x, y = a[j], a[k]
            a[j], a[k] = x+y, x-y
    return [F(x, len(a)) for x in a]


def check_walsh_bounds(m, rows, terms):
    # Low and high degrees in PW (34), with row-dependent certificate signs.
    size = 1 << m
    labels = range(size)
    p = F(1, 8)
    z = 1-2*p
    law = [p**weight(e)*(1-p)**(m-weight(e)) for e in labels]
    assert sum(law) == 1
    assert walsh(law) == [z**weight(t)/size for t in labels]
    cost = sum(abs(t) for t in terms)
    obs = err = maxrow = F(0)
    spectrum = [F(0)]*(m+1)
    for r, b in product(labels, repeat=2):
        f = [sum(t*sign((r+j+1)*b, j+3)*rows[j][r][x]
                 for j, t in enumerate(terms)) for x in labels]
        maxrow = max(maxrow, sum(a*a for a in f)/size)
        obs += sum(a*law[b ^ x] for x, a in enumerate(f))/size**2
        err += sum((1-a)**2*law[b ^ x] for x, a in enumerate(f))/size**2
        for t, value in enumerate(walsh(f)):
            spectrum[weight(t)] += value*sign(t, b)*z**weight(t)/size**2
    assert sum(spectrum) == obs and (1-obs)**2 <= err
    for d in range(m):
        assert sum(spectrum[:d+1])**2 <= maxrow*sum(
            comb(m, i)*z**(2*i) for i in range(d+1))
        assert abs(sum(spectrum[d+1:])) <= cost*z**(d+1)


def test_signed_columns():
    terms = (F(1, 3), F(-2, 5), F(4, 7))
    for m in range(2, 6):
        size = 1 << m
        labels = range(size)
        # Each L_j rotates the m bits. Undo the row sign in G to obtain
        # W = sqrt(size) B, a Walsh matrix with signed, permuted columns.
        target = tuple(tuple(size*int(x == y) for y in labels) for x in labels)
        rows = []
        for j in range(len(terms)):
            shift = (j+1) % m
            rot = [((x << shift) & (size-1)) | (x >> (m-shift)) for x in labels]
            assert sorted(rot) == list(labels)
            gamma = [sign(1 << (j % m), x)*sign(x >> (j+1), x) for x in labels]
            g = [[gamma[x]*sign(r, x ^ rot[x]) for x in labels] for r in labels]
            w = [[sign(r, x)*g[r][x] for x in labels] for r in labels]
            assert gram(w) == target
            rows.append(g)
        check_walsh_bounds(m, rows, terms)

        # These additional rows meet the normalized trace bound only.
        # The first term has identical rows after undoing the row sign.
        trace_rows = [[[sign(r ^ (x >> (j+1)), (j+1)*x) for x in labels]
                       for r in labels] for j in range(len(terms))]
        assert all(sum(v*v for row in g for v in row) == size**2 for g in trace_rows)
        w0 = [[sign(r, x)*trace_rows[0][r][x] for x in labels] for r in labels]
        assert all(row == w0[0] for row in w0) and gram(w0) != target
        check_walsh_bounds(m, trace_rows, terms)


def field_power(x, j):
    return reduce(mul, [x]*j, 1)


def test_thinned_schedule():
    tau = dyadic(62)
    for delta in (F(1), F(2, 3), F(1, 9), dyadic(70)):
        # First moment cancellation, and the test vs generation charges.
        for proj in (F(0), F(1), F(2, 7)):
            assert (1-delta)/2+delta/2*(1+proj/2)+(1-delta*proj/2)/2 == 1
        assert delta/4 * 2*dyadic(8) == delta*dyadic(8)/2
        assert delta/(2-delta) <= delta
    # Exhaust small auxiliary marking schedules: a nonmark generation
    # of setting zero contributes no mismatch weight.
    for m in range(1, 6):
        delta = F(2, 7)
        for errors in range(1 << m):
            val = F(0)
            for word in product(range(3), repeat=m):
                term = F(1)
                for i, kind in enumerate(word):
                    term *= ((1-delta)/2, delta/2, F(1, 2))[kind]
                    if errors >> i & 1:
                        term *= (1, F(3, 2), 1-delta/2)[kind]
                val += term
            assert val == 1
    assert F(1, 2)-F(4, 3) == -F(5, 6)
    assert (dyadic(20)+36*tau)*F(7, 10) < F(1, 2000)
    for s0 in (32, 128, 2**64):
        n = 1 << (4*min(200, s0))
        for t in (0, s0, n//(2**62), min(n//s0, n//2**62)):
            for d in (1, 8, 64):
                rho = min(F(1), F(d*s0, t+s0))
                assert rho*t <= d*s0
                assert rho*n >= F(n*s0, t+s0)
                if s0 <= tau*n and n >= F(d*s0, 2*tau):
                    assert rho*n >= F(d*s0, 2*tau)
    # Check the locator with all error sets of size <=2, including 0 as
    # a position. The padded locator need not consist of simple roots.
    for bad in range(256):
        if weight(bad) > 2:
            continue
        supp = [i for i in range(8) if bad >> i & 1]
        sums = [total(field_power(i, j) for i in supp) for j in range(4)]
        answer = solve([[sums[j], sums[j+1], sums[j+2]] for j in range(2)], 2)
        poly = answer+[1]
        roots = [i for i in range(8) if eval_at(poly, i) == 0]
        assert set(supp) <= set(roots) and len(roots) <= 2
        values = solve([[field_power(i, j) for i in roots]+[sums[j]]
                        for j in range(len(roots))], len(roots))
        assert [i for i, v in zip(roots, values) if v] == supp
        assert all(v in (0, 1) for v in values)


def test_quantum_program():
    # Two requests with a coherent memory bit. The second request is
    # controlled by the first reply. Compare the linked channel with
    # the saved requests using two normalized Bell contractions.
    rot = ((F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)))
    assert gram(rot) == I
    for g in (rot, Z, X):
        for initial in range(4):
            x, control = initial >> 1, initial & 1
            true = Counter()
            effect = Counter()
            for h, y in product(range(2), repeat=2):
                next_req = control ^ h
                # The initial request x is copied to a private memory.
                true[h, y, x] += g[h][x]*rot[y][next_req ^ x]
            # 'sent' indexes a reply half fed to the splitter, and 'aux'
            # the corresponding retained half. Their amplitudes are 1/2
            # jointly. The two projection bras give a further factor 1/2.
            for sent in range(4):
                req1, req2 = x, control ^ (sent >> 1)
                for aux, out in product(range(4), repeat=2):
                    entangled = F(int(sent == aux), 2)
                    projected = F(int(out == aux), 2)
                    amp = g[out >> 1][req1]*rot[out & 1][req2 ^ req1]
                    effect[sent >> 1, sent & 1, req1] += entangled*projected*amp
            assert all(true[key] == 4*effect[key] for key in set(true) | set(effect))
            assert sum(v*v for v in true.values()) == 1
            assert sum(v*v for v in effect.values()) == F(1, 16)
    # At zeta=1, check an upper bound on the logarithm of the net size.
    for power in (30, 34, 39):
        lam = 1 << power
        k = lam**4 >> 22
        assert 2*power+lam**2*(2+2*power+lam) <= k//8


def test_routing_audit():
    # P on reference/left and Q on reference/right. Test PQP=P/d^2.
    for d in (2, 3):
        labels = list(product(range(d), repeat=3))
        def bell(which):
            return tuple(tuple(F(int(a[0] == a[which] and b[0] == b[which]
                                     and a[3-which] == b[3-which]), d)
                               for b in labels) for a in labels)
        p, q = bell(1), bell(2)
        assert gram(p) == p and gram(q) == q
        assert times(p, times(q, p)) == scale(F(1, d*d), p)
    for m in range(1, 8):
        d = (m+1)**4
        root = (m+1)**2
        for left in range(1 << m):
            acc = F(0)
            for right in range(1 << m):
                h = weight(left ^ right)
                one_side = max(weight(left & ~right), weight(right & ~left))
                assert 2*one_side >= h
                assert F(1, d**one_side) <= F(1, root**h)
                acc += F(1, root**h)
            assert acc == (1+F(1, root))**m
        assert (1+F(1, root))**(-m) >= 1-F(m, root)
    # Each nonempty parity functional has exactly balanced fibers.
    for mask in range(1, 64):
        assert sum(ip(mask, x) for x in range(64)) == 32


def test_flip_tree():
    # Height four on a 16-dimensional input. A prefix fixes a child
    # subspace. On its residual coordinates, the sibling exchange uses
    # a rational basis change depending on the first answer.
    bits = 4
    size = 1 << bits
    rot = ((F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)))

    def make_row(leaf, subset, marks, z, complementary=None):
        # Propagate the final child bra backward through the insertions.
        a = [F(1)]
        for depth in range(bits-1, -1, -1):
            prefix = leaf >> (bits-depth)
            outcome = leaf >> (bits-1-depth) & 1
            count = len(a)
            if depth in marks:
                # The phase depends on the residual block, with the
                # same phase on paired subspaces of opposite children.
                a = [v*(z if (i//2+prefix) % 2 else 1) for i, v in enumerate(a)]
                bit = marks.index(depth)
                saved = a
                if complementary is not None or (subset >> bit & 1):
                    if count >= 2:
                        u = rot if prefix % 2 else X
                        if outcome:
                            u = tuple(zip(*u))
                        a = [sum(a[i//2*2+j]*u[j][i % 2] for j in range(2))
                             for i in range(count)]
                    if complementary is None:
                        outcome ^= 1
                    else:
                        # The actual complementary projector, not a
                        # weighted element from the Fourier expansion.
                        other = [sign(complementary, 1 << bit)*v for v in a]
                        joined = other+saved if outcome else saved+other
                        a = [v/2 for v in joined]
                        continue
            a = [F(0)]*count+a if outcome else a+[F(0)]*count
        return tuple(a)

    for marks in ((0, 2, 3), (0, 1, 2, 3)):
        for z in (1, -1):
            row = [[make_row(r, t, marks, z) for r in range(size)]
                   for t in range(1 << len(marks))]
            identity = tuple(tuple(int(i == j) for i in range(size)) for j in range(size))
            assert all(gram(b) == identity for b in row)
            # All off-diagonal products vanish at a common marked word
            # even when the two unmarked answer histories differ.
            boundary = sum(1 << (bits-1-i) for i in marks)
            for word in range(size):
                if word & ~boundary:
                    continue
                choices = [r for r in range(size) if r & boundary == word]
                subrows = [b[r] for b in row for r in choices]
                assert times(subrows, tuple(zip(*subrows))) == identity
            vals = [mark_filter(len(marks), 2, weight(i)) for i in range(len(row))]
            weights = walsh(vals)
            projectors = [
                tuple(make_row(r, 0, marks, z, j) for r in range(size))
                for j in range(len(row))]
            assert mat_sum(projectors) == tuple(row[0])
            for reported in (0, 1, 5, len(row)-1):
                direct = mat_sum(scale(vals[j ^ reported], x)
                                 for j, x in enumerate(projectors))
                block = mat_sum(scale(sign(j, reported)*weights[j], x)
                                for j, x in enumerate(row))
                assert direct == block
                assert all(sum(x*x for x in b) == sum(w*w for w in weights)
                           for b in block)
    # Directly verify the matrix calculation on a rotated pair at a
    # good corner, using the rational upper bound u >= ||P'-P||.
    for t in (F(1, 2**25), F(1, 8), F(2, 7)):
        cosine, sine = 2*t/(1+t*t), (1-t*t)/(1+t*t)
        actual = plus(scale(cosine, Z), scale(sine, X))
        for lab in (1, -1):
            p = scale(F(1, 2), plus(I, scale(lab, actual)))
            pp = scale(F(1, 2), plus(I, scale(lab, X)))
            correction = plus(pp, scale(-1, p))
            assert psd(plus(scale(cosine**2, I), scale(-1, gram(correction))))
            assert psd(plus(scale(cosine/4, I), scale(-F(1, 4), correction)))
    assert F(3, 8)+F(1, 2) < 1


def mark_filter(m, a, j):
    u = F(m-2*j, m)**2
    return sum(comb(2*a, i)*u**i*(1-u)**(2*a-i) for i in range(a, 2*a+1))


def test_flip_filter():
    # Small cubes with explicit Walsh expansion, then large grouped
    # moments where PW (47) is strictly smaller than one.
    for m in range(1, 10):
        for a in (1, 2, 3, 5):
            vals = [mark_filter(m, a, weight(i)) for i in range(1 << m)]
            ws = walsh(vals)
            assert sum(abs(w) for w in ws) <= 3**(2*a)
            assert all(0 <= f <= 1 for f in vals)
            assert sum(w*w for w in ws) == sum(f*f for f in vals)/(1 << m)
            assert [v*(1 << m) for v in walsh(ws)] == vals
            assert all(w == 0 for s, w in enumerate(ws) if weight(s) > 4*a)
    for m, a in ((64, 1), (128, 2), (256, 4), (512, 6)):
        moment = energy = F(0)
        for j in range(m+1):
            mass = F(comb(m, j), 1 << m)
            val = mark_filter(m, a, j)
            energy += mass*val**2
            moment += mass*F(m-2*j, m)**(4*a)
            if 128*j <= m:
                assert 1-val <= F(1, 8**a)
        assert energy <= 16**a * moment <= F(16*a, m)**(2*a) < 1
    u, tau = dyadic(23), dyadic(62)
    assert (tau+u)*F(7, 10)+u/4+dyadic(12) < F(1, 3072)
    for s0 in (32, 48, 64, 100, 300):
        n = 1 << (4*s0)
        assert 2*s0**2 <= s0*(4*s0-s0.bit_length())
        for d in (4, 12, 64):
            a = d*s0
            assert (1152*d)**2*s0 <= n
            assert (1152*a)**2 <= n*s0
            # Compare the squared right side of PW (50) (including the
            # earlier syndrome charge 4*s0^2+1; see test_erase_budgets for the
            # zero-syndrome 2*k'+1 bound of this manuscript) with lambda^(-2).
            num = (2*n**2*(n+1)**2)**2 * (1152*a)**(2*a)
            assert num << (4*s0**2+1+2*s0) < n**(2*a)
        b = n.bit_length()
        t = s0**2//(2*b)
        assert b == 4*s0+1 and 2*b*t <= s0**2 < 2*b*(t+1)


# Exact checks for the two-party protocols. The larger parameter checks
# work on bit lengths and rational bounds, not exponentially large tables.
def syndrome_length(n, b, *, representative=False):
    assert representative or b == n.bit_length()
    rows, cutoff, radius = b >> 24, b >> 31, b >> 32
    assert rows * 2**24 <= b < (rows + 1) * 2**24
    assert cutoff * 2**31 <= b < (cutoff + 1) * 2**31
    assert radius * 2**32 <= b < (radius + 1) * 2**32
    assert 2 * radius <= cutoff
    if cutoff:
        assert 33 * b < (rows << 31)  # volume exponent below the row count
    blocks = (n + b - 1) // b
    outer = (blocks + 2**25 - 1) >> 25
    assert (blocks - 1) * b < n <= blocks * b
    assert (outer - 1) * 2**25 < blocks <= outer * 2**25
    # Each block still wrong costs at least radius+1 of floor(tau n) errors.
    wrong = (n >> 62) // (radius + 1)
    assert wrong * (radius + 1) <= n >> 62 < (wrong + 1) * (radius + 1)
    assert (wrong * b << 30) <= n <= (outer * b << 25)
    length = blocks * rows + 2 * b * outer
    assert length << 23 <= n + b + (b << 24) <= 2 * n
    return length


def check_syndrome_boundaries():
    # The length envelope already fits at the lower endpoint for b=31.
    assert 2**30 - (2**24 + 1) * 31 == 553648097
    assert dyadic(62) * 2**32 == dyadic(30) < dyadic(25)
    widths = positive = 0
    for power, offset in product((24, 31, 32), (-1, 0, 1)):
        b = (1 << power) + offset
        # Test n=2**(b-1), including actual nonzero inner rows at b=2**24.
        if power == 24:
            n = 1 << (b - 1)
            assert n.bit_length() == b
        else:
            # Avoid a multi-gigabit integer. All rounding divisors divide
            # this period. Independently factor 2**62 out of the modulus
            # and the dividend before computing the residue.
            factor = b * (1 + b // 2**32)
            period = b * (1 + (b >> 32)) << 62
            assert period == factor * 2**62 and (2 * period).bit_length() < b
            assert period % (b << 30) == period % ((1 + (b >> 32)) << 62) == 0
            n = period + pow(2, b - 1, period)
            assert n == (factor + pow(2, b - 63, factor)) * 2**62
            exact = (period // b) * (b // 2**24) + period // 2**24
            assert syndrome_length(period, b, representative=True) == exact <= period >> 22
        length = syndrome_length(n, b, representative=power > 24)
        outer_rows = 2 * b * ((n + (b << 25) - 1) // (b << 25))
        inner_rows = (1 << (power - 24)) - int(offset < 0)
        assert length - outer_rows == inner_rows * ((n - 1) // b + 1)
        assert length <= n >> 22
        widths += 1
        positive += length > outer_rows
    assert (widths, positive) == (9, 8)
    return widths, positive


def test_directional_margins():
    # log(1+x)>=x/(1+x), log(1+x)<=x, log(3/2)>=1/3.
    t, gap, slack, tau = dyadic(12), F(37, 1000), dyadic(20), dyadic(62)
    # Certify the lower bound on (sqrt(2)-sqrt(8/5))/4 by two squarings.
    residual = 2 - F(8, 5) - (4*gap)**2
    assert residual > 0 and residual**2 > 4*(4*gap)**2*F(8, 5)
    # Both substitutions in the ordered tail and row lemma. The disagreement
    # allowance enters before the square root, the leakage after it.
    for loss, score, errors, fixed, cost, leakage, row_floor in (
        (gap, slack, tau, F(1, 32), F(37, 40), dyadic(15), F(8, 10000)),
        (F(1, 24), dyadic(16), 0, F(1, 8), F(7, 8), dyadic(16), F(1, 100)),
    ):
        assert t*loss/(64*(1+t*loss)) > t*(score+t)/2
        assert F(1, 4096*3) > errors*F(7, 10)
        exponent = (fixed-F(1, 64))*(1-cost) - F(14, 10*4096)
        assert exponent > row_floor and exponent/2 > leakage*F(7, 10)
        for n in (4095, 4096, 4097, 2**62-1, 2**62, 2**62+1):
            count = -(-n*fixed.numerator // fixed.denominator)
            assert count-n//64 >= n*(fixed-F(1, 64))
            assert n//4096 <= F(n, 4096) < n//4096+1
            assert int(errors*n) <= errors*n < int(errors*n)+1
    assert t*gap/(64*(1+t*gap))-t*(slack+t)/2 > 0
    h = F(3, 40*64)-F(14, 10*4096)
    assert h > F(8, 10000)
    assert F(1, 3*8192)-tau*F(7, 20) > 0
    assert 2*dyadic(20)+2*dyadic(22)+2*dyadic(20) <= dyadic(15)
    assert h/2 > dyadic(15)*F(7, 10)
    assert F(9, 10)+F(1, 10*4) == F(37, 40)
    assert 2*(F(1, 33)+F(32, 33)*F(2, 5)) < 1
    widths, positive = check_syndrome_boundaries()
    # Sections 2.1, 4.1 and 5.4. Cancel omega in the score gap.
    # The noisy audit gap and the exponent in (3) differ by a factor of two.
    A = dyadic(20)
    score_gap = slack - dyadic(21)
    audit_gap = A * tau / 2 - A * tau / 4
    assert score_gap == dyadic(21) and audit_gap == dyadic(84)
    noisy = 0
    for j in (24, 48, 84, 128):
        lam = 1 << j
        n, k = lam**2, lam
        ell = n >> 22
        b = n.bit_length()
        assert syndrome_length(n, b) == outer_length_at_power(2 * j) <= ell
        assert k <= n >> 20 and int(2*A*n)+2*ell+2*k <= n >> 15
        assert 0 < A*tau*n/8 == F(n, 2**85) < A*tau*n/2 == F(n, 2**83) < tau*n
        assert 2 * n * (F(1, 2) - F(1, 4))**2 == n * dyadic(3)
        assert 2 * n * (F(1, 4) - F(1, 8))**2 == n * dyadic(5)
        assert 2 * (n // 4) * score_gap**2 == n * dyadic(43)
        assert 2 * n * (2*A - A)**2 == n * dyadic(39)
        assert 2 * n * audit_gap**2 == n * dyadic(167)
        noisy += 1
        qbits = (lam**5-1).bit_length()
        rows = (lam+1)*qbits+2*lam
        assert rows*lam**2 < 1 << (qbits-2)
        assert rows-1-lam*qbits >= 2*lam
        assert (qbits, rows) == (5*j, (5*j+2)*2**j + 5*j)
        J = 32*lam
        logS = (rows*lam+J*lam)*qbits+rows*J*(2*j+2)
        check_support(lam, J, logS, rows*(lam+J)*qbits)
        traffic = 7*lam**9
        assert ((traffic+lam) << 20)*dyadic(16) == 16*(7*2**(9*j)+2**j) > 2*(traffic+lam)
    return f"{widths} boundary widths, {positive} with inner rows, {noisy} noisy cases"


def test_calls_and_reversals():
    for r0, r1, a, b, c, v in product(range(2), repeat=6):
        pads, pair = (r0, r1), (a, b)
        e = c ^ v
        z = tuple(pair[i] ^ pads[i ^ e] for i in range(2))
        assert z[c] ^ pads[v] == pair[c]
        assert tuple(z[i] ^ pads[i ^ e] for i in range(2)) == pair
        # Non-tautological opposite-pad check: hold inputs, choice, selector,
        # and selected pad fixed while varying the unused pad u in {0, 1}.
        sel_pad = pads[v]
        opp_vals = Counter()
        for unused_pad in (0, 1):
            vpads = (sel_pad, unused_pad) if v == 0 else (unused_pad, sel_pad)
            vz = tuple(pair[i] ^ vpads[i ^ e] for i in range(2))
            assert vz[c] == z[c] and (vz[c] ^ sel_pad) == pair[c]
            opp_vals[vz[1 - c]] += 1
        assert opp_vals == Counter({0: 1, 1: 1})
        # Reversal: both kinds of extracted inputs, including unequal offers.
        j = a ^ b
        assert ((r0, r1)[j] ^ a) == (r0 ^ pair[r0 ^ r1])
        w = v ^ (c & j)
        assert (a ^ w ^ v) == pair[c]
        for reply in (0, 1):
            reverse = (w ^ reply, w ^ reply ^ j)
            assert reverse[c] == v ^ reply
    for bit, known in product(range(2), repeat=2):
        laws = []
        for hidden in (0, 1):
            laws.append(Counter((known ^ bit, hidden ^ pad) for pad in (0, 1)))
        assert laws[0] == laws[1]


def test_mac_and_affine_checks():
    # For every OT choice pattern count the completions of a hidden table
    # accepting a fixed opposite tag. Selected entries can be fixed to zero.
    for m in (3, 6, 9):
        mask = (1 << m)-1
        for choices in range(1 << m):
            assigned = int(weight(choices)*2 > m)
            unseen = choices ^ ((1-assigned)*mask)
            u = weight(unseen)
            assert 2*u >= m
            ok = sum(not (table & unseen) for table in range(1 << m))
            assert ok == 1 << (m-u) and F(ok, 1 << m) <= dyadic((m+1)//2)
    # Distribution at either side of a parity opening depends only on the
    # stated XOR, even when the side depends on both partial sums.
    for count in range(1, 6):
        for rule in range(16):
            laws = {}
            for xs in range(1 << count):
                seen = Counter()
                for left in range(1 << count):
                    right = left ^ xs
                    p, q = weight(left) % 2, weight(right) % 2
                    side = (rule >> (2*p+q)) & 1
                    seen[p, q, side, (left, right)[side]] += 1
                assert laws.setdefault(weight(xs) % 2, seen) == seen
    # Independent parity at all vertices of [0,4/7]^d (multi-affine).
    for d in range(1, 20):
        for num in range(d+1):
            prob = (1+(-F(1, 7))**num)/2
            assert prob >= F(3, 7) and 1-prob/2 <= F(11, 14)
    for x, y, w, a, b, f in product((0, 1), repeat=6):
        alpha, beta = x ^ a, y ^ b
        err = w ^ f ^ (beta & a) ^ (alpha & b) ^ (alpha & beta)
        assert err == (w ^ (x & y) ^ f ^ (a & b))
        assert not (w != x*y and f == a*b and err == 0)


def test_checked_products():
    # Exhaust the anchor comparison including two defective candidates.
    for p, d, v, t, pp, dd, vv, tt in product((0, 1), repeat=8):
        delta, gamma = d ^ dd, v ^ vv
        left = p ^ pp ^ gamma*d
        right = t ^ tt ^ delta*vv
        assert left ^ right == (p ^ t ^ d*v) ^ (pp ^ tt ^ dd*vv)
    for pair in product((0, 1), repeat=2):
        for dec in product((0, 1), repeat=2):
            if pair != dec:
                failed = sum(f and pair[j] != dec[j]
                             for f, j in product((0, 1), repeat=2))
                assert failed >= 1
    for v, t, declared, ret in product((0, 1), repeat=4):
        if (v, t) != (declared, ret):
            failed = sum(f and (t if declared == v else other) != ret
                         for f, other in product((0, 1), repeat=2))
            assert failed >= 1
    # 2 by 2 array after block checks, including arbitrary anchor values.
    words = list(product((0, 1), repeat=4))
    for p, d, v in product(words, repeat=3):
        t = tuple(x ^ y*z for x, y, z in zip(p, d, v))
        rows = []
        for k in (0, 2):
            pi = p[k] ^ p[k+1]
            vi = v[k] ^ v[k+1]
            ti = t[k] ^ t[k+1] ^ (d[k] ^ d[k+1])*v[k+1]
            assert ti == pi ^ d[k]*vi
            rows.append((pi, vi, ti))
        (p0, v0, t0), (p1, v1, t1) = rows
        assert t0 ^ t1 == p0 ^ p1 ^ (v0 ^ v1)*d[2] ^ (d[0] ^ d[2])*v0
    # Reveal any one anchor, all prescribed differences and no other anchor.
    for dirty in range(4):
        counter_a, counter_b = Counter(), Counter()
        for x in words:
            v0, v1 = x[0] ^ x[1], x[2] ^ x[3]
            counter_a[(x[dirty], v0 ^ v1), v0] += 1
            counter_b[(x[dirty], x[0] ^ x[1], x[2] ^ x[3]), x[0] ^ x[2]] += 1
        for ctr in (counter_a, counter_b):
            assert all(n == ctr[view, 1-bit] for (view, bit), n in ctr.items())


def cross_shares(x, y, p, d, v):
    alpha, beta, t = x ^ d, y ^ v, p ^ (d & v)
    return p ^ beta*d ^ alpha*beta, t ^ alpha*v, alpha, beta


def test_circuit_and_simulation():
    for xa, xb, ya, yb, p, d, v, pp, dd, vv in product((0, 1), repeat=10):
        a, b, alpha, beta = cross_shares(xa, yb, p, d, v)
        aa, bb, gamma, delta = cross_shares(ya, xb, pp, dd, vv)
        za, zb = xa*ya ^ a ^ aa, xb*yb ^ b ^ bb
        target = (xa ^ xb)*(ya ^ yb)
        assert a ^ b == xa*yb and aa ^ bb == ya*xb
        assert za ^ zb == target
        assert (target ^ za, target ^ zb) == (zb, za)
        assert alpha ^ d == xa and beta ^ v == yb
        assert gamma ^ dd == ya and delta ^ vv == xb
    # Compare the honest openings and local output shares to their simulated
    # distribution with either party's two correlations fixed adversarially.
    for party, x, y, a, b in product((0, 1), repeat=5):
        actual, simulated = Counter(), Counter()
        for coin in (0, 1):
            if party == 0:
                sa, sb, u, h = cross_shares(x, y, a, b, coin)
                ss = a ^ coin*b ^ (x ^ b)*coin
                actual[h, sa, sb] += 1
            else:
                sa, sb, h, u = cross_shares(x, y, a ^ coin*b, coin, b)
                ss = a ^ coin*b
                actual[h, sb, sa] += 1
            simulated[coin, ss, x*y ^ ss] += 1
        assert actual == simulated
    # Two-gate circuit with fan-out, repeated output and a complemented wire.
    for x, y, z in product((0, 1), repeat=3):
        def add(a, b):
            return a[0] ^ b[0], a[1] ^ b[1]
        def gate(a, b, masks):
            u = cross_shares(a[0], b[1], *masks[:3])
            v = cross_shares(b[0], a[1], *masks[3:])
            return tuple(a[i]*b[i] ^ u[i] ^ v[i] for i in (0, 1))
        for coins in product((0, 1), repeat=12):
            xy = gate((x, 0), (0, y), coins[:6])
            out = gate(add(xy, (1, 0)), add(xy, (z, 0)), coins[6:])
            w = (1 ^ x*y)*(x*y ^ z)
            assert tuple(total(pair) for pair in (xy, out, xy)) == (x*y, w, x*y)


def test_output_packets_and_abort():
    # Reduced pair count, arbitrary spent set below half, ties to zero.
    for num in (4, 5, 8):
        mask = (1 << num)-1
        for spent in range(1 << num):
            if weight(spent)*2 >= num:
                continue
            live = mask ^ spent
            for sums in range(1 << num):
                for b in (0, 1):
                    if (sums & live) == b*live:
                        assert b == int(weight(sums)*2 > num)
    # Output opening after a parity check on the copy and its parent. All
    # unspent pairs (both halves) are opened. A spent pair never returns.
    for bit, side in product((0, 1), repeat=2):
        real, ideal = Counter(), Counter()
        for r, s, t in product((0, 1), repeat=3):
            v = r ^ s
            real[v, r ^ side*bit, s ^ side*bit, bit, t, t ^ bit] += 1
            ideal[r, s, s ^ r, bit, t, t ^ bit] += 1
        assert real == ideal
    # Whole packets; status 0=missing, 1=bad, 2=valid (also for empty lists).
    for corrupt, early, size, output, own in product((0, 1), repeat=5):
        vector = (output,)*size
        packet = tuple(v ^ own for v in vector)
        assert tuple(v ^ own for v in packet) == vector
        for status in (0, 1, 2):
            # 0 corrupt Alice, 1 corrupt Bob. A bad first packet suppresses
            # the response; no bad second packet retroactively revokes a view.
            sees = not early and (corrupt == 1 or status == 2)
            receives = not early and status == 2
            real = (packet if sees else None, vector if receives else None)
            if early:
                ideal = (None, None)
            elif corrupt == 0 and status != 2:
                ideal = (None, None)
            else:
                ideal = (packet, vector if status == 2 else None)
            assert real == ideal
            if receives:
                assert sees and real[1] is not None
            if not early and corrupt and status != 2:
                assert real[0] is not None and real[1] is None


def test_circuit_caps():
    for lam in (1, 2, 5, 16, 256, 512, 1024):
        s, l, m = lam+1, 16*lam, 3*lam
        n = s**3
        check = 4*s*s*(s-1)+s*(s-1)+s-1
        assert check <= 5*n
        for inputs, gates, outputs in ((0, 0, 0), (3, 0, 4), (2, 1, 1),
                                      (13, 9, 0), (lam, lam**2, 2*lam)):
            cross = loc = 2*gates
            regs = inputs+20*n*cross+(1+3*lam)*loc+outputs
            forms = (25*n+2)*cross+3*lam*loc+outputs
            pairs = 8*l*(forms+1)
            receipts = 2*pairs*regs
            calls = max(1, 4*n*cross+m*receipts)
            assert 8*l*forms < pairs and pairs-l*forms > pairs//2
            assert outputs*2*(pairs-l) <= receipts
            assert calls >= 1 and calls >= 4*n*cross+6*lam*pairs*regs
            for tests in (0, n, 3*n, 4*n):
                assert (4*n-tests < n) == (tests > 3*n)
                used = (4*n+4*tests+check+2)*cross+3*lam*loc+outputs
                assert used <= forms
            # Eq. (13), with exhaustion of any index sampler.
            error = (receipts*dyadic((m+1)//2)+forms*F(11, 14)**l+
                     loc*dyadic(lam)+cross*F(3, 4)**lam+
                     l*forms*regs*dyadic(2*lam))
            if lam >= 512:
                assert error < dyadic(lam//4)
    for lam in (1, 2):
        n = (lam+1)**3
        shortage = F(sum(comb(4*n, j) for j in range(n)), 1 << (4*n))
        assert shortage**2 < F(1, 3**n)  # e < 3


def test_erase_prefix_and_modes():
    # Two alternatives of two bits each. No distributional assumption on
    # fixed hash outputs. Check the exact coupling even for a header-dependent
    # command. On certified E the coupling is NOT used for disclosed B.
    for messages, hashes in product(range(16), repeat=2):
        real, dummy = Counter(), Counter()
        for unlock in range(16):
            Y = messages ^ unlock ^ hashes
            translated = messages ^ unlock
            assert Y == translated ^ hashes
            assert Y ^ hashes ^ unlock == messages
            real[Y, Y % 3] += 1
            dummy[unlock ^ hashes, (unlock ^ hashes) % 3] += 1
            for choice in (0, 1):
                def at(x):
                    return (x >> (2*choice)) & 3
                selected = at(unlock ^ hashes)
                assert selected == at(messages) ^ at(Y)
                assert at(Y) ^ selected == at(messages)
        assert real == dummy
    # Constant-character experiment: BOTH masks replaced, same disclosed B.
    for messages in range(16):
        assert Counter((b, b ^ messages ^ h) for b, h in product(range(16), repeat=2)) == \
               Counter((b, b ^ h) for b, h in product(range(16), repeat=2))
    for mode in ('D', 'E', 'stop'):
        for prefix, valid, opened, call_ok in product((0, 1), repeat=4):
            for certificates in product((0, 1), repeat=4):
                disclose = bool(prefix and mode == 'E' and valid and all(certificates))
                query = bool(prefix and mode == 'D' and opened)
                output = bool(query and call_ok)
                assert not (disclose and query)
                if mode == 'E':
                    assert not output and not query
                    if not all(certificates) or not valid:
                        assert not disclose
                if mode != 'E':
                    assert not disclose
                if not prefix or mode == 'stop':
                    assert not (query or output or disclose)
    # Strict checked-error boundary and zero padding on tests.
    def accept(tests, ones, raw, word, T):
        return not (word & tests) and weight((raw ^ word) & ones) <= T
    for T in range(4):
        assert accept(16, 15, 0, (1 << T)-1, T)
        assert not accept(16, 15, 0, (2 << T)-1, T)
        assert not accept(16, 15, 0, 16, T)
        assert accept(16, 15, 0, 32, T)


def test_erase_budgets():
    for lam in (17, 129, 257, 1 << 16, 1 << 32, (1 << 38)+1, 1 << 64):
        s0 = (lam-1).bit_length()
        n = lam**4
        chunk = s0**2
        T = n >> 62
        assert T*(1 << 62) <= n < (T+1)*(1 << 62)
        assert n >= chunk and n <= (1 << (n-1).bit_length()) < 2*n
        for k in (1, chunk-1, chunk, chunk+1, lam, lam**3+1):
            b = (k+chunk-1)//chunk
            assert (b-1)*chunk < k <= b*chunk
            for q in (1, 3, lam):
                groups = 2*q*b
                assert 2*q*k <= groups*chunk < 2*q*(k+chunk)
                assert groups*(n+chunk) == groups*n + 2*q*b*chunk
                assert 2*groups == 4*q*b  # two columns, no conditioning loss
        # D2, D3 and D11 for the no-syndrome parameters of the protocol.
        u, s = dyadic(23), dyadic(78)
        assert u*s*dyadic(51)-s*s == 15*s*s
        assert (u+dyadic(62))*F(7, 10)+u/4+dyadic(12) < F(1, 3072)
        if s0 >= 32:
            a = 8*s0
            assert (1152*a) << (2*s0) <= n
            num = (2*n*n*(n+1)**2)**2 * (1152*a)**(2*a)
            assert num << (2*chunk+1+2*s0) < n**(2*a)
            assert 1+(n+1)*3**(2*a) <= 1+(n+1)*(1 << (4*a))


# Bilateral deletion, public receipts and local verification.
def check(condition, name):
    if not condition:
        raise AssertionError(name)


def parity(x):
    return bin(x).count("1") & 1


def binary(rows, x):
    return sum(parity(row & x) << j for j, row in enumerate(rows))


def constants():
    s, gap = F(1, 4096), F(1, 65536)
    # Honest preparation in (B19), with the test minimum and both counts.
    assert 2*(F(1, 2)-F(1, 4))**2 == F(1, 8)
    assert 2*(F(1, 4)-F(1, 8))**2 == F(1, 32)
    assert 2*F(1, 4)*gap**2 == dyadic(32)/2
    check(F(1, 64) / (24 + s) > (gap + s) / 2, "positive beta")
    lower = F(7, 64 * 8) - F(2, 4096)
    check(lower > F(1, 100) and lower / 2 > F(1, 65536), "gamma")
    check(8 * 8 * 8 < 24**2, "CHSH loss coefficient")
    for lam in [2, 8, 16, 32, 64, 127, 128, 1024]:
        b = (lam**5 - 1).bit_length()
        ell = lam * b
        m = (lam + 1) * b + 2 * lam
        check(m - ell == b + 2 * lam, "step size")
        if lam >= 16:
            check(2 * m * lam**2 + 1 < 1 << b, "interval fraction")
        for p in [1, lam, 7 * lam**2]:
            d = p + 2 * ell + 3 * lam
            n = (d + lam) << 16
            t = 2 * n + d * n + d
            check(n % 4096 == 0 and d * 65536 < n, "cuts")
            check(2 * ell + lam + p - d == -2 * lam, "payload entropy")
            check(2 * ell + t - (2 * ell + t + 2 * lam) == -2 * lam,
                  "commitment entropy")
    # Even modulus. The intervals including both endpoints have 2*bnd+1 points.
    for q, bnd in [(8, 2), (16, 5)]:
        for z in product([-1, 0, 1], repeat=2):
            if not any(z):
                continue
            hist = Counter((z[0]*a + z[1]*b) % q
                           for a, b in product(range(q), repeat=2))
            check(set(hist.values()) == {q}, "unit coordinate")
            check(sum(v for a, v in hist.items() if min(a, q-a) <= bnd)
                  == (2*bnd + 1)*q, "closed circular interval")


# Small exact real matrices. Matrix products are ordered.
def mat(n, rule):
    return tuple(tuple(F(rule(i, j)) for j in range(n)) for i in range(n))


def eye(n):
    return mat(n, lambda i, j: int(i == j))


def add(*ms):
    return mat(len(ms[0]), lambda i, j: sum(m[i][j] for m in ms))


def matrix_scale(a, m):
    return mat(len(m), lambda i, j: a * m[i][j])


def sub(a, b):
    return add(a, matrix_scale(-1, b))


def transpose(a):
    return tuple(zip(*a))


def matrix_product(a, *bs):
    for b in bs:
        n = len(a)
        a = mat(n, lambda i, j: sum(a[i][k] * b[k][j] for k in range(n)))
    return a


def kron(a, b):
    n = len(b)
    return mat(len(a) * n, lambda i, j: a[i//n][j//n] * b[i % n][j % n])


def det(a):
    if not a:
        return 1
    return sum((-1)**j * val * det(tuple(row[:j] + row[j+1:] for row in a[1:]))
               for j, val in enumerate(a[0]) if val)


def matrix_psd(a):
    check(a == transpose(a), "symmetric matrix")
    for r in range(1, len(a)+1):
        for idx in combinations(range(len(a)), r):
            minor = tuple(tuple(a[i][j] for j in idx) for i in idx)
            if det(minor) < 0:
                return False
    return True


def reflection(a, b, c):
    check(a*a + b*b == c*c, "reflection parameters")
    return ((F(a, c), F(b, c)), (F(b, c), F(-a, c)))


def proj(unit, a, bit):
    return matrix_scale(F(1, 2), add(unit, matrix_scale((-1)**bit, a)))


def central(a, b):
    return matrix_scale(F(1, 2), add(matrix_product(a, b), matrix_product(b, a)))


I2, I4 = eye(2), eye(4)
OBS_Z, OBS_X = reflection(1, 0, 1), reflection(0, 1, 1)
OBS_R = reflection(3, 4, 5)
OBS_J = reflection(5, 12, 13)


def slot_bounds():
    for a in (OBS_X, OBS_R, OBS_J, OBS_Z, matrix_scale(-1, OBS_Z), matrix_scale(-1, OBS_R)):
        c = central(OBS_Z, a)
        d = matrix_product(c, c)
        check(matrix_product(a, a) == I2 and matrix_product(c, a) == matrix_product(a, c), "functional calculus")
        for b in (OBS_X, OBS_J, OBS_Z):
            s = add(kron(OBS_Z, add(OBS_R, b)), kron(a, sub(OBS_R, b)))
            rhs = sub(matrix_scale(8, I4), matrix_scale(2, kron(d, I2)))
            check(matrix_psd(sub(rhs, matrix_product(s, s))), "CHSH square")
        f2 = sub(I2, matrix_scale(F(1, 8), d))
        for bit, pi in product(range(2), repeat=2):
            p = proj(I2, OBS_Z, bit)
            q = proj(I2, a, pi)
            wrong = sub(I2, q)
            compressed = matrix_product(p, add(q, matrix_scale(F(1, 4), wrong)), p)
            y = matrix_scale((-1)**(bit + pi), c)
            check(compressed == matrix_product(p, add(matrix_scale(F(5, 8), I2),
                                           matrix_scale(F(3, 8), y))), "compression")
            check(matrix_psd(sub(matrix_scale(F(7, 8), p), matrix_product(f2, compressed))),
                  "small row contraction")
            mean = matrix_scale(F(1, 2), add(add(q, matrix_scale(F(3, 2), wrong)),
                                      add(q, matrix_scale(F(1, 2), wrong))))
            check(mean == I2, "mismatch tilt")
    # Ideal EPR correlators, scaling each second observable by sqrt(2).
    for x, y in product(range(2), repeat=2):
        corr = kron((OBS_Z, OBS_X)[x], add(OBS_Z, matrix_scale((-1)**y, OBS_X)))
        check(sum(corr[i][j] for i in (0, 3) for j in (0, 3))
              == 2 * (-1)**(x*y), "EPR correlator")


def step(parent, a0, a1, bit, pi):
    c = central(a0, a1)
    d = matrix_product(c, c)
    p = proj(parent, a0, bit)
    return p, {(i, j): matrix_product(p, filt, proj(parent, a1, pi ^ j))
               for i, filt in enumerate([sub(parent, d), d]) for j in (0, 1)}


def ordered(second, first):
    out = defaultdict(lambda: matrix_scale(0, I4))
    for (i, j), b in second.items():
        for (k, l), a in first.items():
            out[i+k, j+l] = add(out[i+k, j+l], matrix_product(b, a))
    return out


def parseval_grid(poly, a, b):
    # Four roots of unity on each circle, computing complex values in pairs.
    direct = F(0)
    for u, v in product(range(4), repeat=2):
        parts = [matrix_scale(0, I4) for _ in range(2)]
        for (i, j), m in poly.items():
            k = (u*i + v*j) % 4
            parts[k % 2] = add(parts[k % 2],
                               matrix_scale((-1)**(k//2) * a**i * b**j, m))
        direct += sum(c*c for val in parts for row in val for c in row)
    coeff = sum(a**(2*i) * b**(2*j) * c*c for (i, j), m in poly.items()
                for row in m for c in row)
    check(direct == 16 * coeff, "two-circle Parseval")


def ordered_paths():
    # A first measurement with different angles on two summands. The
    # second measurement mixes summands inside the actual answer corner.
    a0 = kron(I2, OBS_Z)
    a1 = add(kron(proj(I2, OBS_Z, 0), OBS_R), kron(proj(I2, OBS_Z, 1), OBS_X))
    physical, rows = [], []
    order_matters = False
    interference = False
    for left, right in product(range(2), repeat=2):
        parent, p1 = step(I4, a0, a1, left, 1)
        q = proj(I2, OBS_Z, left)
        b0 = kron(OBS_J if left else OBS_X, q)
        b1 = kron(OBS_R if left else OBS_J, q)
        leaf, p2 = step(parent, b0, b1, right, 0)
        poly = ordered(p2, p1)
        check(add(*poly.values()) == leaf, "physical nested path at one")
        physical.append(leaf)
        order_matters |= poly != ordered(p1, p2)
        parseval_grid(poly, F(3, 5), F(1, 2))
        selected = [v for (i, j), v in poly.items() if i <= 1 and j <= 1]
        m = add(*selected)
        row = matrix_product(transpose(m), m)
        rows.append(row)
        incoherent = add(*(matrix_product(transpose(v), v) for v in selected))
        interference |= row != incoherent
    check(add(*physical) == I4 and order_matters and interference,
          "noncommutation and coherent truncation")
    check(any(matrix_product(l, r) != matrix_product(r, l) for l in rows for r in rows),
          "noncommuting rows")
    terms = []
    for u in range(4):
        signed = add(*(matrix_scale((-1)**parity(u & i), row)
                       for i, row in enumerate(rows)))
        terms.append(matrix_product(signed, signed))
    check(matrix_scale(F(1, 4), add(*terms)) == add(*(matrix_product(r, r) for r in rows)),
          "ordered Walsh cancellation")


def hiding_and_openings():
    # A small, deliberately uneven fiber map. Enumerate all matrix choices,
    # including the zero map, and keep the true (or default) opening.
    d, t, a = 5, 2, 1
    fibers = defaultdict(list)
    for x in range(1 << d):
        fibers[int(x % 5 == 0)].append(x)
    l1 = F(0)
    extended = F(0)
    empty = False
    for fiber in fibers.values():
        collision = F(0)
        s = len(fiber)
        for u in product(range(1 << d), repeat=t):
            bins = defaultdict(list)
            for x in fiber:
                bins[3 ^ binary(u, x)].append(x)
            collision += sum(F(len(z)**2, s*s) for z in bins.values())
            for mask in range(1 << t):
                z = bins[mask]
                m1, m2 = F(len(z)), F(s, 1 << t)
                l1 += abs(m1 - m2)
                if z:
                    extended += sum(abs(F(1) - m2/len(z)) for _ in z)
                else:
                    empty = True
                    extended += m2
        check(collision / (1 << (d*t)) - F(1, 1 << t)
              == (1 - F(1, 1 << t))/s, "fiber collision identity")
    tv = l1 / (2 << (d*(1+t)))
    check(l1 == extended and empty, "conditional openings including empty fibers")
    check(0 < 4 * tv**2 <= F(1 << (a+t), 1 << d), "statistical hiding")


def defer_key():
    # Uniformity of (L,X) at each fixed r. Keep a selective decision and
    # test the payload replacement with the seed and actual B in the record.
    n, d = 3, 2
    Ls = list(product(range(1 << n), repeat=d))
    for r in range(1 << n):
        pairs = Counter((l, b ^ binary(l, r)) for l in Ls for b in range(1 << d))
        check(len(pairs) == len(Ls) << d and set(pairs.values()) == {1},
              "change of coordinates")
    for error in range(1, 1 << n):
        for width in range(1, d+1):
            good = sum(binary(l[:width], error) == 0 for l in Ls)
            check(good * (1 << width) == len(Ls), "read check")
    real, deferred = Counter(), Counter()
    for r, m, u, l, b in product(range(8), range(2), range(4), Ls, range(4)):
        x = b ^ binary(l, r)
        c = x & 1, u, m ^ parity(u & x)
        ok = (sum(c) + (r & 1)) % 3 == 0
        real[m, c, (l, b) if ok else None] += 1
        x = b  # The same loop enumerates an independent uniform X.
        c = x & 1, u, m ^ parity(u & x)
        ok = (sum(c) + (r & 1)) % 3 == 0
        deferred[m, c, (l, x ^ binary(l, r)) if ok else None] += 1
    check(real == deferred, "stopped and accepted laws")
    # After replacing Lr by independent uniform, B can be drawn on its own.
    for x in range(4):
        check(Counter(x ^ pad for pad in range(4)) == Counter(range(4)),
              "post-replacement B")


def adaptive_labels():
    # A two-bit primary digest followed by a peer-chosen two-bit question.
    # Each label pair permits two guesses of a hidden six-bit word.
    buckets = defaultdict(list)
    for w in range(64):
        y0 = ((w >> 2) ^ w) & 3
        y1 = ((w >> y0) ^ (w >> 4)) & 3
        buckets[y0, y1].append(w)
    q = 2
    hits = sum(min(q, len(bucket)) for bucket in buckets.values())
    check(0 < hits <= q * 16, "adaptive guesses")
    # Small variant of a stopped measurement. Conditional bias is one
    # even though the surviving mass may be tiny.
    p = F(1, 256)
    check((abs(p-0) + abs(0-p))/2 == p and p/p == 1, "substate accounting")


def gf_mul(x, y):
    # GF(16), in the binary polynomial basis modulo Z^4 + Z + 1.
    acc = 0
    while y:
        if y & 1:
            acc ^= x
        y >>= 1
        x <<= 1
        if x & 16:
            x ^= 19
    return acc


def fingerprint(bits, point):
    value = 1
    for bit in reversed(bits):
        value = gf_mul(value, point) ^ bit
    return value


def private_check():
    check(all(len({gf_mul(x, y) for y in range(16)}) == 16
              for x in range(1, 16)), "field permutations")
    words = [w for n in range(5) for w in product(range(2), repeat=n)]
    tags = {w: [fingerprint(w, a) for a in range(16)] for w in words}
    for x, y in combinations(words, 2):
        count = sum(a == b for a, b in zip(tags[x], tags[y]))
        check(count <= max(len(x), len(y)), "roots including length changes")
    x = (0, 0, 1)
    attempts = [x, (1, 0, 1), (0, 1), (0, 0, 1, 0)]
    bad = {a for a in range(16) for y in attempts
           if y != x and tags[x][a] == tags[y][a]}
    check(len(bad) <= sum(max(len(x), len(y)) for y in attempts if y != x),
          "first false acceptance")


# Tiny protocol fixtures using the same block update. The second matrix
# can be the all-zero map to model a degenerate self-selected key.
# Bit strings have one byte per bit in memory. Slots and tuple boundaries
# below have fixed schemas, with variable data length-delimited by wire().
WIDTH = 16
STEP = 240
SIGLEN = 48
DIGESTS = 2 * WIDTH


def bits(value, size):
    check(0 <= value < 1 << size, "canonical integer")
    return tuple(int(c) for c in format(value, "0%db" % size))


def flip(x, i=0):
    return x[:i] + (1-x[i],) + x[i+1:]


def wire(x):
    if isinstance(x, int):
        return "0" + format(x, "016b")
    if isinstance(x, bytes):
        return "10" + format(len(x), "024b") + "".join(format(y, "08b") for y in x)
    if isinstance(x, tuple):
        if x and all(isinstance(y, int) and y in (0, 1) for y in x):
            return "110" + format(len(x), "024b") + "".join(map(str, x))
        return "111" + format(len(x), "024b") + "".join(wire(y) for y in x)
    raise TypeError(type(x))


def framed(data):
    return "0" * ((-2*len(data)-1) % STEP) + data + "0" + "1"*len(data)


def digest(matrix, data):
    w = framed(data)
    state = "0"*WIDTH
    for j in range(0, len(w), STEP):
        block = state + w[j:j+STEP]
        state = format(sum(v for v, bit in zip(matrix, block) if bit == "1")
                       % (1 << WIDTH), "016b")
    return tuple(map(int, state))


def digest_pair(mats, data):
    return tuple(digest(a, data) for a in mats)


def sign_stage(mats, priv, who, slot, body):
    indices = digest(mats[who], wire((who, slot, body)))
    return tuple(priv[who][slot][j][b] for j, b in enumerate(indices))


def signature_ok(mats, arrays, who, slot, body, sig, primary_only=False):
    indices = digest(mats[who], wire((who, slot, body)))
    if len(sig) != WIDTH:
        return False
    for j, (b, z) in enumerate(zip(indices, sig)):
        if len(z) != SIGLEN or any(x not in (0, 1) for x in z):
            return False
        wanted = arrays[who][slot][j][b]
        got = digest_pair(mats, "".join(map(str, z)))
        if got[who] != wanted[who] or (not primary_only and got != wanted):
            return False
    return True


def bitxor(a, b):
    check(len(a) == len(b), "XOR arity")
    return tuple(x ^ y for x, y in zip(a, b))


def bitmat(rows, x):
    return tuple(sum(u*v for u, v in zip(row, x)) % 2 for row in rows)


def randbits(rng, n):
    return bits(rng.getrandbits(n), n)


def randmat(rng, t, n):
    return tuple(randbits(rng, n) for _ in range(t))


def hash_bits(mats, x):
    return digest_pair(mats, "".join(map(str, x)))


def capsule(rng, mats, payload):
    # Reduced slot counts, check length and salt overhead.
    theta = (0, 0, 0, 1, 1, 0, 1, 0)
    a = randbits(rng, 8)
    r = tuple(v if j >= 2 and not theta[j] else 0 for j, v in enumerate(a))
    a1 = tuple(v * b for v, b in zip(a, theta))
    pi = tuple(0 if j < 2 else (v if theta[j] else 1)
               for j, v in enumerate(a))
    d = DIGESTS + len(payload) + 6
    l = randmat(rng, d, 8)
    b = randbits(rng, d)
    u = randmat(rng, len(payload), d)
    x = bitxor(b, bitmat(l, r))
    k = theta + a1 + sum(l, ()) + b
    z = randbits(rng, len(k)+DIGESTS+4)
    v = randmat(rng, len(k), len(z))
    commitment = (hash_bits(mats, z), v, bitxor(k, bitmat(v, z)))
    c = (hash_bits(mats, x), x[:2], u, bitxor(payload, bitmat(u, x)), commitment)
    return c, (k, z), pi, r


def key_ok(mats, c, opening, pi):
    k, z = opening
    h, v, y = c[4]
    if len(z) != len(v[0]) or len(k) != len(v) or hash_bits(mats, z) != h:
        return False
    if bitxor(k, bitmat(v, z)) != y:
        return False
    th, a1 = k[:8], k[8:16]
    if th[:2] != (0, 0) or not 0 < sum(th) < 6:
        return False
    if any(bit and not t for bit, t in zip(a1, th)):
        return False
    if pi is None:  # READ still checks the opening and its padding.
        return True
    return (len(pi) == 8 and pi[:2] == (0, 0)
            and a1 == tuple(bit*t for bit, t in zip(pi, th)))


def read(mats, c, opening, r):
    k = opening[0]
    d = len(c[2][0])
    l = tuple(k[16+8*i:24+8*i] for i in range(d))
    x = bitxor(k[-d:], bitmat(l, r))
    if x[:2] != c[1] or hash_bits(mats, x) != c[0]:
        return None
    return bitxor(c[3], bitmat(c[2], x))


def accepts(root, rec):
    # Fixed-size two-direction fixture, in issuer order within the record.
    body, sigs = rec
    start, responses, openings = body
    header, header_sigs = start
    context, mats, arrays, ciphertexts = header
    who = root[0]
    if (mats[who], tuple(tuple(tuple(v[who] for v in pair) for pair in slot)
                         for slot in arrays[who]), context) != root[1:]:
        return False
    if not context or any(len(pair) != 2 for pair in
                          (header_sigs, responses, openings, sigs)):
        return False
    for i in (0, 1):
        if not signature_ok(mats, arrays, i, 0, header, header_sigs[i]):
            return False
        (command, pi), sig = responses[i]
        if command not in (b"erase", b"read") or (command == b"read" and pi != ()):
            return False
        if command == b"erase" and (not isinstance(pi, tuple) or len(pi) != 8):
            return False
        if not signature_ok(mats, arrays, 1-i, 1, (start, i, (command, pi)), sig):
            return False
        if not key_ok(mats, ciphertexts[i], openings[i],
                      pi if command == b"erase" else None):
            return False
        if not signature_ok(mats, arrays, i, 2, body, sigs[i]):
            return False
    return True


def receipt_material(bad_role, case):
    # Distinct setup for each execution, even when the same role is honest.
    rng = Random(2031 + bad_role + 2 * case)
    parties = (0, 1)
    mats = tuple(tuple(0 if i == bad_role else rng.getrandbits(WIDTH)
                       for _ in range(WIDTH + STEP)) for i in parties)
    priv = tuple(tuple(tuple(tuple(randbits(rng, SIGLEN) for _ in parties)
                             for _ in range(WIDTH)) for _ in range(3))
                 for _ in parties)
    arrays = tuple(tuple(tuple(tuple(hash_bits(mats, v) for v in pair)
                               for pair in slot) for slot in key) for key in priv)
    honest = 1 - bad_role
    primary = tuple(tuple(tuple(h[honest] for h in pair)
                          for pair in slot) for slot in arrays[honest])
    context = b"example/%d" % (case + 1)
    root = honest, mats[honest], primary, context
    msgs = ((1, 0, 0), (0, 1, 1, 1))
    caps = [capsule(rng, mats, msg) for msg in msgs]
    ciphertexts, opens, words, data = map(tuple, zip(*caps))
    header = (context, mats, arrays, ciphertexts)
    head_sigs = tuple(sign_stage(mats, priv, i, 0, header) for i in parties)
    return root, priv, (header, head_sigs), msgs, opens, words, data


def protocol_fixture(bad_role):
    parties = (0, 1)
    honest = 1 - bad_role
    root, priv, start, msgs, opens, words, data = receipt_material(bad_role, 0)
    header, head_sigs = start
    _, mats, arrays, ciphertexts = header
    for i in parties:
        check(read(mats, ciphertexts[i], opens[i], data[i]) == msgs[i],
              "same key on READ")
        check(key_ok(mats, ciphertexts[i], opens[i], words[i]), "opening")
        check(not key_ok(mats, ciphertexts[i], opens[i], flip(words[i], 3)),
              "tested bit changed")
        check(key_ok(mats, ciphertexts[i], opens[i], flip(words[i], 2)),
              "raw proof alone leaves a free position")
    ds = tuple((b"erase", pi) for pi in words)
    responses = tuple((ds[i], sign_stage(mats, priv, 1-i, 1, (start, i, ds[i])))
                      for i in parties)
    body = (start, responses, opens)
    sigs = tuple(sign_stage(mats, priv, i, 2, body) for i in parties)
    check(accepts(root, (body, sigs)), "two-way receipt")
    # The last signature is outside the signed body. Change a bit of
    # the malicious signer's own signature with a degenerate primary.
    alt = (flip(sigs[bad_role][0]),) + sigs[bad_role][1:]
    check(signature_ok(mats, arrays, bad_role, 2, body, alt, True),
          "primary check alone")
    changed = tuple(alt if i == bad_role else sigs[i] for i in parties)
    check(not accepts(root, (body, changed)), "secondary lock on last signature")
    # Change an unchecked word position and regenerate the peer's own
    # response. The remaining final endorsement must still bind it.
    i = honest
    altered = (b"erase", flip(words[i], 2))
    new = (altered, sign_stage(mats, priv, bad_role, 1, (start, i, altered)))
    alt_responses = tuple(new if a == i else responses[a] for a in parties)
    bad_body = start, alt_responses, opens
    check(not accepts(root, (bad_body, sigs)), "signed body includes full word")
    bad_header = (b"example/2",) + header[1:]
    check(not accepts(root, (((bad_header, head_sigs), responses, opens), sigs)),
          "session substitution")
    bad_d = ((b"read", ()), responses[0][1])
    check(not accepts(root, ((start, (bad_d, responses[1]), opens), sigs)),
          "command substitution")
    for bad_open in [(flip(opens[0][0]), opens[0][1]),
                     (opens[0][0], flip(opens[0][1]))]:
        check(not accepts(root, ((start, responses, (bad_open, opens[1])), sigs)),
              "opening substitution")
    check(not accepts(root, (body, sigs[:1])), "missing signature")


def mixed_receipts(issuer):
    # The honest issuer's direction is the only mark. The peer's plaintext
    # stays fixed and is read using the actual opening, even on a late stop.
    other = 1 - issuer
    root, priv, start, msgs, openings, evidence, data = receipt_material(other, 1)
    _, mats, arrays, ciphertexts = start[0]
    marked = {issuer}
    dummy = tuple((0,) * len(m) if i in marked else m
                  for i, m in enumerate(msgs))
    assert dummy[other] == msgs[other] and dummy[issuer] != msgs[issuer]
    responses = [None, None]
    # Holders send in controller order. No issuer opens on a missing response.
    for holder in (0, 1):
        i = 1 - holder
        cmd = (b"erase", evidence[i]) if i in marked else (b"read", ())
        signed = (start, i, cmd)
        sig = sign_stage(mats, priv, holder, 1, signed)
        assert signature_ok(mats, arrays, holder, 1, signed, sig)
        responses[i] = (cmd, sig)
        if holder == 0:
            partial = tuple(r for r in responses if r is not None)
            assert not accepts(root, ((start, partial, ()), ()))
    responses = tuple(responses)
    sent, decisions, recovered = (), set(), {}
    for i in (0, 1):
        (command, pi), _ = responses[i]
        if command == b"erase":
            assert key_ok(mats, ciphertexts[i], openings[i], pi)
            decisions.add(i)
        else:
            assert key_ok(mats, ciphertexts[i], openings[i], None)
            recovered[i] = read(mats, ciphertexts[i], openings[i], data[i])
        sent += (openings[i],)
        # Stop after either opening. A previous release cannot be recalled.
        assert decisions == marked.intersection(range(len(sent)))
        assert recovered == ({other: dummy[other]} if other < len(sent) else {})
        assert not accepts(root, ((start, responses, sent), ()))

    body = start, responses, sent
    sigs = tuple(sign_stage(mats, priv, i, 2, body) for i in (0, 1))
    # The second signer can present a full receipt later even if the first
    # signer never received the return packet. A late replay is identical.
    delivered = (body, sigs[:1])
    assert not accepts(root, delivered)
    assert decisions == marked and set(recovered).isdisjoint(marked)
    late = body, sigs
    wrong_context = root[:-1] + (b"another instance",)
    wrong_key = (issuer, mats[other], root[2], root[3])
    assert [accepts(pin, late) for pin in (root, wrong_key, wrong_context, root)] == [
        True, False, False, True]
    changed = list(responses)
    changed[issuer] = ((b"read", ()), responses[issuer][1])
    assert not accepts(root, ((start, tuple(changed), sent), sigs))
    changed = list(responses)
    changed[other] = ((b"read", evidence[other]), responses[other][1])
    assert not accepts(root, ((start, tuple(changed), sent), sigs))

    # Separate execution. A valid holder signature cannot authorize release
    # on an incorrect checked bit. Preserve a preceding READ opening.
    root2, priv2, start2, _, keys2, proofs2, _ = receipt_material(other, 2)
    _, mats2, arrays2, caps2 = start2[0]
    bad_word = flip(proofs2[issuer], 3)
    replies = []
    for i in (0, 1):
        cmd = (b"erase", bad_word) if i == issuer else (b"read", ())
        record = (start2, i, cmd)
        sig = sign_stage(mats2, priv2, 1-i, 1, record)
        assert signature_ok(mats2, arrays2, 1-i, 1, record, sig)
        replies.append((cmd, sig))
    released = ()
    for i, ((command, pi), _) in enumerate(replies):
        if command == b"erase" and not key_ok(mats2, caps2[i], keys2[i], pi):
            break
        released += (keys2[i],)
    assert released == keys2[:issuer]
    assert not accepts(root2, ((start2, tuple(replies), released), ()))


def bilateral():
    frames = [framed(format(x, "b")) for x in range(40)]
    frames += [framed("0"*i) for i in (0, 50, 119, 120, 500)]
    for x, y in combinations(frames, 2):
        check(not x.endswith(y) and not y.endswith(x), "suffix-free digests")
    for bad_role in (0, 1):
        protocol_fixture(bad_role)
        mixed_receipts(1 - bad_role)


# Multiparty protocols and simulation bounds
MPC_CHECKS = []


def mpc_check(function):
    MPC_CHECKS.append(function)
    return function


def words(n):
    return product((0, 1), repeat=n)


def mpc_parity(n):
    return bin(n).count("1") % 2


def xor_bits(xs):
    return sum(xs) % 2


def add_bits(x, y):
    assert len(x) == len(y)
    return tuple(a ^ b for a, b in zip(x, y))


def uniform(histogram, size):
    assert len(histogram) == size and len(set(histogram.values())) == 1


def identity(n):
    return tuple(tuple(int(i == j) for j in range(n)) for i in range(n))


def mpc_transpose(a):
    return tuple(zip(*a))


def dot(a, b):
    assert len(a) == len(b)
    return sum(x * y for x, y in zip(a, b))


def mm(a, b):
    bt = mpc_transpose(b)
    return tuple(tuple(dot(row, col) for col in bt) for row in a)


def mpc_scale(c, a):
    return tuple(tuple(c * x for x in row) for row in a)


def mpc_plus(a, b):
    assert len(a) == len(b) and len(a[0]) == len(b[0])
    return tuple(tuple(x + y for x, y in zip(s, t)) for s, t in zip(a, b))


def minus(a, b):
    return mpc_plus(a, mpc_scale(-1, b))


def mpc_kron(a, b):
    return tuple(tuple(x * y for x in ar for y in br) for ar in a for br in b)


def trace(a):
    return sum(a[i][i] for i in range(len(a)))


def quadratic(x, a):
    return dot(x, [dot(row, x) for row in a])


@mpc_check
def square_lines_and_chsh():
    i, x, z = identity(2), ((0, 1), (1, 0)), ((1, 0), (0, -1))
    xz = mm(x, z)
    # Y times Y as a tensor is real since Y = i XZ.
    grid = ((mpc_kron(x, i), mpc_kron(i, x), mpc_kron(x, x)),
            (mpc_kron(i, z), mpc_kron(z, i), mpc_kron(z, z)),
            (mpc_kron(x, z), mpc_kron(z, x), mpc_scale(-1, mpc_kron(xz, xz))))
    for number, line in enumerate(grid + mpc_transpose(grid)):
        p = identity(4)
        for a in line:
            assert mpc_transpose(a) == a and mm(a, a) == identity(4)
            assert all(mm(a, b) == mm(b, a) for b in line)
            p = mm(p, a)
        assert p == mpc_scale(-1 if number == 5 else 1, identity(4))
    for a in (o for row in grid for o in row):
        bell = tuple(int(j % 5 == 0) for j in range(16))
        assert quadratic(bell, mpc_kron(a, mpc_transpose(a))) == 4
    a, b = grid[0][0], grid[1][1]
    assert mm(a, b) == mpc_scale(-1, mm(b, a))
    for sign in (1, -1):
        rot = mpc_plus(a, mpc_scale(sign, b))
        assert mm(rot, rot) == mpc_scale(2, identity(4))
    for j in range(6):
        n = 1 << j
        walsh = tuple(tuple((-1) ** mpc_parity(x & y) for y in range(n))
                      for x in range(n))
        assert mm(walsh, mpc_transpose(walsh)) == mpc_scale(n, identity(n))
    assert (8 * F(27, 32) - 4) ** 2 < 8
    assert F(4, (171 * 9) ** 2) > F(1, 10**6)


@mpc_check
def commutant_split_and_gram():
    # The nontracial vector is vec(D), with no normalization to unit mass.
    d = ((F(1, 4), 0), (0, F(4, 9)))
    root = ((F(1, 2), 0), (0, F(2, 3)))
    assert mm(root, root) == d
    c1 = mpc_scale(F(1, 3), ((1, 0), (0, 0)))
    c2 = mpc_scale(F(1, 6), ((1, 1), (1, 1)))
    cs = (c1, c2, minus(identity(2), mpc_plus(c1, c2)))
    assert mm(c1, c2) != mm(c2, c1)
    for a in cs:
        assert a[0][0] >= 0 and a[1][1] >= 0
        assert a[0][0] * a[1][1] >= a[1][0] ** 2
    fs = [mm(root, mm(a, root)) for a in cs]
    states = [mm(d, mm(a, d)) for a in cs]
    gram = [[trace(mm(a, b)) for b in fs] for a in fs]
    for j, k in product(range(3), repeat=2):
        assert gram[j][k] == trace(mm(states[j], cs[k])) >= 0
    p = trace(mm(d, d))
    assert 0 < p < 1 and sum(map(sum, gram)) == p
    # Every cyclicly shifted sum is at most the diagonal weight.
    assert all(sum(row[(j + t) % 3] for j, row in enumerate(gram)) <= trace(gram)
               for t in range(3))
    # Isometric column for two rationally diagonalized positive contractions.
    u = mpc_scale(F(1, 5), ((3, -4), (4, 3)))
    roots = [mm(u, mm(mpc_scale(F(1, 5), r), mpc_transpose(u)))
             for r in (((3, 0), (0, 4)), ((4, 0), (0, 3)))]
    assert mpc_plus(*(mm(a, a) for a in roots)) == identity(2)
    for a in roots:
        assert mm(mpc_kron(a, identity(2)), mpc_kron(identity(2), c2)) == mpc_kron(a, c2)


@mpc_check
def noncommuting_resampling():
    # Effects at each port do not commute. Different ports do.
    p = ((1, 0), (0, 0))
    q = mpc_scale(F(1, 25), ((9, 12), (12, 16)))
    assert mm(p, q) != mm(q, p)
    variants = (p, q, minus(identity(2), p), minus(identity(2), q))
    witnessed_strict = False
    for a, b, c, d in product(variants, repeat=4):
        together = mpc_scale(F(1, 2), mpc_plus(mpc_kron(a, c), mpc_kron(b, d)))
        apart = mpc_scale(F(1, 4), mpc_kron(mpc_plus(a, b), mpc_plus(c, d)))
        for psi in ((1, 2, 3, -1), (1, 0, 0, 1), (0, 0, 0, 0)):
            lhs = quadratic(psi, together) ** 2
            rhs = dot(psi, psi) * quadratic(psi, apart)
            assert lhs <= rhs
            witnessed_strict |= lhs < rhs
    assert witnessed_strict
    # Two resamplings on full two-coordinate questions with cross-coordinate answers.
    for f, g in product(range(4), repeat=2):
        data = []
        for x, y in product(range(4), repeat=2):
            a = ((2 * x + x // 2) & 3) ^ f
            b = ((3 * y) & 3) ^ g
            data.append((x, y, a, b))
        guess = lambda x, y: (x + 2 * y) & 3
        p0 = F(sum(a == b == guess(x, y) for x, y, a, b in data), 16)
        for shown in range(4):
            first = second = 0
            for x, y, a, b in data:
                if a != b:
                    continue
                for xx in range(4):
                    xr = (x & shown) | (xx & (3 ^ shown))
                    first += (guess(xr, y) ^ b) & shown == 0
                    for yy in range(4):
                        yr = (y & shown) | (yy & (3 ^ shown))
                        second += (guess(xr, yr) ^ a) & shown == 0
            assert F(first, 64) >= p0 ** 2
            assert F(second, 256) >= F(first, 64) ** 2


def bounded_exhaustion(size, lam):
    # Sections 3.1, 18.1 and 19.2. Count padded tapes returning one fixed
    # letter, either on the first draw or after a rejected first draw.
    width = 1 << (size - 1).bit_length()
    rejected = width - size
    assert size <= width < 2 * size and 0 <= 2 * rejected < width
    tapes, one = 1, 0
    for _ in range(2 * lam):
        one = tapes + rejected * one
        tapes *= width
    failed = rejected**(2 * lam)
    assert size * one + failed == tapes == width**(2 * lam)
    assert F(one, tapes) <= F(1, size) and F(failed, tapes) <= dyadic(2 * lam)
    return F(failed, tapes)


def pad_budget(k, b, lam):
    # (M1), (M8). The traffic cap is an independent input, fixed before
    # initialization. Retain the stronger rational leakage check (ln 2 < 1).
    delta = F(1, 10**6)
    gamma = F(1, 10**11) * delta**2 / 33
    c = gamma * delta / 512
    assert c == F(1, 16896 * 10**29) and 59185 < c * 10**38 < 59195
    edges, h, l0 = comb(k, 2), lam**2, lam
    r = b + 2 * lam + 4
    j0 = edges * (4 * h + 4 * l0 + 32)
    v = 16 * (2 * r + edges * (b + 1) + j0 + b + 2 * lam + 1) / c
    s = ceil(v)
    n, j1 = s**2, edges * (b + 1) * s
    assert s - 1 < v <= s and s >= r and n >= max(h, 2 / gamma)
    assert c * n >= 2 * s * r + j0 + j1 + b + 2 * lam
    if (k, b, lam) == (3, 1, 128):
        assert (edges, r, j0) == (3, 261, 198240)
        assert s == 53803892736 * 10**29
        assert 28948 * 10**75 < n < 28949 * 10**75

    dimensions, charges = pad_reference(k, b, lam)
    assert (edges, h, l0, r, j0, s, n, j1) == dimensions
    gap = F(2, 3) - F(1, 2)
    assert gap == F(1, 6) > 0 and 2 * ((h + 1) // 2) >= h
    x, y = F(1, 2) - F(27, 32), F(1, 4)
    assert x < 0 and 2 * y**2 > x**2  # omega - 27/32 > 0
    score = (h * (x*x + 2*y*y), h * 2*x*y)
    assert score == (F(249 * lam**2, 1024), F(-176 * lam**2, 1024))
    count = 2 * h * gap**2
    assert count == F(lam**2, 18)
    # Alice asks n+h ternary rows, Bob only n columns. Pad both in (M9).
    failed = bounded_exhaustion(3, lam)
    assert failed == F(1, 4)**(2 * lam)
    eps_q = 2 * edges * (n + h) * failed
    assert edges * ((n + h) + n) * failed <= eps_q
    eps_a = eps_q + edges * (dyadic(l0) + dyadic(lam))
    per_edge = 2 * (n + h) * dyadic(4 * lam)
    assert (eps_q, per_edge, eps_a) == charges
    # Separate honest abort from the statistical replacement cost.
    return eps_a, per_edge, (count, 0), score


@mpc_check
def repetition_and_budget():
    assert 72**2 * F(48, 10**11) < F(1, 64**2)
    assert F(1, 3) + F(2, 3) * F(1, 4) == F(1, 2)
    assert F(2, 3) * F(3, 4) == F(1, 2)
    # Enumerate all scalar restrictions on three independent bits.
    alphabet = tuple(words(3))
    for mask in range(256):
        retained = [x for j, x in enumerate(alphabet) if mask & (1 << j)]
        mass = F(len(retained), 8)
        lengths = [abs(F(2 * sum(x[i] for x in retained), 8) - mass)
                   for i in range(3)]
        # ln(1/p) >= 1-p for 0<p<=1.
        assert dot(lengths, lengths) <= 24 * mass**2 * (1 - mass)
    cases = 0
    for k, b, lam in product((3, 4, 17, 101), (1, 100, 10**12), (1, 3, 128)):
        pad_budget(k, b, lam)
        cases += 1
    return f"{cases} ternary sampler and M9 cases"


def mat_vec(rows, v):
    return sum(mpc_parity(a & v) << j for j, a in enumerate(rows))


def row_image(rows, r):
    acc = 0
    for j, a in enumerate(rows):
        if r & (1 << j):
            acc ^= a
    return acc


def binary_rank(rows):
    pivots = {}
    for val in rows:
        while val:
            j = val.bit_length()
            if j not in pivots:
                pivots[j] = val
                break
            val ^= pivots[j]
    return len(pivots)


@mpc_check
def bilinear_hash_and_low_rank_count():
    s, b = 3, 2
    field = range(1 << s)
    seeds = tuple(product(field, repeat=b))
    ranks = Counter()
    for x in product(field, repeat=s):
        rank = binary_rank(x)
        ranks[rank] += 1
        hits = 0
        xv = [mat_vec(x, v) for v in field]
        for r in seeds:
            rx = tuple(row_image(x, a) for a in r)
            for v in field:
                left, right = mat_vec(rx, v), mat_vec(r, xv[v])
                assert left == right
                hits += left == 0
        assert F(hits, len(seeds) * len(field)) == F(1, 4) + F(3, 4 * 2**rank)
    assert ranks == {0: 1, 1: 49, 2: 294, 3: 168}
    for r in range(1, s + 1):
        assert sum(ranks[j] for j in range(r)) <= 2 ** (2 * s * r)
    # A rank-one difference has excessive collision probability.
    assert F(1, 4) + F(3, 8) == F(5, 8)
    # A fresh tag on any nonzero binary difference.
    for diff in range(1, 8):
        assert sum(mat_vec(m, diff) == 0 for m in seeds) == 16



@mpc_check
def majority_and_affine_openings():
    for m in (3, 6, 9):
        for choices in words(m):
            assigned = int(2 * sum(choices) > m)
            missing = sum(x == assigned for x in choices)
            assert missing >= (m + 1) // 2
    # Each unspent histogram obtained by spending at most 1/8.
    ps = set()
    for total in (8, 16, 24):
        for errors in range(total // 2 + 1):
            for spent in range(total // 8 + 1):
                for spent_bad in range(min(spent, errors) + 1):
                    ps.add(F(errors - spent_bad, total - spent))
    assert min(ps) == 0 and max(ps) == F(4, 7)
    lo, hi = F(1), F(1)
    for _ in range(12):
        ends = [z * (1 - 2 * p) for z in (lo, hi) for p in ps]
        lo, hi = min(ends), max(ends)
        assert (1 + lo) / 2 >= F(3, 7)
        assert 1 - (1 + lo) / 4 <= F(11, 14)
    # Both possible challenges, including a verifier picking from the sums.
    for n in range(1, 6):
        for rule in range(16):
            reps = {}
            for x in words(n):
                view = Counter()
                for left in words(n):
                    right = add_bits(left, x)
                    sums = (xor_bits(left), xor_bits(right))
                    side = (rule >> (2 * sums[0] + sums[1])) & 1
                    opened = (left, right)[side]
                    assert xor_bits(opened) == sums[side]
                    view[sums, side, opened] += 1
                assert reps.setdefault(xor_bits(x), view) == view


@mpc_check
def cross_verifier_consistency():
    for lam in range(1, 5):
        masks = tuple(words(lam))
        for x, y in words(2):
            for first, second in product(masks, repeat=2):
                agree = []
                for c in masks:
                    a = add_bits(first, tuple(b * x for b in c))
                    b = add_bits(second, tuple(bit * y for bit in c))
                    if a == b:
                        agree.append(c)
                if x != y:
                    assert agree == [add_bits(first, second)]
                else:
                    assert len(agree) == (1 << lam if first == second else 0)
        # Adaptive challenges see a fresh mask at every step.
        for x in (0, 1):
            hist = Counter()
            for y in masks:
                prev = 0
                response = []
                for j, a in enumerate(y):
                    c = (prev + j + 1) & 1
                    prev = a ^ (c * x)
                    response.append(prev)
                hist[tuple(response)] += 1
            uniform(hist, 1 << lam)
    ideal = {(0, 0), (1, 1)}
    assert set(words(2)) - ideal == {(0, 1), (1, 0)}


@mpc_check
def local_product_and_sampling():
    for x, y, w, a, b, f in words(6):
        alpha, beta = x ^ a, y ^ b
        claim = w ^ f ^ (beta * a) ^ (alpha * b) ^ (alpha * beta)
        assert claim == w ^ f ^ (x * y) ^ (a * b)
        assert not (f == a * b and claim == 0 and w != x * y)
    for p, d, z0, z1 in words(4):
        if (p, p ^ d) == (z0, z1):
            continue
        fail = sum(flag and (z0, z1)[v] != p ^ (d * v)
                   for flag, v in words(2))
        assert fail >= 1
    for j, w, v, t in words(4):
        if (j, w) == (v, t):
            continue
        fail = sum(flag and t != (w if j == v else other)
                   for flag, other in words(2))
        assert fail >= 1
    assert (0 ^ 1 ^ (0 * 0)) == 1  # both-corrupt false declaration
    # Exact mass with four independently tested defects. Refusals remove mass.
    for d in range(1, 6):
        passes = stops = 0
        for w in words(2 * d):
            ok = all(not (w[i] and w[d + i]) for i in range(d))
            passes += ok
            stops += ok and w[0] == 0
        assert stops <= passes == 3**d


def corr(p, d, v):
    return p, d, v, p ^ (d * v)


def err(a):
    p, d, v, t = a
    return p ^ t ^ (d * v)


def block(a, b):
    p0, d0, v0, t0 = a
    p, d, v, t = b
    delta, gamma = d0 ^ d, v0 ^ v
    return delta, gamma, p0 ^ p ^ gamma * d0, t0 ^ t ^ delta * v


def combine(grid):
    """Equation (M12) on a two-by-two array, including the public openings."""
    rows, opened = [], []
    for left, right in (grid[:2], grid[2:]):
        p, d, v, t = left
        pp, dd, vv, tt = right
        delta = d ^ dd
        opened.append(delta)
        rows.append((p ^ pp, d, v ^ vv, t ^ tt ^ delta * vv))
        assert err(rows[-1]) == 0
    p, d, v, t = rows[0]
    pp, dd, vv, tt = rows[1]
    gamma = v ^ vv
    opened.append(gamma)
    result = p ^ pp ^ gamma * dd, d ^ dd, v, t ^ tt
    assert not err(result)
    return tuple(opened), result


@mpc_check
def block_comparison_and_anchor_secrecy():
    clean = tuple(corr(*z) for z in words(3))
    for a, b in product(words(4), repeat=2):
        _, _, p, q = block(a, b)
        assert p ^ q == err(a) ^ err(b)
        if not err(b) and p == q:
            assert not err(a)
    full, against_a, against_b = (defaultdict(Counter) for _ in range(3))
    for a, b in product(clean, repeat=2):
        view = block(a, b)
        full[view][a[:3]] += 1
        against_a[view, a[:2], b[:2]][a[2]] += 1
        against_b[view, a[2:], b[2:]][a[1]] += 1
    for hist in full.values():
        uniform(hist, 8)
    for hist in list(against_a.values()) + list(against_b.values()):
        uniform(hist, 2)


@mpc_check
def combine_with_one_exposed_block():
    clean = tuple(corr(*z) for z in words(3))
    full = defaultdict(Counter)
    for grid in product(clean, repeat=4):
        msg, z = combine(grid)
        full[msg][z[:3]] += 1
    for hist in full.values():
        uniform(hist, 8)
    # Hold corrupt data and one entire marked block fixed at arbitrary values.
    # By linearity, testing all clean masks for each fixed view is exact here.
    for role in ("A", "B"):
        for ix in range(4):
            views = defaultdict(Counter)
            for grid in product(clean, repeat=4):
                msg, z = combine(grid)
                if role == "A":
                    known = tuple(g[:2] for g in grid)
                    hidden = z[2]
                else:
                    known = tuple(g[2:] for g in grid)
                    hidden = z[1]
                views[known, grid[ix], msg][hidden] += 1
            for hist in views.values():
                uniform(hist, 2)


def use(a, x, y):
    p, d, v, t = a
    alpha, beta = x ^ d, y ^ v
    return p ^ beta * d ^ alpha * beta, t ^ alpha * v


def guarded_prefix(packets, outputs, omit_at):
    # Fixed three-party schedule. Parties 0 and 1 are honest. Party 2
    # withholds readiness from 1 at one slot, if specified. Record each
    # honest send even if one recipient has just become inactive.
    live = (0, 1)
    trace = []
    for slot in range(len(packets) + 1):
        ready = live
        live = tuple(i for i in ready if len(ready) == 2
                     and not (slot == omit_at and i == 1))
        trace.append(("guard", ready, live))
        if not live:
            return trace, (None, None)
        if slot == len(packets):
            return trace, tuple(outputs[i] if i in live else None for i in (0, 1))
        sender, tag, value = packets[slot]
        if sender in live or sender == 2:
            trace.append(("send", sender, tag, value, live))


def multigate_transcript():
    # A reduced trace of the public offsets and share openings, after
    # successful registration and local checks. Omit the proof submessages.
    for seed in range(4):
        rng = Random(6010 + seed)
        # Two full ANDs and two separately refreshed outputs. Reserve all
        # correlations before the input bits and revisit the same tape only
        # across alternative experiments.
        tape = tuple(corr(*randbits(rng, 3)) for _ in range(2*6 + 2*3))
        for x, y, z, rho0, rho1 in words(5):
            cells = iter(enumerate(tape))
            packets = []

            def contribution(i, j, a, b):
                slot, cell = next(cells)
                alpha, beta = a ^ cell[1], b ^ cell[2]
                packets.append((i, (slot, "alpha"), alpha))
                packets.append((j, (slot, "beta"), beta))
                left, right = use(cell, a, b)
                assert left ^ right == a * b
                return left, right

            def gate(a, b):
                shares = [u * v for u, v in zip(a, b)]
                for i, j in product(range(3), repeat=2):
                    if i != j:
                        left, right = contribution(i, j, a[i], b[j])
                        shares[i] ^= left
                        shares[j] ^= right
                return tuple(shares)

            first = gate((x, 0, 0), (0, y, 0))
            second = gate(add_bits(first, (0, 0, z)), (x, 0, 0))
            assert xor_bits(first) == x * y
            assert xor_bits(second) == (x * y ^ z) * x
            outputs = []
            cuts = []
            for index, (wire_bits, rho) in enumerate(((first, rho0), (second, rho1))):
                refreshed = list(wire_bits)
                for i, j in combinations(range(3), 2):
                    left, right = contribution(i, j, 0, 0)
                    refreshed[i] ^= left
                    refreshed[j] ^= right
                refreshed[0] ^= rho
                cuts.append(len(packets))
                for i, bit in enumerate(refreshed):
                    packets.append((i, (index, "output"), bit))
                outputs.append(xor_bits(refreshed) ^ rho)
            assert next(cells, None) is None
            expected = ((x * y, (x * y ^ z) * x), ())
            lists = (tuple(outputs), ())
            full, delivered = guarded_prefix(packets, lists, None)
            assert delivered == expected
            # After one complete opening, only party 0 starts the next.
            # Its packet survives, but the next guard forbids further sends.
            cut = cuts[1]
            partial, stopped = guarded_prefix(packets, lists, cut)
            assert partial[:2*cut] == full[:2*cut]
            assert partial[2*cut:] == [
                ("guard", (0, 1), (0,)),
                ("send", 0, (1, "output"), packets[cut][2], (0,)),
                ("guard", (0,), ())]
            assert stopped == (None, None)
            _, selective = guarded_prefix(packets, lists, len(packets))
            assert selective == (expected[0], None)


@mpc_check
def ordered_products_and_circuits():
    for p, d, v, x, y in words(5):
        left, right = use(corr(p, d, v), x, y)
        assert left ^ right == x * y
        if not (x or y):
            assert left == right == p
    for k in (3, 4, 5):
        for x, y in product(words(k), repeat=2):
            z = [a * b for a, b in zip(x, y)]
            for i, j in product(range(k), repeat=2):
                if i == j:
                    continue
                p, d, v = (i + j) % 2, i % 2, (i + j + x[0]) % 2
                first, second = use(corr(p, d, v), x[i], y[j])
                z[i] ^= first
                z[j] ^= second
            assert xor_bits(z) == xor_bits(x) * xor_bits(y)
            assert xor_bits(add_bits(z, z)) == 0
            assert xor_bits(add_bits(x, z)) == xor_bits(x) ^ xor_bits(z)
    multigate_transcript()


@mpc_check
def output_refresh_all_coalitions():
    for k in (3, 4, 5):
        for honest_mask in range(1, 1 << k):
            honest = tuple(i for i in range(k) if honest_mask & (1 << i))
            edges = tuple(combinations(honest, 2))
            h = len(honest)
            hist = Counter()
            for tags in words(len(edges)):
                add = 0
                for t, (i, j) in zip(tags, edges):
                    add ^= t * ((1 << i) ^ (1 << j))
                assert mpc_parity(add) == 0
                hist[add] += 1
            uniform(hist, 1 << (h - 1))
            for owner in honest:
                masked = Counter()
                for value, count in hist.items():
                    for bit in (0, 1):
                        masked[value ^ (bit << owner)] += count
                uniform(masked, 1 << h)
            for raw in range(1 << k):
                shifted = {z ^ (raw & honest_mask) for z in hist}
                assert len(shifted) == 1 << (h - 1)
                assert all(mpc_parity(s) == mpc_parity(raw & honest_mask) for s in shifted)


@mpc_check
def guards_and_selective_delivery():
    # A pre-existing classical label may correlate the equipment with an
    # input. The setup rule has only a device result as its argument.
    def abort(device_pass):
        return not device_pass

    joint = ((0, True), (1, False))
    assert Counter((x, abort(ok)) for x, ok in joint) == {
        (0, False): 1, (1, True): 1}
    # An asymmetric start can leave a partial exchange. Inactive slots
    # stay inert. Distinguish a missing envelope from a valid zero.
    for n in (1, 2):
        for approved in words(n):
            sent = tuple(0 if a else None for a in approved)
            frozen = tuple((v if v is not None else 0, v is None) for v in sent)
            assert tuple(failed for _, failed in frozen) == tuple(not a for a in approved)
            ready = {i for i, value in enumerate(sent) if value is not None}
            for replies in words(n):
                passed = {i for i in ready if len(ready) == n and replies[i]}
                if not all(approved):
                    assert not passed
    # Two honest recipients. The corrupt public speaker can equivocate on
    # messages, echoes and the guard. Honest echoes always arrive.
    for a, b, ea, eb, ra, rb, na, nb in words(8):
        accepted = (ra and a == b == ea, rb and b == a == eb)
        next_guard = tuple(all(accepted) and flag for flag in (na, nb))
        if any(next_guard):
            assert a == b and all(accepted)
        if a != b:
            assert not any(accepted)
    # One active party missing readiness kills everyone's next live action.
    for flags in words(4):
        if not all(flags):
            assert not any(all(flags) and z for z in (0, 1))


@mpc_check
def online_ot_and_reversal():
    for r0, r1, v, x0, x1, y in words(6):
        r, x = (r0, r1), (x0, x1)
        e = y ^ v
        z = tuple(x[j] ^ r[j ^ e] for j in range(2))
        assert z[y] ^ r[v] == x[y]
        assert tuple(z[j] ^ r[j ^ e] for j in range(2)) == x
        assert v ^ e == y
    for a, b0, b1, s in words(4):
        j = b0 ^ b1
        w = s ^ a * j
        assert s ^ (w ^ b0) == (b0, b1)[a]
    for s0, s1, b0, b1 in words(4):
        assert (s0, s1)[b0 ^ b1] ^ b0 == s0 ^ (b0, b1)[s0 ^ s1]
    for a, j, w, z in words(4):
        s = w ^ (a * j)
        assert (w ^ z, w ^ z ^ j)[a] == s ^ z
    for v, e, ybit in words(3):
        h = Counter()
        for remote, unseen in words(2):
            pads = (remote, unseen) if v == 0 else (unseen, remote)
            h[remote, ybit ^ pads[1 ^ v]] += 1
        uniform(h, 4)



def centered(x, q):
    return min(x % q, (-x) % q)


def marked(x, q, k):
    return any(16 * k * centered(j * x, q) < q for j in range(1, k, 2))


@mpc_check
def short_relation_and_rounding():
    for q, k in ((64, 3), (256, 8), (1024, 16), (4096, 64)):
        flags = tuple(marked(x, q, k) for x in range(q))
        assert any(flags) and not all(flags)
        for x in range(q):
            assert not (flags[x] and flags[(q // 2 - x) % q])
    q = 32
    top = ((1, 2, 4), (7, 5, 6), (3, 11, 9))
    for a in words(3):
        h = tuple(-x for x in a) + (1,)
        last = tuple((dot(a, col) + (q // 2 if j == 2 else 0)) % q
                     for j, col in enumerate(mpc_transpose(top)))
        mat = top + (last,)
        assert tuple(dot(h, col) % q for col in mpc_transpose(mat)) == (0, 0, q // 2)
        c = mpc_transpose(mat)[-1]
        for b0 in words(4):
            b1 = tuple((b - x) % q for b, x in zip(c, b0))
            assert (dot(h, b0) + dot(h, b1)) % q == q // 2
    for bit in (0, 1):
        for err0 in range(-q // 8 + 1, q // 8):
            for z in range(q // 8):
                n = (q // 2 * bit + err0 + z) % q
                assert int(centered(n - q // 2, q) < centered(n, q)) == bit


@mpc_check
def subset_second_moment_and_late_seed():
    # Augmented rows including the translated last entry. Non-prime modulus.
    q, n = 4, 3
    u = q * q
    sum_sq = 0
    for entries in product(range(q), repeat=2 * n):
        first, second = entries[:n], entries[n:]
        hist = Counter((dot(a, first) % q, (dot(a, second) + q // 2) % q)
                       for a in words(n))
        sum_sq += dot(tuple(hist.values()), tuple(hist.values()))
    assert F(sum_sq, u**n * 4**n) - F(1, u) == (1 - F(1, u)) / 2**n
    # One selected column is kept fixed. The two worlds have the same joint
    # histogram, even after a nonconstant prefix-dependent stop.
    for v in (0, 1):
        for bv in product(range(q), repeat=2):
            real, late = Counter(), Counter()
            for c in product(range(q), repeat=2):
                other = tuple((x - y) % q for x, y in zip(c, bv))
                b0, b1 = (other, bv) if v else (bv, other)
                real[c, b0, b1, int(c[0] == b0[1])] += 1
            for other in product(range(q), repeat=2):
                c = tuple((x + y) % q for x, y in zip(bv, other))
                b0, b1 = (other, bv) if v else (bv, other)
                late[c, b0, b1, int(c[0] == b0[1])] += 1
            assert real == late
    for old in words(4):
        hist = Counter()
        for target in words(4):
            reply = add_bits(old, target)
            assert add_bits(old, reply) == target
            hist[reply] += 1
        uniform(hist, 16)


def convolve(c, d, q):
    r = Counter()
    for (a, b), w in c.items():
        for (u, v), t in d.items():
            r[(a + u) % q, (b + v) % q] += w * t
    return r


@mpc_check
def conditional_ciphertext_convolution():
    # Small integer arrays. Retain u, including its correlation with w.
    q, big, width = 8, 5, 3
    for a, b0, b1 in ((1, 0, 3), (2, 3, 4), (5, 1, 5)):
        single = Counter()
        shifted = Counter()
        for r, s in product(range(big), repeat=2):
            single[a * (r + s) % q, (b0 * r + b1 * s) % q] += 1
            shifted[a * (r + s) % q, (b0 * (r - 1) + b1 * (s + 1)) % q] += 1
        assert shifted == Counter({(u, (w - b0 + b1) % q): mass
                                   for (u, w), mass in single.items()})
        distance = sum(abs(single[x] - shifted[x]) for x in single.keys() | shifted.keys())
        assert F(distance, big**2) <= F(4, big)
        smudge = Counter((0, z) for z in range(width))
        once = convolve(single, smudge, q)
        twice = convolve(once, once, q)
        direct = Counter()
        for r, s, r2, s2 in product(range(big), repeat=4):
            u = a * (r + s + r2 + s2) % q
            for z, z2 in product(range(width), repeat=2):
                w = (b0 * (r + r2) + b1 * (s + s2) + z + z2) % q
                direct[u, w] += 1
        assert direct == twice
        # A half-period shift negates the odd frequency array. Check j=1
        # exactly with Z[zeta_8] in the basis 1, zeta_8, zeta_8^2, zeta_8^3.
        for u in range(q):
            for w in range(4):
                coeff = direct[u, w] - direct[u, w + 4]
                negated = direct[u, (w - 4) % q] - direct[u, w]
                assert coeff == -negated
    # For a fixed frequency, averaging along a short kernel displacement
    # gives a small array, even if u and the last residue are correlated.
    q, big = 4, 17
    for a, b0, b1 in product(range(q), repeat=3):
        if b0 == b1:
            continue
        count = Counter((a * (r + s) % q, (b0 * r + b1 * s) % q)
                        for r, s in product(range(big), repeat=2))
        joint = convolve(count, count, q)
        first = [(count[u, 0] - count[u, 2], count[u, 1] - count[u, 3])
                 for u in range(q)]
        for u in range(q):
            products = [(first[i], first[(u - i) % q]) for i in range(q)]
            re = sum(x * z - y * w for (x, y), (z, w) in products)
            im = sum(x * w + y * z for (x, y), (z, w) in products)
            assert (re, im) == (joint[u, 0] - joint[u, 2],
                                joint[u, 1] - joint[u, 3])
        assert sum(abs(x) + abs(y) for x, y in first) * 2 <= big**2


def matrix_parameters(lam):
    # Sections 1.1 and 23.1--23.2. Both ceilings are exact at ties.
    assert lam >= 2
    bits = (lam**5 - 1).bit_length()
    t = isqrt(isqrt(lam - 1)) + 1
    assert 2**(bits - 1) < lam**5 <= 2**bits
    assert (t - 1)**4 < lam <= t**4
    return bits, (lam + 1) * bits + 2 * lam, t


@mpc_check
def asymptotic_margin_instances():
    # Include both neighbors of the original fourth powers, and centers
    # whose fourth roots are already nonintegral. No large arrays are built.
    cases = rounded = 0
    for power, offset in product((128, 129, 160, 161, 192, 193, 224, 225), (-1, 0, 1)):
        lam = (1 << power) + offset
        logq, m, t = matrix_parameters(lam)
        assert (t**4 == lam) == (power % 4 == 0 and offset == 0)
        q = 1 << logq
        k0 = 64 * t
        dr = 1 << ((256 * k0 * m - 1).bit_length())
        qz = 1 << ((q // (8 * t)).bit_length() - 1)
        assert weight(dr) == weight(qz) == 1
        assert q < 16 * t * qz and 8 * t * qz <= q
        assert dr // 2 < 256 * k0 * m <= dr
        assert F(8 * k0 * m, dr) <= F(1, 2)
        assert F(8 * t, k0) == F(1, 8)
        # (M15). Check the endpoints separately before combining them.
        error = t * m * (dr - 1) * lam**2
        z_max = t * (qz - 1)
        assert (error, z_max) == decoding_endpoints(lam)
        assert 0 < 8 * error < q and 0 < 8 * z_max < q
        assert 4 * (error + z_max) < q
        assert 4 * m * lam**2 < q
        assert logq - t < -100 * (lam - 1).bit_length()
        j = 32 * lam
        len_h = m * (lam + j) * logq
        upper = (m * lam + j * lam) * logq + m * j * (2 * lam**2 + 1).bit_length()
        check_support(lam, j, upper, len_h)
        assert (lam + 1) * logq - m == -2 * lam
        assert (lam + 1) * logq - (m - 1) == 1 - 2 * lam
        cases += 1
        rounded += t**4 > lam
    assert (cases, rounded) == (24, 20)
    return f"{cases} M15 cases, {rounded} nonintegral fourth roots"


@mpc_check
def forcing_submaps_and_mass():
    # A change of the second success operator costs two vector differences.
    # Charge final failure separately, then sum over serial moves.
    for i in range(65):
        eta = F(i, 64)
        assert 2*(2*eta)+(2*eta)**2 == F(i*(64+i), 1024) <= 8*eta == F(i, 8)
    # Separate the receiver's statistical forcing cost, the sender's K
    # change and the per-position terms. Test each coefficient in isolation.
    for lam, positions in product((2, 17, 128), (1, 9, 257)):
        bits, rows, _ = matrix_parameters(lam)
        lk, j = rows*(lam+1)*bits, 32*lam
        lt, expected = positions*lk, edge_coefficients(lam, positions)
        for axis, (delta0, beta, short, loss, lwe) in enumerate(identity(5)):
            receiver = 8*lt*(delta0+beta) + positions*short
            sender = 8*lk*F(2*j*lwe, 2) + lwe + positions*(loss+lwe)
            combined = 8*lt*(delta0+beta) + positions*(short+loss) + (8*lk*j+1+positions)*lwe
            assert (receiver, sender, combined) == expected[axis]
            barrier = receiver+sender - 8*lt*(delta0+beta) - (8*lk*j+1)*lwe
            assert barrier == (0, 0, positions, positions, positions)[axis]
    # V inserts two clean coordinates. The isometry has a nondiagonal Gram.
    v = ((1, 0), (0, 1), (0, 0), (0, 0))
    u = mpc_scale(F(1, 5), ((3, 0, 4, 0), (0, 4, 0, 3),
                        (-4, 0, 3, 0), (0, -3, 0, 4)))
    rot = mpc_scale(F(1, 5), ((3, -4, 0, 0), (4, 3, 0, 0),
                          (0, 0, 5, 0), (0, 0, 0, 5)))
    u = mm(u, rot)
    assert mm(mpc_transpose(u), u) == identity(4)
    p = mm(v, mpc_transpose(v))
    q = minus(identity(4), p)
    reflection = minus(mpc_scale(2, p), identity(4))
    uv = mm(u, v)
    a = mm(p, uv)
    g = mm(mpc_transpose(a), a)
    assert g[0][1] != 0
    after_failure = mm(u, mm(reflection, mm(mpc_transpose(u), mm(q, uv))))
    a2, fail = mm(p, after_failure), mm(q, after_failure)
    assert a2 == mpc_scale(2, mm(a, minus(identity(2), g)))
    assert fail == mm(mm(q, uv), minus(identity(2), mpc_scale(2, g)))
    second = mm(mpc_transpose(a2), a2)
    assert mpc_plus(mpc_plus(g, second), mm(mpc_transpose(fail), fail)) == identity(2)
    for l in range(1, 10):
        mass = F(1, 2**l)
        missing = F(2**l - 1, 2**l)
        assert mass + missing == 1 and (abs(1 - mass) + abs(0 - (1 - mass))) / 2 == missing
        assert (mass / 2 + mass / 2) == F(1, 1 << l)
    # Missing label is never a correct submission.
    for good, wrong, missing in product(range(4), repeat=3):
        total = good + wrong + missing
        if not total:
            continue
        single_error = F(wrong + 2 * missing, 2 * total)
        assert F(good, total) >= 1 - 2 * single_error


def check_composition(k, lam, calls, eps_b, reference):
    # Sections 25.3--25.4 and 26. Test accounting even below the decoding threshold.
    assert (calls, eps_b) == (reference.calls, reference.eps_b)
    bits, rows, t = matrix_parameters(lam)
    edges = comb(k, 2)
    lk, j = rows * (lam + 1) * bits, 32 * lam
    lt = calls * lk
    delta0, loss = dyadic(lam + 1), (1 << bits) * dyadic(t)
    expected_bits, expected_rows, root = matrix_reference(lam)
    units = 1 << 20
    impl = units * dyadic(lam)
    if lam == 128:
        assert impl == dyadic(108)
    assert (bits, rows, t, j) == (expected_bits, expected_rows, root, lam << 5)
    assert (delta0, loss) == (F(1, 2 << lam), F(2**expected_bits, 2**root))
    c, d = composition_coefficients(k, lam, reference)
    for axis, (radical, beta, lwe) in enumerate(((0, 0, 0),) + identity(3)):
        short = radical * delta0
        eps_c = eps_b + impl + edges * (8 * lt * (delta0 + beta)
                 + calls * (short + loss) + (8 * lk * j + 1 + calls) * lwe)
        eps_d = eps_b + edges * calls * (short + loss + lwe) + impl
        # Axis zero tests the constant. Each unit vector adds one
        # coefficient, including the positive sqrt(2) term in delta_*.
        assert short == F(int(axis == 1), 2 << lam)
        point = tuple(int(axis == i) for i in (1, 2, 3))
        assert (radical, beta, lwe) == point
        assert eps_c == c[0] + (c[axis] if axis else 0)
        assert eps_d == d[0] + (d[axis] if axis else 0)


@mpc_check
def resource_caps_and_zero_inputs():
    budgets = empty_cases = compositions = 0
    for k, lam, inputs, outputs, ands in product((3, 4, 9), (1, 4, 30, 128),
                                                (0, 5), (0, 4), (0, 3)):
        d, s, ell = k * lam, lam + 1, 16 * lam
        n = s**3
        cross = k * (k - 1) * ands + comb(k, 2) * outputs
        local = k * ands
        reg = inputs + outputs + (1 + 3 * d) * local + 4 * n * (k + 4) * cross
        per = 4 * n * k + 16 * n + 4 * s**2 * (s - 1) + s * (s - 1) + s - 1 + 2
        assert per <= 4 * n * k + 21 * n + 2
        f = k * outputs + 3 * d * local + (4 * n * k + 21 * n + 2) * cross
        rstar = (1 + d) * reg
        fstar = (k - 1) * (f + d * reg)
        p = 8 * ell * (fstar + 1)
        assert 8 * ell * fstar < p
        m0 = 3 * lam
        tables = 2 * p * (k - 1) * rstar
        calls = max(1, 4 * n * cross + m0 * tables)
        empty = inputs == outputs == ands == 0
        assert calls >= 1 and (calls == 1) == empty
        ref = compiler_reference(k, lam, inputs, outputs, ands)
        assert reg == ref.reg
        assert calls == ref.calls
        draws = ell * fstar * rstar
        index = draws * dyadic(2 * lam)
        available_counts = (p, p - ell * fstar)
        for available in available_counts:
            failure = bounded_exhaustion(available, lam)
            assert failure == rejection_probability(available, lam) and draws * failure <= index
        assert (draws == 0) == empty
        # (M14), with and without (M9). The fixed b is a test input only.
        eps_a, per_edge, count, score = pad_budget(k, 10**12, lam)
        direct = (tables * dyadic((m0 + 1) // 2) + fstar * F(11, 14)**ell
                  + (reg + local) * dyadic(lam) + cross * F(3, 4)**lam + index)
        eps_b = eps_a + direct
        # Compare with a separate expansion over verifier copies.
        assert (d, s, ell, n, cross, local, per) == ref.uses
        assert (f, rstar, fstar, p, m0, tables) == ref.cells
        assert (available_counts, draws, index) == ref.sampling
        assert (direct == 0) == empty
        assert eps_a == ref.eps_a
        assert direct == ref.direct
        assert eps_b == ref.eps_b

        # Honest abort has different terms (Section 22). Use (u,v) as
        # the key for exp[-(u+v sqrt(2))], including (0,0) for constants.
        edges = comb(k, 2)
        abort = Counter({(0, 0): index, (F(n, 2), 0): cross})
        for _ in range(edges):
            abort[0, 0] += per_edge
            abort[count] += 1
            abort[score] += 1
        shortage = 2 * (4 * n) * (F(1, 2) - F(1, 4))**2
        assert shortage == F((lam + 1)**3, 2)
        assert dict(abort) == ref.abort

        budgets += 1
        empty_cases += empty
        if lam >= 2:  # Section 23.1
            check_composition(k, lam, calls, eps_b, ref)
            compositions += 1
    assert (budgets, empty_cases, compositions) == (96, 12, 72)
    return f"{budgets} M14 cases, {empty_cases} empty, {compositions} M16/M17 cases"


@mpc_check
def simultaneous_frozen_exchange():
    # One coalition, three mixed positions, correlated contributions with
    # a separate frozen failure flag. Retain the label and all later stops.
    real, ideal = Counter(), Counter()
    blocks = [((0, 0, 0), 1, False), ((1, 1, 1), 5, False),
              ((1, 0, 1), 3, True), ((0, 1, 1), 2, False)]
    for frozen, weight, missing in blocks:
        for honest in words(3):
            target = add_bits(honest, frozen)
            passed = not missing and honest[0] != target[2]
            real[frozen, missing, honest, target, passed] += weight
        for target in words(3):
            honest = add_bits(target, frozen)
            passed = not missing and honest[0] != target[2]
            ideal[frozen, missing, honest, target, passed] += weight
    assert real == ideal
    assert 0 < sum(w for k, w in ideal.items() if k[-1]) < sum(ideal.values())
    # A uniform first coordinate alone does not force a uniform XOR.
    assert Counter(a ^ a for a in (0, 1)) == {0: 2}


def same_law(h1, h2):
    n1, n2 = sum(h1.values()), sum(h2.values())
    assert n1 and n2
    assert set(h1) == set(h2)
    assert all(h1[x] * n2 == h2[x] * n1 for x in h1)


@mpc_check
def three_party_visible_kernel():
    # A concrete slice of the protocol, one ordered AND contribution and
    # one private output. Vary all nonempty honest sets and destinations.
    # Condition only on prescribed corrupt data and already checked zero-use
    # opening labels. All non-HH zero shares are fixed public offsets here.
    for mask in range(1, 8):
        honest = tuple(i for i in range(3) if mask & (1 << i))
        edges = tuple(combinations(honest, 2))
        h0, h1 = 0 in honest, 1 in honest
        classes = defaultdict(list)
        for p, d, v in words(3):
            c = corr(p, d, v)
            classes[None if h0 else c[:2], None if h1 else c[2:]].append(c)
        for (a_data, b_data), cs in classes.items():
            for x, y in words(2):
                for dest in range(3):
                    real, sim = Counter(), Counter()
                    for c in cs:
                        left, right = use(c, x, y)
                        alpha, beta = x ^ c[1], y ^ c[2]
                        for flips in words(len(edges)):
                            for rho in ((0, 1) if dest in honest else (1,)):
                                z = [left, right, 0]
                                for f, (i, j) in zip(flips, edges):
                                    z[i] ^= f
                                    z[j] ^= f
                                z[dest] ^= rho
                                assert xor_bits(z) ^ rho == x * y
                                real[alpha, beta, tuple(z)] += 1
                    # The second sampler uses honest inputs only through the
                    # output at a corrupt destination.
                    alphas = (0, 1) if h0 else (x ^ a_data[1],)
                    betas = (0, 1) if h1 else (y ^ b_data[0],)
                    for alpha, beta in product(alphas, betas):
                        z = [0, 0, 0]
                        if not h0:
                            p, d = a_data
                            z[0] = p ^ beta * d ^ alpha * beta
                        if not h1:
                            v, t = b_data
                            z[1] = t ^ alpha * v
                        if dest not in honest:
                            z[dest] ^= 1
                        for shares in words(len(honest)):
                            for i, val in zip(honest, shares):
                                z[i] = val
                            if dest not in honest and xor_bits(z) != (x * y) ^ 1:
                                continue
                            sim[alpha, beta, tuple(z)] += 1
                    same_law(real, sim)
                    # Prefix-dependent abort remains at the original mass.
                    for rule in (0, 1):
                        f1 = sum(n for (a, b, z), n in real.items() if (a ^ z[0]) == rule)
                        f2 = sum(n for (a, b, z), n in sim.items() if (a ^ z[0]) == rule)
                        assert f1 * sum(sim.values()) == f2 * sum(real.values())


# Independent finite arithmetic. Start from the sample inputs, so an error
# in a shared intermediate cannot also change the expected result.
def outer_length_at_power(power):
    # At these literal lengths n = 2**power the inner check has no rows.
    # Collapse the nested ceilings to a single division of n-1.
    width = power + 1
    assert width < 2**24
    return 2 * width * (1 + (2**power - 1) // (width * 2**25))


def rejection_probability(size, lam):
    # All 2*lambda draws must land in the unused part of the binary range.
    width = 1
    while width < size:
        width *= 2
    return (1 - F(size, width))**(2 * lam)


def pad_reference(k, b, lam):
    # Expand (M8) with 1/c = 33 * 512 * 10**29. The ceiling is exact.
    pairs = k * (k - 1) // 2
    j0 = 4 * pairs * (lam * (lam + 1) + 8)
    scale = (pairs + 3) * b + 6 * lam + 9 + pairs + j0
    side = scale * 16 * 33 * 512 * 10**29
    disclosure = pairs * (b * side + side)
    dimensions = (pairs, lam**2, lam, b + 2 * (lam + 2), j0, side, side * side, disclosure)
    per_pair = F(side * side + lam * lam, 2**(4 * lam - 1))
    exhausted = pairs * per_pair
    return dimensions, (exhausted, per_pair, exhausted + F(pairs, 2**(lam - 1)))


def matrix_reference(lam):
    # Double up to the modulus and bisect for the first fourth power >= lambda.
    bits, q = 0, 1
    target = lam**5
    while q < target:
        bits += 1
        q *= 2
    low, high = 0, lam
    while high - low > 1:
        mid = (low + high) // 2
        if mid**4 < lam:
            low = mid
        else:
            high = mid
    return bits, bits + lam * (bits + 2), high


def decoding_endpoints(lam):
    bits, rows, root = matrix_reference(lam)
    box, span = 1, 2**bits
    while box < 16384 * root * rows:
        box *= 2
    while 8 * root * span > 2**bits:
        span //= 2
    return rows * lam**2 * (root * box - root), root * span - root


def check_support(lam, j, upper, length):
    # 2*lambda**2 + 1 uses one more bit than lambda**2.
    bits, rows, _ = matrix_reference(lam)
    width = (lam * lam).bit_length() + 1
    assert j == lam << 5
    assert upper == lam * (bits * (rows + 32 * lam) + 32 * rows * width)
    assert 2 * upper + lam < length == 33 * lam * rows * bits


def edge_coefficients(lam, positions):
    # At the five unit vectors, use M - 2*lambda = (lambda+1)b_q.
    _, rows, _ = matrix_reference(lam)
    key = rows * (rows - 2 * lam)
    force = 8 * key * positions
    switch = 256 * lam * key + 1
    roles = ((force, 0), (force, 0), (positions, 0), (0, positions), (0, switch + positions))
    return tuple((r, s, r + s) for r, s in roles)


CompilerReference = namedtuple("CompilerReference",
                               "uses reg cells calls sampling eps_a direct eps_b abort")


def compiler_reference(k, lam, inputs, outputs, ands):
    # Section 22. Each owner has k-1 possible peers for a product. For
    # outputs count each pair just once, at its higher-numbered endpoint.
    d = lam * k
    n = (1 + lam)**3
    cross = sum((k - 1) * ands + i * outputs for i in range(k))
    local = sum(ands for _ in range(k))
    per = 4 * (k + 5) * n - 3 * (lam + 1)**2 + 1
    uses = (d, lam + 1, lam << 4, n, cross, local, per)
    trials = 4 * n * cross
    flags = k * trials
    splits = 3 * k**2 * lam * ands
    reg = inputs + outputs + local + splits + flags + 4 * trials
    affine = k * outputs + splits + flags + (21 * n + 2) * cross
    rows = reg + d * reg
    claims = affine + d * reg
    copies = range(k - 1)
    total_claims = sum(claims for _ in copies)
    capacity = 128 * lam * (total_claims + 1)
    per_copy = 2 * capacity * rows
    tables = sum(per_copy for _ in copies)
    cells = (affine, rows, total_claims, capacity, 3 * lam, tables)
    calls = max(1, trials + sum(3 * lam * per_copy for _ in copies))

    # (M14). Combine table, affine and index costs within each verifier.
    available = (capacity, 16 * lam * (7 * total_claims + 8))
    draws = sum(claims * rows * 16 * lam for _ in copies)
    index = F(draws, 4**lam)
    table = F(per_copy, 2**ceil(F(3 * lam, 2)))
    claim = (1 - F(3, 14))**(16 * lam) + F(16 * lam * rows, 4**lam)
    direct = sum(table + claims * claim for _ in copies)
    direct += F(reg, 2**lam) + F(local, 2**lam) + cross * (1 - F(1, 4))**lam
    _, (exhausted, _, eps_a) = pad_reference(k, 10**12, lam)

    # Independently identify each exponential and its multiplicity.
    pairs = sum(range(k))
    abort = {(0, 0): index + exhausted, (F(n, 2), 0): cross,
             (F(lam**2, 18), 0): pairs,
             (F(249 * lam**2, 1024), F(-11 * lam**2, 64)): pairs}
    return CompilerReference(uses, reg, cells, calls, (available, draws, index),
                             eps_a, direct, eps_a + direct, abort)


def composition_coefficients(k, lam, reference):
    # (M16), (M17) in order of constant, sqrt(2), beta, epsilon_L.
    bits, rows, root = matrix_reference(lam)
    key = rows * (rows - 2 * lam)
    pairs = k * (k - 1) // 2
    uses = pairs * reference.calls
    shared = reference.eps_b + F(2**20, 2**lam) + F(uses * 2**bits, 2**root)
    radical = F(uses, 2**(lam + 1))
    force = 8 * key * uses
    switch = pairs * (256 * lam * key + 1)
    return ((shared + F(force, 2**(lam + 1)), radical, force, switch + uses),
            (shared, radical, 0, uses))


def main():
    checks = (
        (test_directional_margins, "directional setup, row, audit and privacy budgets"),
        (test_calls_and_reversals, "random-to-chosen and reverse OT identities"),
        (test_mac_and_affine_checks, "one-use MACs, parity disclosure and local product proof"),
        (test_checked_products, "block checks, selective tests and hidden masks"),
        (test_circuit_and_simulation, "circuit AND, fan-out, opening and both simulated share laws"),
        (test_output_packets_and_abort, "unspent pairs, packet authentication and abort order"),
        (test_circuit_caps, "circuit call caps, shortage and integrity budget"),
        (test_erase_prefix_and_modes, "two-string erasure coupling, refusal and mode exclusion"),
        (test_erase_budgets, "erasure chunk counts, filter and certificate bounds"),
        (test_parameters, "dyadic margins, rates and length budgets"),
        (test_overlap_and_sampling, "overlap, tilted sampling and Gram sums"),
        (test_slot_matrices, "rational CHSH and phase-change matrices"),
        (test_flag_and_subset, "flag extensions and subset sums"),
        (test_quotient, "phase decision on all seven-bit words"),
        (test_outer, "outer interpolation and quotient recovery"),
        (test_interference, "normalized two-bit phase maps and interference"),
        (test_syndrome_and_holder, "all syndromes with a field-dependent remote instrument"),
        (test_layer, "affine cells, row laws and selected releases"),
        (test_effects, "Walsh, Bessel, noncommuting effects and counts"),
        (test_new_budgets, "sequential exponents, short syndrome and batch loss budgets"),
        (test_batch_pivot, "all two-word affine pivot laws and change of shares"),
        (test_weighted_rows, "likelihood-weighted Walsh and conditional affine columns"),
        (test_adaptive_tapes, "adaptive requests, clipping and row normalization"),
        (test_order_interval, "nontracial decoder replacement and prefix additivity"),
        (test_smooth_nodes, "binomial smoothing and real interpolation"),
        (test_sequential_paths, "four ordered steps with answer-dependent observables"),
        (test_energy_and_moments, "word-conditioned energy and ordered operator moments"),
        (test_short_lengths, "diagonal length costs, quota tags and paired-share laws"),
        (test_word_index_energy, "phase amplitudes and clipped echo retention"),
        (test_terminal_matrix_units, "terminal matrix-unit projection identity"),
        (test_return_domination, "quantum and classical return factors including equality"),
        (test_delay_capacity, "early-record distance and list capacity"),
        (test_signed_columns, "full Walsh Gram identities and degree bounds, plus trace examples"),
        (test_thinned_schedule, "random marking, tilt margins and short power sums"),
        (test_quantum_program, "two coherent requests and Bell contraction normalization"),
        (test_routing_audit, "two-receiver routing audit and directional row sums"),
        (test_flip_tree, "history-dependent exchanges and orthogonality at fixed data"),
        (test_flip_filter, "Walsh multiplier, paired signs and PW (50) at sample lengths"),
        (constants, "bilateral lengths, CHSH margins and modular interval counts"),
        (slot_bounds, "rational reflections, compression and ideal correlations"),
        (ordered_paths, "ordered two-slot paths, Parseval and Walsh cancellation"),
        (hiding_and_openings, "unequal fibers, hiding and conditional openings"),
        (defer_key, "affine key law, selective stops and projected READ check"),
        (adaptive_labels, "adaptive digest labels and rare-event masses"),
        (private_check, "private fingerprint, unequal lengths and first false acceptance"),
        (bilateral, "bilateral receipts, both signer roles and exact record checks"),
    )
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    if len(checks) != 46 or len(MPC_CHECKS) != 22:
        raise RuntimeError("Expected 46 two-party and 22 multiparty check groups.")
    groups = checks + tuple((fn, fn.__name__) for fn in MPC_CHECKS)
    if len({fn for fn, _ in groups}) != len(groups):
        raise RuntimeError("Duplicate check group.")
    for i, (fn, name) in enumerate(groups, 1):
        detail = fn()
        print(f"{i:02d}  PASS  {name}" + (f"  ({detail})" if detail else ""))
    print(f"PASS  {len(groups)} finite check groups "
          f"({len(checks)} two-party and {len(MPC_CHECKS)} multiparty).")
    print("Finite examples do not certify security or asymptotic bounds.")


if __name__ == "__main__":
    main()
