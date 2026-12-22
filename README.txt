Code for "The dynamic Maxwell problem in complex time"

Python 3 with numpy, scipy, sympy, jax and python-flint. The outputs are in the folder results.

Exact computations and proofs:
classes.py        the numbers of zeros, meetings and visits to infinity from intersection theory, in 2 ways, and the genus
exceptional.py    the exceptional times and the thetanulls, for one choice of the data, modulo a prime
folds.py          births and deaths of 3 charges in 40 samples, with proofs of existence in ball arithmetic

Numerical computations:
tracker.py        continuation of the complex zeros (used by other scripts)
counts.py         counts of the zeros, of the visits to infinity and of the meetings, by monodromy
monodromy.py      the group of permutations given by the loops of the time
picture.py        the history of Figure 1 (curve-a.txt, curve-b.txt)
births.py         the 432 meetings for 3 charges and real data (events.txt is Figure 4)
histories.py      numbers of real equilibria in time, for each sign class
flux.py           equilibria in hyperbolic space, the index formula, and the equilibria faster than light
scattering.py     4 charges repelling each other, retarded field, late times
lightcones.py     common points of 3 and 4 light cones, limit of small velocities
dominant.py       all the zeros when one charge dominates
law.py            the zeros of 4 and 5 charges, and the limit law

The run of counts.py for 4 charges was stopped after it had found the expected 6696 meetings.
