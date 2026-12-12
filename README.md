# Information at a random time

This repository contains the paper *Information at a random time* and the code that reproduces its computed figures,
its results table and its computed numbers. The paper is not yet on arXiv. Its PDF is
[`papers/information-at-a-random-time/paper/information-at-a-random-time.pdf`](papers/information-at-a-random-time/paper/information-at-a-random-time.pdf).

## The paper

Many reported times are chosen after seeing the data: a trial's most significant interim
analysis, the best model of a search, the shot after a streak of hits. Such a time is a
random time that need not be a stopping time, and the evidence read at the time can change. The
paper's findings:

- Two objects measure the change. The anticipation index is the sum over t of the probability that
  the time is t given the information at t. The survival pair is a hazard clock and a unit-mean
  martingale factor. The index and the factor are one together exactly when every bounded
  martingale keeps its mean at the time.
- The anticipation debt, the expected logarithm of the factor at the time, is the best expected
  log-growth of a bet on the path cashed at the time. In discrete time it stays below one nat.
- On a finite path space at a finite horizon, the time's mutual information with the path is the
  debt plus a clock alignment plus a post-time revision.
- At stopping times, an audit prior fixed in advance corrects the evidence for the choice of
  analysis by a search debt.
- Best-of-K selection among independent scores with a common continuous law has a debt below
  0.46 nats.
- For a shot drawn uniformly among those that follow a streak of k hits in n fair flips, every
  bounded martingale keeps its mean when n is at most k + 2. From n = k + 3 on, some do not.
- On semi-synthetic click streams built from the Upworthy Research Archive, the estimated debt of a
  report at the most significant look is about 0.79 nats, under a grouping of the trajectories that
  is not sufficient for that report. It is zero for a report at a stopping time for which the
  grouping is sufficient.
- Among 16,769 registered clinical trials, the median trial with switched primary outcomes owes
  1.72 nats more search debt than the median concordant trial. The switch and the debt are read
  from the same comparison of registered and posted outcomes.
- Across 376 machine-learning leaderboards, the search debt per submission climbs at a pooled
  0.43 nats per year, largely because the pool of earlier submissions to beat enlarges over time.

## Reproducing the paper

The folder's notebooks draw the paper's computed figures, write its results table and record the
numbers of its evaluation. They read the stored records in `results/` and need no download. Each
takes about a minute or less on a CPU. The folder needs Python 3.11 or later.

```bash
cd papers/information-at-a-random-time
pip install -r requirements.txt
python smoke_test.py
cd notebooks
for nb in *.ipynb; do python "${nb%.ipynb}.py"; done
```

The [folder's README](papers/information-at-a-random-time/README.md) lists the notebooks with their outputs and describes
the scripts in `reproduce/`, and the folder's `results/README.md` describes each stored record. The
folder also has studies of the same quantities that the paper's text does not report.

## Citing

[`CITATION.cff`](CITATION.cff) describes the software and, under `preferred-citation`, the paper. To
cite the software, use the fields outside `preferred-citation`.

## Contributing

Bug reports and pull requests are welcome: see [`CONTRIBUTING.md`](CONTRIBUTING.md). To report
a security problem, follow [`SECURITY.md`](SECURITY.md).

## License

The code is under the [MIT license](LICENSE). That license does not cover the PDF under `papers/*/paper/`,
which stays the author's copyright.

By Akshay Balsubramani. [vac.bio](https://vac.bio)
