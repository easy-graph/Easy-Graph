"""Choose a device count from completed public requests on the same graph."""

from collections import OrderedDict
from statistics import median


class PlacementHistory:
    """Explore on real repeat calls; never replay an application request."""

    def __init__(self):
        self.records = OrderedDict()

    def choose(self, operation, graph, params, devices):
        if len(devices) <= 1 or graph.n < 4096:
            return devices[:1], None
        targets = params.get("nodes")
        if targets is None:
            targets = params.get("sources")
        try:
            count = graph.n if targets is None else len(targets)
        except TypeError:
            return devices[:1], None
        if count < 2 or params.get("target") is not None:
            return devices[:1], None
        # Keep observations for different graph snapshots, request shapes and
        # accuracy requirements separate. The oldest shape can be forgotten.
        key = (
            operation,
            params.get("weight"),
            count,
            params.get("source"),
            params.get("alpha"),
            params.get("tol"),
            params.get("max_iter"),
            params.get("algorithm"),
            params.get("normalized"),
            params.get("endpoints"),
        )
        if key not in self.records:
            self.records[key] = {}
            if len(self.records) > 32:
                self.records.popitem(last=False)
        self.records.move_to_end(key)
        samples = self.records[key]
        one = samples.get(1, ())
        if len(one) < 3 or median(one[1:]) < 0.002:
            return devices[:1], samples
        # Two timed hot calls per placement, after an initial call which may
        # construct its views. In a tie retain the smaller allocation.
        for width in range(2, len(devices) + 1):
            if len(samples.get(width, ())) < 3:
                return devices[:width], samples
        winner = 1
        for width in range(2, len(devices) + 1):
            if median(samples[width][1:]) < 0.95 * median(samples[winner][1:]):
                winner = width
        return devices[:winner], samples

    @staticmethod
    def observe(samples, width, seconds):
        if samples is not None:
            window = samples.setdefault(width, [])
            window.append(seconds)
            if len(window) > 6:
                # Keep the initial/cold observation separate.
                del window[1]
