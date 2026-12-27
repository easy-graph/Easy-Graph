"""Lookup-table budget and temporary allocation accounting for typed inputs."""
import numpy as np

from easygraph.gpu._arena.round8_cold_fast.authority import FastColdStore
from easygraph.gpu._arena.round8_host.host_authority import payload


DEFAULT_LOOKUP_BUDGET = 8 << 20


class BoundedInputStore(FastColdStore):
    def __init__(
        self,
        *args,
        input_lut_budget_bytes=DEFAULT_LOOKUP_BUDGET,
        packed_input_sort=True,
        **kwargs,
    ):
        if (
            isinstance(input_lut_budget_bytes, bool)
            or not isinstance(input_lut_budget_bytes, (int, np.integer))
            or input_lut_budget_bytes < 0
        ):
            raise ValueError(
                "Nonnegative integer temporary lookup-table budget required"
            )
        if not isinstance(packed_input_sort, bool):
            raise ValueError("Boolean packed sort option required")
        self.input_lut_budget_bytes = int(input_lut_budget_bytes)
        self.packed_input_sort = packed_input_sort
        super().__init__(*args, **kwargs)

    def _temporary(self, stage, *arrays):
        actual = payload(arrays)
        self.cold_count["input_explicit_temporary_live_bytes"] = actual
        self.cold_count["input_explicit_temporary_peak_bytes"] = max(
            actual, self.cold_count["input_explicit_temporary_peak_bytes"]
        )
        self.cold_count[stage + "_explicit_temporary_peak_bytes"] = max(
            actual, self.cold_count[stage + "_explicit_temporary_peak_bytes"]
        )

    def stats(self):
        result = super().stats()
        result["bounded_input"] = dict(
            lookup_table_budget_bytes=self.input_lut_budget_bytes,
            packed_sort=self.packed_input_sort,
            lookup_table_live_bytes=self.cold_count["lookup_table_live_bytes"],
            lookup_table_peak_bytes=self.cold_count["lookup_table_peak_bytes"],
            explicit_temporary_peak_bytes=self.cold_count[
                "input_explicit_temporary_peak_bytes"
            ],
            scope=(
                "Table budget limits only transient LUT payload. Explicit temporary"
                " peak counts unique owned key/order/table/offset/index-output arrays"
                " at construction points; excludes common input copies, validation"
                " boolean temporaries, NumPy internal workspaces, Python metadata and"
                " process RSS. Produced endpoint mapping transfers to"
                " registration-local ColdPreparation; no LUT/key retained after"
                " register."
            ),
        )
        return result

    def _sort_input(self, pairs):
        keys = columns = order = None
        try:
            if (
                self.packed_input_sort
                and pairs.size
                and (int(pairs.min()) >= 0)
                and (int(pairs.max()) < 1 << 32)
            ):
                keys = pairs[:, 0].astype(np.uint64)
                self._temporary("sort", keys)
                keys <<= np.uint64(32)
                columns = pairs[:, 1].astype(np.uint64)
                self._temporary("sort", keys, columns)
                keys |= columns
                del columns
                order = np.argsort(keys, kind="stable")
                self._temporary("sort", keys, order)
                self.cold_count["packed_stable_sort_calls"] += 1
                del keys
                self._temporary("sort", order)
                return order
            self.cold_count["lexicographic_fallback_sort_calls"] += 1
            order = np.lexsort((pairs[:, 1], pairs[:, 0]))
            self._temporary("sort", order)
            return order
        finally:
            keys = columns = order = None
            self._temporary("sort")

    def _map_input(self, nodes, pairs):
        table = mapped = positions = values = result = None
        try:
            if not len(pairs):
                self.cold_count["empty_endpoint_mapping_calls"] += 1
                return np.empty((0, 2), np.int32)
            if len(nodes):
                lo, hi = (int(nodes[0]), int(nodes[-1]))
                span = hi - lo + 1
                eligible = 0 <= lo <= hi < 1 << 32 and span <= 8 * len(nodes)
                if eligible and span * 4 <= self.input_lut_budget_bytes:
                    if pairs.size and (int(pairs.min()) < lo or int(pairs.max()) > hi):
                        raise ValueError("Endpoint outside generation node domain")
                    table = np.full(span, -1, np.int32)
                    self.cold_count["lookup_table_live_bytes"] = table.nbytes
                    self.cold_count["lookup_table_peak_bytes"] = max(
                        table.nbytes, self.cold_count["lookup_table_peak_bytes"]
                    )
                    self._temporary("mapping", table)
                    positions = nodes - lo
                    values = np.arange(len(nodes), dtype=np.int32)
                    self._temporary("mapping", table, positions, values)
                    table[positions] = values
                    del positions, values
                    mapped = np.empty(pairs.shape, np.int32)
                    self._temporary("mapping", table, mapped)
                    for column in (0, 1):
                        positions = pairs[:, column] - lo
                        self._temporary("mapping", table, mapped, positions)
                        values = table[positions]
                        self._temporary("mapping", table, mapped, positions, values)
                        if np.any(values < 0):
                            raise ValueError("Endpoint outside generation node domain")
                        mapped[:, column] = values
                        del positions, values
                    del table
                    self.cold_count["lookup_table_live_bytes"] = 0
                    self._temporary("mapping")
                    self.cold_count["bounded_lookup_mapping_calls"] += 1
                    return mapped
                self.cold_count["lookup_budget_or_span_fallbacks"] += 1
            mapped = np.searchsorted(nodes, pairs)
            self._temporary("mapping", mapped)
            if pairs.size and (
                not len(nodes)
                or np.any(mapped >= len(nodes))
                or np.any(nodes[mapped] != pairs)
            ):
                raise ValueError("Endpoint outside generation node domain")
            result = mapped.astype(np.int32)
            self._temporary("mapping", mapped, result)
            self.cold_count["endpoint_searchsorted_calls"] += 1
            self._temporary("mapping")
            return result
        finally:
            table = mapped = positions = values = result = None
            self.cold_count["lookup_table_live_bytes"] = 0
            self._temporary("mapping")
