// Small-host placement. Keep the nondominated groups, then let the Python
// planner price them with the same graph and current hardware observations.
// All ordinals are local to this request. No device is opened or cached.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace easygraph_teams {
namespace py = pybind11;
using Values = std::array<double, 6>;
using Edges = std::vector<double>;

enum class Transfer { bottleneck, forest, metric, brandes, distance, paths };

struct Boundary {
    double delay, host, extra, traffic;
    unsigned selected;
    int basis;
    bool dominates(const Boundary& y) const {
        return basis == y.basis && delay <= y.delay && host <= y.host && extra <= y.extra &&
               traffic <= y.traffic;
    }
};

struct Search {
    const int n, width;
    const Transfer kind;
    const std::vector<Values>& card;
    const Edges& links;
    const int items;
    const py::object& estimate;
    // Path projections are keyed by the assigned source count, SM
    // bottleneck and the local ordinal (29, 20 and 4 bits).
    using Cost = std::pair<double, double>;
    std::unordered_map<uint64_t, Cost> costs;
    std::array<int, 16> id{};
    std::array<int, 16> share{};
    std::array<int, 16> order{};
    std::array<int, 16> weight{};
    std::vector<double> metric;
    std::vector<Boundary> front;
    Search(int n, int width, Transfer kind, const std::vector<Values>& card, const Edges& links,
           int items, const py::object& estimate)
        : n(n), width(width), kind(kind), card(card), links(links), items(items),
          estimate(estimate) {}

    // Card columns: useful rate after load, host penalty, secondary
    // cost, nominal scheduling rate, SM count, equivalence class.
    // Match Python's floating-point sum before the integer split.
    double total(int k) const {
        double hi = 0;
#if PY_VERSION_HEX >= 0x030C0000
        double lo = 0;
        for (int j = 0; j < k; ++j) {
            double x = card[id[j]][3], t = hi + x;
            lo += hi >= x ? (hi - t) + x : (x - t) + hi;
            hi = t;
        }
        return hi + lo;
#else
        for (int j = 0; j < k; ++j)
            hi += card[id[j]][3];
        return hi;
#endif
    }
    bool split(int count) {
        // The caller supplies the same descending order as _rates.
        if (count <= width || card[id[0]][3] < 1.10 * card[id[width - 1]][3]) return false;
        for (int j = 0; j < width; ++j)
            if (!card[id[j]][4]) return false;
        const double sum = total(width);
        int remaining = count;
        for (int j = 0; j < width; ++j) {
            share[j] = std::max(1, int(count * card[id[j]][3] / sum));
            remaining -= share[j];
        }
        if (std::abs(remaining) > width) throw std::logic_error("inconsistent work split");
        const bool add = remaining > 0;
        double next[16];
        for (int j = 0; j < width; ++j)
            next[j] = (share[j] + int(add)) / card[id[j]][3];
        while (remaining) {
            int pick = -1;
            double best = 0.;
            for (int j = 0; j < width; ++j) {
                if (!add && share[j] == 1) continue;
                const double t = next[j];
                if (pick < 0 || (add ? t < best : t > best)) {
                    pick = j;
                    best = t;
                }
            }
            if (pick < 0) throw std::logic_error("no eligible row");
            const int step = add ? 1 : -1;
            share[pick] += step;
            next[pick] = (share[pick] + int(add)) / card[id[pick]][3];
            remaining -= step;
        }
        return true;
    }

    double row_delay(double slowest) {
        if (!split(items))
            return 1. / std::max(0.01, slowest * (double(items) / ((items + width - 1) / width)));
        double result = 0.;
        for (int j = 0; j < width; ++j)
            result = std::max(result, (double(share[j]) / items) / card[id[j]][0]);
        return result;
    }

    Cost project(int device, int count, int sm) {
        // A team changes the number of assigned rows. At a fixed width
        // each distinct shard can ask the normal estimator for a price once.
        const uint64_t key = (uint64_t(count) << 24) | (uint64_t(sm) << 4) | uint64_t(device);
        auto old = costs.find(key);
        if (old != costs.end()) return old->second;
        Cost value = estimate(device, count, sm).cast<Cost>();
        if (!(value.first >= 0 && std::isfinite(value.first) && value.second >= 0 &&
              std::isfinite(value.second)))
            throw std::invalid_argument("invalid shard estimate");
        if (costs.size() < 8192) costs.emplace(key, value);
        return value;
    }

    void paths(Boundary& prefix) {
        int sm = int(card[id[0]][4]);
        for (int j = 1; j < width; ++j)
            sm = std::min(sm, int(card[id[j]][4]));
        if (estimate.is_none() || !split(items)) {
            // Unsplit rows use the slowest card and slot. Partition by
            // occupancy because its effect depends on the graph.
            prefix.basis = sm;
            prefix.traffic = 0.;
            return;
        }
        prefix.basis = -1;
        Cost worst{};
        for (int j = 0; j < width; ++j) {
            auto c = project(id[j], share[j], sm);
            if (c.first + c.second > worst.first + worst.second) worst = c;
            prefix.traffic = std::max(prefix.traffic, double(share[j]));
        }
        prefix.delay = worst.first;
        prefix.extra = worst.second;
    }

    // Python provides the exact coefficients of its current cost model.
    // The three schedules are packed words, grid waves and resident rows.
    // Avoid one Python call and one hash entry per distinct source split.
    std::vector<double> coeff;
    void model() {
        if (kind != Transfer::brandes && kind != Transfer::distance) return;
        coeff = estimate.cast<std::vector<double>>();
        for (double x : coeff)
            if (x < 0 || !std::isfinite(x)) throw std::invalid_argument("invalid row price");
        if (coeff.size() < 3 || coeff[1] < 1 || coeff[1] > 1024 || coeff[1] != int(coeff[1]) ||
            !((coeff[0] == 0 && coeff.size() == 5) || (coeff[0] == 1 && coeff.size() == 6) ||
              (coeff[0] == 2 && coeff.size() == size_t(3 + n) &&
               *std::min_element(coeff.begin() + 3, coeff.end()) > 0)))
            throw std::invalid_argument("invalid row model");
    }

    double local(int i, int rows) const {
        const double* c = coeff.data();
        const int depth = int(c[1]);
        const double waves = (rows + depth - 1) / depth;
        double work;
        if (c[0] == 0)
            work = c[2] * waves * c[3] * c[4];
        else if (c[0] == 1)
            work = waves * c[2] + c[3] * (rows * c[4] + std::sqrt(rows * waves) * c[5]);
        else {
            const double slots = c[3 + i];
            const double rounds = std::max(waves, rows / slots);
            work = c[2] * (0.72 * rounds + 0.28 * std::max(1., rows / (0.5 * slots)));
        }
        return work / card[i][0];
    }

    // For independent sources each worker's cost is monotone in rows.
    // A team can beat an existing time only if its fastest possible
    // completion can finish *all* rows strictly before that time. This
    // is an upper bound even when integer stripes cannot attain it.
    struct Deadline {
        std::array<int, 16> quota{};
        std::array<std::array<int, 17>, 17> rest{};
    };
    std::unordered_map<double, Deadline> deadlines;
    double last_delay = -1.;
    const Deadline* last_deadline = nullptr;
    std::array<std::array<double, 16>, 16> cheapest{};

    const Deadline& before(double limit) {
        if (last_delay == limit) return *last_deadline;
        auto existing = deadlines.find(limit);
        if (existing != deadlines.end()) {
            last_delay = limit;
            last_deadline = &existing->second;
            return *last_deadline;
        }
        // The table and last-deadline pointer are local to this width.
        if (deadlines.size() >= 128) deadlines.clear();
        auto& t = deadlines[limit];
        for (int j = n - 1; j >= 0; --j) {
            int i = order[j];
            int low = 0, high = items + 1;
            while (low + 1 < high) {
                int mid = (low + high) / 2;
                if (local(i, mid) < limit)
                    low = mid;
                else
                    high = mid;
            }
            t.quota[i] = low;
            for (int k = 1; k <= std::min(n - j, width); ++k)
                t.rest[j][k] =
                    std::min(items, std::max(t.rest[j + 1][k], low + t.rest[j + 1][k - 1]));
        }
        last_delay = limit;
        last_deadline = &t;
        return t;
    }

    bool cannot_win(const Boundary& candidate, int used, int start) {
        if (front.empty()) return false;
        const int left = width - used;
        double extra = candidate.extra;
        if (kind == Transfer::brandes) {
            // Minimum possible host sum, ignoring device compatibility.
            double hi = 0., lo = 0.;
            for (int k = 0; k < width; ++k) {
                double x = k < used ? card[id[k]][2] : cheapest[start][k - used], t = hi + x;
                lo += hi >= x ? (hi - t) + x : (x - t) + hi;
                hi = t;
            }
            extra = hi + lo;
        }
        double best = std::numeric_limits<double>::infinity();
        for (const auto& x : front)
            if (x.host <= candidate.host && x.extra <= extra && x.delay < best) best = x.delay;
        if (!std::isfinite(best)) return false;
        const auto& price = before(best);
        int need = items - price.rest[start][left];
        for (int j = 0; j < used && need > 0; ++j)
            need -= price.quota[id[j]];
        return need > 0;
    }

    void centrality(Boundary& prefix) {
        const int live = std::min(items, width);
        if (!split(items)) {
            for (int j = 0; j < live; ++j)
                share[j] = int(int64_t(j + 1) * items / live - int64_t(j) * items / live);
        }
        prefix.delay = 0.;
        prefix.traffic = 0.;
        for (int j = 0; j < live; ++j)
            prefix.delay = std::max(prefix.delay, local(id[j], share[j]));
        if (kind == Transfer::brandes) {
            double hi = 0., lo = 0.;
            for (int j = 0; j < width; ++j) {
                double x = card[id[j]][2], t = hi + x;
                lo += hi >= x ? (hi - t) + x : (x - t) + hi;
                hi = t;
            }
            prefix.extra = hi + lo;
        }
    }

    void add(const Boundary& proposal) {
        for (const auto& item : front)
            if (item.dominates(proposal)) return;
        front.erase(
            std::remove_if(front.begin(), front.end(),
                           [&proposal](const Boundary& item) { return proposal.dominates(item); }),
            front.end());
        front.push_back(proposal);
    }

    void forest() {
        // Every team is in the pool cut out by its slowest device,
        // largest host penalty and largest cache spill. Within that
        // pool the best forest for each possible root uses its cheapest
        // incoming spokes. It cannot make any device threshold worse.
        std::vector<unsigned> pools(1, (1u << n) - 1);
        for (int field = 0; field < 3; ++field) {
            std::vector<unsigned> levels;
            for (int j = 0; j < n; ++j) {
                unsigned mask = 0;
                for (int k = 0; k < n; ++k)
                    if (field == 0 ? card[k][field] >= card[j][field]
                                   : card[k][field] <= card[j][field])
                        mask |= 1u << k;
                if (std::find(levels.begin(), levels.end(), mask) == levels.end())
                    levels.push_back(mask);
            }
            if (levels.size() == 1) continue;
            std::vector<unsigned> combined;
            for (auto prior : pools)
                for (auto limit : levels) {
                    unsigned m = prior & limit;
                    if (m) combined.push_back(m);
                }
            std::sort(combined.begin(), combined.end());
            combined.erase(std::unique(combined.begin(), combined.end()), combined.end());
            pools.swap(combined);
        }
        int neighbors[16][16]{};
        for (int i = 0; i < n; ++i) {
            int end = 0;
            for (int j = 0; j < n; ++j)
                if (i != j) neighbors[i][end++] = j;
            auto row = links.data() + i * n;
            std::sort(neighbors[i], neighbors[i] + end,
                      [row](int a, int b) { return row[a] == row[b] ? a < b : row[a] < row[b]; });
        }
        for (unsigned pool : pools) {
            for (int i = 0; i < n; ++i) {
                if (!(pool & (1u << i))) continue;
                Boundary trial = {-card[i][0], card[i][1], card[i][2], 0., 1u << i, 0};
                int used = 1;
                double low = 0.;
                for (int z = 0; z < n - 1; ++z) {
                    int j = neighbors[i][z];
                    if (!(pool & (1u << j))) continue;
                    trial.delay = std::max(trial.delay, -card[j][0]);
                    trial.host = std::max(trial.host, card[j][1]);
                    trial.extra = std::max(trial.extra, card[j][2]);
                    trial.selected |= 1u << j;
                    double x = links[i * n + j], sum = trial.traffic + x;
                    low +=
                        trial.traffic >= x ? (trial.traffic - sum) + x : (x - sum) + trial.traffic;
                    trial.traffic = sum;
                    if (++used == width) {
                        trial.traffic += low;
                        add(trial);
                        break;
                    }
                }
            }
        }
    }

    std::array<std::array<double, 17>, 17> capacity{};
    void prepare() {
        for (int i = 0; i < n; ++i)
            order[i] = i;
        if (kind >= Transfer::brandes) {
            // In each run of identical capacities choose the devices
            // with lower host penalties first. Their row prices and
            // PCIe terms coincide, and no partner link is involved.
            for (int i = 0; i < n;) {
                int j = i + 1;
                while (j < n && card[i][5] == card[j][5])
                    ++j;
                std::stable_sort(order.begin() + i, order.begin() + j,
                                 [&](int a, int b) { return card[a][1] < card[b][1]; });
                i = j;
            }
        }
        if (kind == Transfer::brandes) {
            for (int i = 0; i < n; ++i) {
                for (int j = i; j < n; ++j)
                    cheapest[i][j - i] = card[order[j]][2];
                std::sort(cheapest[i].begin(), cheapest[i].begin() + n - i);
            }
        }
        if (kind != Transfer::metric) return;
        // A row-metric split depends only on the ordered capacities,
        // not the link matrix. Mixed radix counts encode identical runs.
        int product = 1;
        for (int i = 0; i < n;) {
            int j = i + 1;
            while (j < n && card[i][0] == card[j][0] && card[i][3] == card[j][3] &&
                   bool(card[i][4]) == bool(card[j][4]))
                ++j;
            for (int k = i; k < j; ++k)
                weight[k] = product;
            product *= 1 + (j - i);
            i = j;
        }
        if (product <= 1024) metric.resize(product, -1.);

        for (int i = n - 1; i >= 0; --i)
            for (int j = 1; j <= n - i; ++j)
                capacity[i][j] = std::max(capacity[i + 1][j], card[i][0] + capacity[i + 1][j - 1]);
    }

    void visit(int count, int start, Boundary prefix, double speed = 0., int pattern = 0) {
        if (count == width) {
            if (kind == Transfer::metric) {
                if (!metric.empty() && metric[pattern] >= 0.)
                    prefix.delay = metric[pattern];
                else {
                    prefix.delay = row_delay(-prefix.delay);
                    if (!metric.empty()) metric[pattern] = prefix.delay;
                }
            }
            if (kind == Transfer::paths) paths(prefix);
            if (kind == Transfer::brandes || kind == Transfer::distance) centrality(prefix);
            add(prefix);
            return;
        }
        for (int pos = start; pos <= n - (width - count); ++pos) {
            const int a = order[pos];
            // With independent source stripes, consecutive equivalent
            // workers are interchangeable. The first represents the run.
            if (kind >= Transfer::brandes && pos > start && card[a][5] == card[order[pos - 1]][5])
                continue;
            id[count] = a;
            const auto& d = card[a];
            Boundary next = {std::max(prefix.delay, -d[0]), std::max(prefix.host, d[1]),
                             std::max(prefix.extra, d[2]),  prefix.traffic,
                             prefix.selected | (1u << a),   0};
            if (kind == Transfer::metric || kind == Transfer::bottleneck) {
                for (int k = 0; k < count; ++k)
                    next.traffic = std::max(next.traffic, links[a * n + id[k]]);
                if (count + 1 < width) {
                    Boundary lower = next;
                    if (kind == Transfer::metric) {
                        const double peak = speed + d[0] + capacity[a + 1][width - count - 1];
                        // The slowest assigned row cannot finish before the
                        // fluid relaxation, even if every later link is ideal.
                        lower.delay = (1. - 1.e-12) / std::max(0.01, peak);
                    }
                    bool skip = false;
                    for (const auto& x : front)
                        if (x.dominates(lower)) {
                            skip = true;
                            break;
                        }
                    if (skip) continue;
                }
            }
            if ((kind == Transfer::brandes || kind == Transfer::distance) &&
                cannot_win(next, count + 1, pos + 1))
                continue;
            visit(count + 1, pos + 1, next, speed + d[0], pattern + weight[a]);
        }
    }
};

inline std::vector<unsigned> teams(int width, int mode, const std::vector<Values>& cards,
                                   const Edges& links, int items, const py::object& estimate) {
    if (cards.size() > 16 || width < 3 || size_t(width) > cards.size() || mode < 0 || mode > 5 ||
        links.size() != cards.size() * cards.size() || items < 0 ||
        (mode >= 2 && (items == 0 || items > (1 << 29))) ||
        ((mode == 3 || mode == 4) && estimate.is_none()))
        throw std::invalid_argument("invalid candidate dimensions");
    double previous = std::numeric_limits<double>::infinity();
    for (auto& d : cards) {
        for (auto v : d)
            if (!std::isfinite(v)) throw std::invalid_argument("nonfinite price");
        if (d[0] <= 0 || d[3] < 1.e-9 || d[3] > 1.e9 || d[3] > previous || d[4] < 0 ||
            d[4] >= 1048576 || d[4] != int(d[4]))
            throw std::invalid_argument("invalid card order or capacity");
        previous = d[3];
    }
    for (double v : links)
        if (!std::isfinite(v)) throw std::invalid_argument("invalid transfer price");
    const double inf = std::numeric_limits<double>::infinity();
    Search scan(int(cards.size()), width, Transfer(mode), cards, links, items, estimate);
    scan.model();
    scan.prepare();
    if (mode == 1)
        scan.forest();
    else
        scan.visit(0, 0, {-inf, -inf, -inf, -inf, 0u, 0});
    std::vector<unsigned> masks;
    for (auto& r : scan.front)
        masks.push_back(r.selected);
    return masks;
}

// Initial PageRank uploads and WCC endpoint exchange also depend on how
// the graph enters the devices. Keep separate dimensions for the overlap
// floor and initial copy, so an all-peer route does not hide a cheaper
// staged one. The caller still evaluates every returned mask in Python.
struct StartPrice {
    double device, host, extra, link, floor, owner;
    unsigned mask;
    bool covers(const StartPrice& r) const {
        return device <= r.device && host <= r.host && extra <= r.extra && link <= r.link &&
               floor <= r.floor && owner <= r.owner;
    }
};

using Arc = std::array<double, 3>; // bandwidth, spoke transfer cost, host staging
struct Spokes {
    double delay = 0., correction = 0.;
    const Arc* slowest = nullptr;
    void push(const Arc& edge) {
        const double x = edge[1], sum = delay + x;
        correction += delay >= x ? (delay - sum) + x : (x - sum) + delay;
        delay = sum;
        if (!slowest || edge[0] < (*slowest)[0]) slowest = &edge;
    }
};

// Startup card columns: useful rate, host penalty, cache penalty,
// upload speed, initial context cost, logical ID rank.
struct Startup {
    const int n, first, last;
    const bool component;
    const std::vector<Values>& card;
    const std::vector<Arc>& links;
    std::array<int, 16> id{};
    std::array<std::vector<StartPrice>, 17> front;
    Spokes tree[17][16]{};

    Startup(int n, int first, int last, bool component, const std::vector<Values>& card,
            const std::vector<Arc>& links)
        : n(n), first(first), last(last), component(component), card(card), links(links) {}

    void add(int width, const StartPrice& x) {
        auto& choices = front[width];
        for (const auto& r : choices)
            if (r.covers(x)) return;
        choices.erase(std::remove_if(choices.begin(), choices.end(),
                                     [&x](const StartPrice& r) { return x.covers(r); }),
                      choices.end());
        choices.push_back(x);
    }

    // Add the new participant to each possible root exactly once.
    // Existing rows are shared by every extension of this prefix.
    void merge(int count, int a, StartPrice x) {
        auto next = tree[count + 1];
        next[count] = Spokes{};
        for (int j = 0; j < count; ++j) {
            const auto& edge = links[a * n + id[j]];
            next[j] = tree[count][j];
            next[j].push(edge);
            next[count].push(edge);
        }
        if (count + 1 < first) return;
        int root = 0;
        double cost = next[0].delay + next[0].correction;
        for (int i = 1; i <= count; ++i) {
            const double price = next[i].delay + next[i].correction;
            if (price < cost ||
                (price == cost && (*next[i].slowest)[0] > (*next[root].slowest)[0])) {
                root = i;
                cost = price;
            }
        }
        const auto& slow = *next[root].slowest;
        x.link = -slow[0];
        x.floor = cost;
        x.owner = card[id[root]][4] * (slow[2] ? 2. : 1.);
        add(count + 1, x);
    }

    void visit(int count, int start, StartPrice prefix, double upload, double fastest,
               const Arc* weak, int tie) {
        const int stop = n - std::max(0, first - count - 1);
        for (int i = start; i < stop; ++i) {
            id[count] = i;
            const auto& c = card[i];
            StartPrice next = prefix;
            next.mask |= 1u << i;
            next.device = std::max(next.device, -c[0]);
            next.host = std::max(next.host, c[1]);
            next.extra = std::max(next.extra, c[2]);
            if (component) {
                merge(count, i, next);
                if (count + 1 < last) visit(count + 1, i + 1, next, upload, fastest, nullptr, 0);
                continue;
            }
            auto link = weak;
            int rank = tie;
            for (int j = 0; j < count; ++j) {
                const auto& edge = links[i * n + id[j]];
                if (link && edge[0] > (*link)[0]) continue;
                const int a = int(c[5]), b = int(card[id[j]][5]);
                const int key = std::min(a, b) * n + std::max(a, b);
                if (!link || edge[0] < (*link)[0] || key < rank) {
                    link = &edge;
                    rank = key;
                }
            }
            const double dma = std::min(upload, c[3]), peak = std::max(fastest, c[0]);
            if (count + 1 >= first) {
                StartPrice x = next;
                const bool staged = (*link)[2] != 0.;
                x.extra /= dma;
                x.link = -(*link)[0];
                x.floor = staged ? 1. / peak : 0.;
                x.owner = card[id[0]][4] * (staged ? 2. : 1.);
                add(count + 1, x);
            }
            if (count + 1 < last) visit(count + 1, i + 1, next, dma, peak, link, rank);
        }
    }
};

inline std::vector<std::vector<unsigned>> startup(int first, int last, bool component,
                                                  const std::vector<Values>& cards,
                                                  const std::vector<Arc>& links) {
    if (cards.size() > 16 || first < 3 || last < first || size_t(last) > cards.size() ||
        links.size() != cards.size() * cards.size())
        throw std::invalid_argument("invalid upload dimensions");
    const int n = int(cards.size());
    for (const auto& d : cards) {
        for (auto v : d)
            if (!std::isfinite(v)) throw std::invalid_argument("invalid upload price");
        if (d[0] <= 0 || d[3] <= 0 || d[5] < 0 || d[5] >= n || d[5] != int(d[5]))
            throw std::invalid_argument("invalid upload speed or device order");
    }
    for (const auto& e : links)
        if (!std::isfinite(e[0]) || !std::isfinite(e[1]) || e[0] < 0 || e[1] < 0 ||
            (e[2] != 0 && e[2] != 1))
            throw std::invalid_argument("invalid route");
    Startup search(n, first, last, component, cards, links);
    const double inf = std::numeric_limits<double>::infinity();
    search.visit(0, 0, {-inf, -inf, -inf, 0., 0., 0., 0u}, inf, 0., nullptr, 0);
    std::vector<std::vector<unsigned>> result(n + 1);
    for (int i = first; i <= last; ++i)
        for (const auto& x : search.front[i])
            result[i].push_back(x.mask);
    return result;
}

} // namespace easygraph_teams
