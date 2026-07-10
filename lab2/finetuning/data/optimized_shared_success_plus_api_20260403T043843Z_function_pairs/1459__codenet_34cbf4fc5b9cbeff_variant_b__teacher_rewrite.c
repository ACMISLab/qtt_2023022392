/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1459
 * Dataset record id: teacher::codenet_34cbf4fc5b9cbeff_variant_b::grounded_direct_v1
 * sample_id: codenet_34cbf4fc5b9cbeff_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int grid_min_path_cost(const int *cost, int rows, int cols,
                       int *dist, int *heap_cost, int *heap_idx, int heap_cap)
{
    if (!cost || !dist || !heap_cost || !heap_idx || rows <= 0 || cols <= 0 || heap_cap <= 0) {
        return -1;
    }
    if (rows > 2147483647 / cols) {
        return -1;
    }

    int n = rows * cols;
    const int INF = 0x3f3f3f3f;

    int i = 0;
    while (i < n) {
        dist[i] = INF;
        ++i;
    }

    int heap_size = 0;
    dist[0] = cost[0];

    if (heap_size >= heap_cap) {
        return -2;
    }
    int pos = heap_size++;
    while (pos > 0) {
        int parent = (pos - 1) / 2;
        if (heap_cost[parent] <= dist[0]) {
            break;
        }
        heap_cost[pos] = heap_cost[parent];
        heap_idx[pos] = heap_idx[parent];
        pos = parent;
    }
    heap_cost[pos] = dist[0];
    heap_idx[pos] = 0;

    while (heap_size > 0) {
        while (heap_size > 0 && heap_cost[0] > dist[heap_idx[0]]) {
            --heap_size;
            if (heap_size == 0) {
                break;
            }
            int last_cost = heap_cost[heap_size];
            int last_idx = heap_idx[heap_size];
            int parent = 0;
            while (1) {
                int left = parent * 2 + 1;
                if (left >= heap_size) {
                    break;
                }
                int right = left + 1;
                int child = left;
                if (right < heap_size && heap_cost[right] < heap_cost[left]) {
                    child = right;
                }
                if (heap_cost[child] >= last_cost) {
                    break;
                }
                heap_cost[parent] = heap_cost[child];
                heap_idx[parent] = heap_idx[child];
                parent = child;
            }
            heap_cost[parent] = last_cost;
            heap_idx[parent] = last_idx;
        }

        if (heap_size == 0) {
            break;
        }

        int v = heap_idx[0];
        int best = heap_cost[0];

        --heap_size;
        if (heap_size > 0) {
            int last_cost = heap_cost[heap_size];
            int last_idx = heap_idx[heap_size];
            int parent = 0;
            while (1) {
                int left = parent * 2 + 1;
                if (left >= heap_size) {
                    break;
                }
                int right = left + 1;
                int child = left;
                if (right < heap_size && heap_cost[right] < heap_cost[left]) {
                    child = right;
                }
                if (heap_cost[child] >= last_cost) {
                    break;
                }
                heap_cost[parent] = heap_cost[child];
                heap_idx[parent] = heap_idx[child];
                parent = child;
            }
            heap_cost[parent] = last_cost;
            heap_idx[parent] = last_idx;
        }

        int r = v / cols;
        int c = v - r * cols;

        int d = 0;
        while (d < 4) {
            int nr = r;
            int nc = c;
            if (d == 0) {
                nr = r - 1;
            } else if (d == 1) {
                nr = r + 1;
            } else if (d == 2) {
                nc = c - 1;
            } else {
                nc = c + 1;
            }

            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int u = nr * cols + nc;
                int cand = best + cost[u];
                if (cand < dist[u]) {
                    dist[u] = cand;

                    if (heap_size >= heap_cap) {
                        return -2;
                    }
                    int p = heap_size++;
                    while (p > 0) {
                        int parent = (p - 1) / 2;
                        if (heap_cost[parent] <= cand) {
                            break;
                        }
                        heap_cost[p] = heap_cost[parent];
                        heap_idx[p] = heap_idx[parent];
                        p = parent;
                    }
                    heap_cost[p] = cand;
                    heap_idx[p] = u;
                }
            }
            ++d;
        }
    }

    return dist[n - 1] >= INF ? -1 : dist[n - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_min_path_cost(const int *cost, int rows, int cols, int *dist, int *heap_cost, int *heap_idx, int heap_cap)
{
    if (!cost || !dist || !heap_cost || !heap_idx || rows <= 0 || cols <= 0 || heap_cap <= 0) {
        return -1;
    }
    if (rows > 2147483647 / cols) {
        return -1;
    }

    int n = rows * cols;
    const int INF = 0x3f3f3f3f;
    int32_t *dist32 = (int32_t *)dist;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)INF, vl);
        __riscv_vse32_v_i32m1(dist32 + i, v, vl);
        i += (int)vl;
    }

    int heap_size = 0;
    dist[0] = cost[0];

    if (heap_size >= heap_cap) {
        return -2;
    }
    int pos = heap_size++;
    while (pos > 0) {
        int parent = (pos - 1) / 2;
        if (heap_cost[parent] <= dist[0]) {
            break;
        }
        heap_cost[pos] = heap_cost[parent];
        heap_idx[pos] = heap_idx[parent];
        pos = parent;
    }
    heap_cost[pos] = dist[0];
    heap_idx[pos] = 0;

    while (heap_size > 0) {
        while (heap_size > 0 && heap_cost[0] > dist[heap_idx[0]]) {
            --heap_size;
            if (heap_size == 0) {
                break;
            }
            int last_cost = heap_cost[heap_size];
            int last_idx = heap_idx[heap_size];
            int parent = 0;
            while (1) {
                int left = parent * 2 + 1;
                if (left >= heap_size) {
                    break;
                }
                int right = left + 1;
                int child = left;
                if (right < heap_size && heap_cost[right] < heap_cost[left]) {
                    child = right;
                }
                if (heap_cost[child] >= last_cost) {
                    break;
                }
                heap_cost[parent] = heap_cost[child];
                heap_idx[parent] = heap_idx[child];
                parent = child;
            }
            heap_cost[parent] = last_cost;
            heap_idx[parent] = last_idx;
        }

        if (heap_size == 0) {
            break;
        }

        int v = heap_idx[0];
        int best = heap_cost[0];

        --heap_size;
        if (heap_size > 0) {
            int last_cost = heap_cost[heap_size];
            int last_idx = heap_idx[heap_size];
            int parent = 0;
            while (1) {
                int left = parent * 2 + 1;
                if (left >= heap_size) {
                    break;
                }
                int right = left + 1;
                int child = left;
                if (right < heap_size && heap_cost[right] < heap_cost[left]) {
                    child = right;
                }
                if (heap_cost[child] >= last_cost) {
                    break;
                }
                heap_cost[parent] = heap_cost[child];
                heap_idx[parent] = heap_idx[child];
                parent = child;
            }
            heap_cost[parent] = last_cost;
            heap_idx[parent] = last_idx;
        }

        int r = v / cols;
        int c = v - r * cols;

        int d = 0;
        while (d < 4) {
            int nr = r;
            int nc = c;
            if (d == 0) {
                nr = r - 1;
            } else if (d == 1) {
                nr = r + 1;
            } else if (d == 2) {
                nc = c - 1;
            } else {
                nc = c + 1;
            }

            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int u = nr * cols + nc;
                int cand = best + cost[u];
                if (cand < dist[u]) {
                    dist[u] = cand;

                    if (heap_size >= heap_cap) {
                        return -2;
                    }
                    int p = heap_size++;
                    while (p > 0) {
                        int parent = (p - 1) / 2;
                        if (heap_cost[parent] <= cand) {
                            break;
                        }
                        heap_cost[p] = heap_cost[parent];
                        heap_idx[p] = heap_idx[parent];
                        p = parent;
                    }
                    heap_cost[p] = cand;
                    heap_idx[p] = u;
                }
            }
            ++d;
        }
    }

    return dist[n - 1] >= INF ? -1 : dist[n - 1];
}
