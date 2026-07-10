/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0594
 * Dataset record id: teacher::codenet_23ae212f19686095_variant_b::minimal_main_loop_v1
 * sample_id: codenet_23ae212f19686095_variant_b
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
int grid_wavefront_best_path(const int *grid, int rows, int cols,
                             int *best_sum, int *indegree, int *heap, int *order) {
    int dr[4] = {-1, 1, 0, 0};
    int dc[4] = {0, 0, -1, 1};
    int n, r, c, k;
    int heap_size = 0;
    int out_count = 0;
    long long total;

    if (grid == 0 || best_sum == 0 || indegree == 0 || heap == 0 || order == 0) return 0;
    if (rows <= 0 || cols <= 0) return 0;

    total = (long long)rows * (long long)cols;
    if (total > 2147483647LL) return 0;
    n = (int)total;

    for (k = 0; k < n; ++k) {
        indegree[k] = 0;
        best_sum[k] = grid[k];
    }

    for (r = 0; r < rows; ++r) {
        const int *row_ptr = grid + r * cols;
        for (c = 0; c < cols; ++c) {
            int id = r * cols + c;
            int cur = row_ptr[c];
            int t;
            for (t = 0; t < 4; ++t) {
                int nr = r + dr[t];
                int nc = c + dc[t];
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
                if (grid[nr * cols + nc] < cur) indegree[id] += 1;
            }
        }
    }

    for (k = 0; k < n; ++k) {
        if (indegree[k] == 0) {
            int pos = heap_size;
            heap[heap_size++] = k;
            while (pos > 0) {
                int parent = (pos - 1) / 2;
                int tmp;
                if (heap[parent] <= heap[pos]) break;
                tmp = heap[parent];
                heap[parent] = heap[pos];
                heap[pos] = tmp;
                pos = parent;
            }
        }
    }

    while (heap_size > 0) {
        int v = heap[0];
        int base = grid[v];
        int vr, vc, t;

        heap_size -= 1;
        if (heap_size > 0) {
            int pos = 0;
            heap[0] = heap[heap_size];
            while (1) {
                int left = pos * 2 + 1;
                int right = left + 1;
                int smallest = pos;
                int tmp;
                if (left < heap_size && heap[left] < heap[smallest]) smallest = left;
                if (right < heap_size && heap[right] < heap[smallest]) smallest = right;
                if (smallest == pos) break;
                tmp = heap[pos];
                heap[pos] = heap[smallest];
                heap[smallest] = tmp;
                pos = smallest;
            }
        }

        order[out_count++] = v;
        vr = v / cols;
        vc = v - vr * cols;

        for (t = 0; t < 4; ++t) {
            int nr = vr + dr[t];
            int nc = vc + dc[t];
            int u;
            int candidate;
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
            u = nr * cols + nc;
            if (grid[u] <= base) continue;

            candidate = best_sum[v] + grid[u];
            if (candidate > best_sum[u]) best_sum[u] = candidate;

            indegree[u] -= 1;
            if (indegree[u] == 0) {
                int pos = heap_size;
                heap[heap_size++] = u;
                while (pos > 0) {
                    int parent = (pos - 1) / 2;
                    int tmp;
                    if (heap[parent] <= heap[pos]) break;
                    tmp = heap[parent];
                    heap[parent] = heap[pos];
                    heap[pos] = tmp;
                    pos = parent;
                }
            }
        }
    }

    return out_count == n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_wavefront_best_path(const int *grid, int rows, int cols, int *best_sum, int *indegree, int *heap, int *order)
{
    int dr[4] = {-1, 1, 0, 0};
    int dc[4] = {0, 0, -1, 1};
    int n, r, c, k;
    int heap_size = 0;
    int out_count = 0;
    long long total;

    if (grid == 0 || best_sum == 0 || indegree == 0 || heap == 0 || order == 0) return 0;
    if (rows <= 0 || cols <= 0) return 0;

    total = (long long)rows * (long long)cols;
    if (total > 2147483647LL) return 0;
    n = (int)total;

    k = 0;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vgrid;
        __riscv_vse32_v_i32m1(indegree + k, vzero, vl);
        vgrid = __riscv_vle32_v_i32m1(grid + k, vl);
        __riscv_vse32_v_i32m1(best_sum + k, vgrid, vl);
        k += (int)vl;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        const int *row_ptr = grid + row_base;
        int *indeg_ptr = indegree + row_base;

        if (cols == 1) {
            int cur = row_ptr[0];
            int deg = 0;
            if (r > 0 && grid[(r - 1) * cols] < cur) deg++;
            if (r + 1 < rows && grid[(r + 1) * cols] < cur) deg++;
            indeg_ptr[0] = deg;
            continue;
        }

        {
            int cur = row_ptr[0];
            int deg = 0;
            if (r > 0 && grid[(r - 1) * cols] < cur) deg++;
            if (r + 1 < rows && grid[(r + 1) * cols] < cur) deg++;
            if (row_ptr[1] < cur) deg++;
            indeg_ptr[0] = deg;
        }

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint32m1_t vdeg = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vleft, vcur, vl);
                vdeg = __riscv_vadd_vx_i32m1_m(m, vdeg, 1, vl);
            }
            {
                vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vright, vcur, vl);
                vdeg = __riscv_vadd_vx_i32m1_m(m, vdeg, 1, vl);
            }
            if (r > 0) {
                const int *up_ptr = grid + (r - 1) * cols + c;
                vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr, vl);
                vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vup, vcur, vl);
                vdeg = __riscv_vadd_vx_i32m1_m(m, vdeg, 1, vl);
            }
            if (r + 1 < rows) {
                const int *dn_ptr = grid + (r + 1) * cols + c;
                vint32m1_t vdn = __riscv_vle32_v_i32m1(dn_ptr, vl);
                vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vdn, vcur, vl);
                vdeg = __riscv_vadd_vx_i32m1_m(m, vdeg, 1, vl);
            }

            __riscv_vse32_v_i32m1(indeg_ptr + c, vdeg, vl);
            c += (int)vl;
        }

        {
            int last = cols - 1;
            int cur = row_ptr[last];
            int deg = 0;
            if (r > 0 && grid[(r - 1) * cols + last] < cur) deg++;
            if (r + 1 < rows && grid[(r + 1) * cols + last] < cur) deg++;
            if (row_ptr[last - 1] < cur) deg++;
            indeg_ptr[last] = deg;
        }
    }

    for (k = 0; k < n; ++k) {
        if (indegree[k] == 0) {
            int pos = heap_size;
            heap[heap_size++] = k;
            while (pos > 0) {
                int parent = (pos - 1) / 2;
                int tmp;
                if (heap[parent] <= heap[pos]) break;
                tmp = heap[parent];
                heap[parent] = heap[pos];
                heap[pos] = tmp;
                pos = parent;
            }
        }
    }

    while (heap_size > 0) {
        int v = heap[0];
        int base = grid[v];
        int vr, vc, t;

        heap_size -= 1;
        if (heap_size > 0) {
            int pos = 0;
            heap[0] = heap[heap_size];
            while (1) {
                int left = pos * 2 + 1;
                int right = left + 1;
                int smallest = pos;
                int tmp;
                if (left < heap_size && heap[left] < heap[smallest]) smallest = left;
                if (right < heap_size && heap[right] < heap[smallest]) smallest = right;
                if (smallest == pos) break;
                tmp = heap[pos];
                heap[pos] = heap[smallest];
                heap[smallest] = tmp;
                pos = smallest;
            }
        }

        order[out_count++] = v;
        vr = v / cols;
        vc = v - vr * cols;

        for (t = 0; t < 4; ++t) {
            int nr = vr + dr[t];
            int nc = vc + dc[t];
            int u;
            int candidate;
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
            u = nr * cols + nc;
            if (grid[u] <= base) continue;

            candidate = best_sum[v] + grid[u];
            if (candidate > best_sum[u]) best_sum[u] = candidate;

            indegree[u] -= 1;
            if (indegree[u] == 0) {
                int pos = heap_size;
                heap[heap_size++] = u;
                while (pos > 0) {
                    int parent = (pos - 1) / 2;
                    int tmp;
                    if (heap[parent] <= heap[pos]) break;
                    tmp = heap[parent];
                    heap[parent] = heap[pos];
                    heap[pos] = tmp;
                    pos = parent;
                }
            }
        }
    }

    return out_count == n;
}
