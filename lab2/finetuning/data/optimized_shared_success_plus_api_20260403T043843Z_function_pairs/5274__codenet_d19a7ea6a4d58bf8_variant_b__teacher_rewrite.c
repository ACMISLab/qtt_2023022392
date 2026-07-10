/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5274
 * Dataset record id: teacher::codenet_d19a7ea6a4d58bf8_variant_b::grounded_direct_v1
 * sample_id: codenet_d19a7ea6a4d58bf8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int region_grow_neighborhood_sum(const int *mat, int rows, int cols,
                                 int src_r, int src_c, int max_delta,
                                 int *visited, int *parent, int *neigh_sum,
                                 int *queue)
{
    int total;
    int i;
    int head;
    int tail;
    int reached;
    int drow[4] = {-1, 1, 0, 0};
    int dcol[4] = {0, 0, -1, 1};

    if (mat == 0 || visited == 0 || parent == 0 || neigh_sum == 0 || queue == 0) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols) return 0;

    total = rows * cols;
    i = 0;
    while (i < total) {
        visited[i] = -1;
        parent[i] = -1;
        neigh_sum[i] = 0;
        i++;
    }

    head = 0;
    tail = 0;
    reached = 0;

    {
        int src = src_r * cols + src_c;
        visited[src] = src;
        parent[src] = src;
        queue[tail++] = src;
        reached = 1;
    }

    while (head < tail) {
        int v = queue[head++];
        int r = v / cols;
        int c = v % cols;
        int sum = 0;
        int rr = r - 1;

        while (rr <= r + 1) {
            int cc = c - 1;
            while (cc <= c + 1) {
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    sum += mat[rr * cols + cc];
                }
                cc++;
            }
            rr++;
        }
        neigh_sum[v] = sum;

        i = 0;
        while (i < 4) {
            int nr = r + drow[i];
            int nc = c + dcol[i];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int w = nr * cols + nc;
                if (visited[w] == -1) {
                    int diff = mat[w] - mat[v];
                    if (diff < 0) diff = -diff;
                    if (diff <= max_delta) {
                        visited[w] = v;
                        parent[w] = v;
                        queue[tail++] = w;
                        reached++;
                    }
                }
            }
            i++;
        }
    }

    return reached;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int region_grow_neighborhood_sum(const int *mat, int rows, int cols, int src_r, int src_c, int max_delta, int *visited, int *parent, int *neigh_sum, int *queue)
{
    int total;
    int i;
    int head;
    int tail;
    int reached;
    int drow[4] = {-1, 1, 0, 0};
    int dcol[4] = {0, 0, -1, 1};

    if (mat == 0 || visited == 0 || parent == 0 || neigh_sum == 0 || queue == 0) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols) return 0;

    total = rows * cols;
    i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(visited + i, vneg1, vl);
        __riscv_vse32_v_i32m1(parent + i, vneg1, vl);
        __riscv_vse32_v_i32m1(neigh_sum + i, vzero, vl);
        i += (int)vl;
    }

    head = 0;
    tail = 0;
    reached = 0;

    {
        int src = src_r * cols + src_c;
        visited[src] = src;
        parent[src] = src;
        queue[tail++] = src;
        reached = 1;
    }

    while (head < tail) {
        int v = queue[head++];
        int r = v / cols;
        int c = v % cols;
        int sum = 0;
        int center = mat[v];

        if (r > 0 && (r + 1) < rows && c > 0 && (c + 1) < cols) {
            int k = 0;
            while (k < 3) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(3 - k));
                const int *row0 = mat + (r - 1) * cols + (c - 1 + k);
                const int *row1 = mat + r * cols + (c - 1 + k);
                const int *row2 = mat + (r + 1) * cols + (c - 1 + k);

                vint32m1_t v0 = __riscv_vle32_v_i32m1(row0, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(row1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(row2, vl);

                vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                vs = __riscv_vadd_vv_i32m1(vs, v2, vl);

                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                vacc = __riscv_vredsum_vs_i32m1_i32m1(vs, vacc, vl);
                sum += __riscv_vmv_x_s_i32m1_i32(vacc);

                k += (int)vl;
            }
        } else {
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        sum += mat[rr * cols + cc];
                    }
                    cc++;
                }
                rr++;
            }
        }

        neigh_sum[v] = sum;

        i = 0;
        while (i < 4) {
            int nr = r + drow[i];
            int nc = c + dcol[i];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int w = nr * cols + nc;
                if (visited[w] == -1) {
                    int diff = mat[w] - center;
                    if (diff < 0) diff = -diff;
                    if (diff <= max_delta) {
                        visited[w] = v;
                        parent[w] = v;
                        queue[tail++] = w;
                        reached++;
                    }
                }
            }
            i++;
        }
    }

    return reached;
}
