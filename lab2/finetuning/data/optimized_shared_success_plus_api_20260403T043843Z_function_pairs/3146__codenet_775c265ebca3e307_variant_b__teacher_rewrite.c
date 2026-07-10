/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3146
 * Dataset record id: teacher::codenet_775c265ebca3e307_variant_b::grounded_direct_v1
 * sample_id: codenet_775c265ebca3e307_variant_b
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
void trace_zero_basin(const int *mat, int rows, int cols, int r, int c,
                      int *cells, int *cell_count, int *edge_accum, unsigned char *visited) {
    if (!mat || !cells || !cell_count || !edge_accum || !visited) {
        return;
    }
    if (r < 0 || r >= rows || c < 0 || c >= cols) {
        return;
    }

    int idx = r * cols + c;
    if (visited[idx] || mat[idx] != 0) {
        return;
    }

    visited[idx] = 1;
    cells[(*cell_count)++] = idx;

    for (int nr = r - 1; nr <= r + 1; ++nr) {
        for (int nc = c - 1; nc <= c + 1; ++nc) {
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (nr == r && nc == c) {
                continue;
            }

            int nidx = nr * cols + nc;
            if (mat[nidx] == 0) {
                if (!visited[nidx]) {
                    trace_zero_basin(mat, rows, cols, nr, nc, cells, cell_count, edge_accum, visited);
                }
            } else {
                *edge_accum += mat[nidx];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void trace_zero_basin(const int *mat, int rows, int cols, int r, int c, int *cells, int *cell_count, int *edge_accum, unsigned char *visited)
{
    if (!mat || !cells || !cell_count || !edge_accum || !visited) {
        return;
    }
    if (r < 0 || r >= rows || c < 0 || c >= cols) {
        return;
    }

    int idx = r * cols + c;
    if (visited[idx] || mat[idx] != 0) {
        return;
    }

    visited[idx] = 1;
    cells[(*cell_count)++] = idx;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int nr = r - 1; nr <= r + 1; ++nr) {
        if (nr < 0 || nr >= rows) {
            continue;
        }

        int nc_start = c - 1;
        int nc_end = c + 1;
        if (nc_start < 0) {
            nc_start = 0;
        }
        if (nc_end >= cols) {
            nc_end = cols - 1;
        }

        int len = nc_end - nc_start + 1;
        if (len > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)len);
            const int *p = mat + nr * cols + nc_start;
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }
    }
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int local_edge_add = 0;
    __riscv_vse32_v_i32m1(&local_edge_add, red, 1);
    *edge_accum += local_edge_add;

    for (int nr = r - 1; nr <= r + 1; ++nr) {
        for (int nc = c - 1; nc <= c + 1; ++nc) {
            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (nr == r && nc == c) {
                continue;
            }

            int nidx = nr * cols + nc;
            if (mat[nidx] == 0 && !visited[nidx]) {
                trace_zero_basin(mat, rows, cols, nr, nc, cells, cell_count, edge_accum, visited);
            }
        }
    }
}
