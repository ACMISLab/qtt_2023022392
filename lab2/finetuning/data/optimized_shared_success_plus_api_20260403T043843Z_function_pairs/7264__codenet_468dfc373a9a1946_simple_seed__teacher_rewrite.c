/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7264
 * Dataset record id: teacher::codenet_468dfc373a9a1946_simple_seed::grounded_direct_v1
 * sample_id: codenet_468dfc373a9a1946_simple_seed
 * split: test
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int expand_from_cell(int H, int W, const char *field, int *d, int px, int py) {
    int i, j;
    int updated = 0;
    int pidx = px * W + py;

    for (i = -1; i <= 1; ++i) {
        for (j = -1; j <= 1; ++j) {
            if ((i == 0 || j == 0) && (i != 0 || j != 0)) {
                int nx = px + i;
                int ny = py + j;
                if (nx >= 0 && nx < H && ny >= 0 && ny < W) {
                    int nidx = nx * W + ny;
                    if (d[nidx] < 0 && field[nidx] != 'X') {
                        d[nidx] = d[pidx] + 1;
                        ++updated;
                    }
                }
            }
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_from_cell(int H, int W, const char *field, int *d, int px, int py) {
    int pidx = px * W + py;
    int32_t *d32 = (int32_t *)d;
    int32_t base_val = (int32_t)(d32[pidx] + 1);

    int32_t idxs[4] = {0, 0, 0, 0};
    int32_t flags[4] = {0, 0, 0, 0};

    {
        int nx = px - 1, ny = py;
        if (nx >= 0 && nx < H && ny >= 0 && ny < W) {
            int nidx = nx * W + ny;
            if (d32[nidx] < 0 && field[nidx] != 'X') {
                idxs[0] = (int32_t)nidx;
                flags[0] = 1;
            }
        }
    }
    {
        int nx = px + 1, ny = py;
        if (nx >= 0 && nx < H && ny >= 0 && ny < W) {
            int nidx = nx * W + ny;
            if (d32[nidx] < 0 && field[nidx] != 'X') {
                idxs[1] = (int32_t)nidx;
                flags[1] = 1;
            }
        }
    }
    {
        int nx = px, ny = py - 1;
        if (nx >= 0 && nx < H && ny >= 0 && ny < W) {
            int nidx = nx * W + ny;
            if (d32[nidx] < 0 && field[nidx] != 'X') {
                idxs[2] = (int32_t)nidx;
                flags[2] = 1;
            }
        }
    }
    {
        int nx = px, ny = py + 1;
        if (nx >= 0 && nx < H && ny >= 0 && ny < W) {
            int nidx = nx * W + ny;
            if (d32[nidx] < 0 && field[nidx] != 'X') {
                idxs[3] = (int32_t)nidx;
                flags[3] = 1;
            }
        }
    }

    const size_t vl = __riscv_vsetvl_e32m1(4);
    const vint32m1_t vflags = __riscv_vle32_v_i32m1((const int32_t *)flags, vl);
    const vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vflags, vacc0, vl);
    const int updated = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

    if (flags[0]) d32[idxs[0]] = base_val;
    if (flags[1]) d32[idxs[1]] = base_val;
    if (flags[2]) d32[idxs[2]] = base_val;
    if (flags[3]) d32[idxs[3]] = base_val;

    return updated;
}
