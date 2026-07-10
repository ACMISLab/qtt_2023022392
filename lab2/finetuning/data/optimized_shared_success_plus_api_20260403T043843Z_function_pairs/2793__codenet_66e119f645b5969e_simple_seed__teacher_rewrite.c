/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2793
 * Dataset record id: teacher::codenet_66e119f645b5969e_simple_seed::grounded_direct_v1
 * sample_id: codenet_66e119f645b5969e_simple_seed
 * split: train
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
int sum_grid_path_distance(const char *grid, int h, int w, const int *px, const int *py, int point_count) {
    int total = 0;
    int idx = 1;

    while (idx < point_count) {
        int i = px[idx - 1];
        int j = py[idx - 1];
        int ti = px[idx];
        int tj = py[idx];
        int d = 0;

        while (i != ti || j != tj) {
            if (i < ti) {
                ++i;
            } else if (i > ti) {
                --i;
            } else if (j < tj) {
                ++j;
            } else {
                --j;
            }

            if (i < 0 || j < 0 || i >= h || j >= w || grid[i * w + j] == 'X') {
                return -1;
            }
            ++d;
        }

        total += d;
        ++idx;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_grid_path_distance(const char *grid, int h, int w, const int *px, const int *py, int point_count)
{
    int total = 0;
    int idx = 1;

    while (idx < point_count) {
        int i0 = px[idx - 1];
        int j0 = py[idx - 1];
        int ti = px[idx];
        int tj = py[idx];

        int di = ti - i0;
        if (di < 0) di = -di;
        int dj = tj - j0;
        if (dj < 0) dj = -dj;

        if (di) {
            if (j0 < 0 || j0 >= w) {
                return -1;
            }

            int min_i = (i0 < ti) ? (i0 + 1) : ti;
            int max_i = (i0 < ti) ? ti : (i0 - 1);
            if (min_i < 0 || max_i >= h) {
                return -1;
            }

            const int8_t *p = (const int8_t *)(grid + (size_t)min_i * (size_t)w + (size_t)j0);
            ptrdiff_t stride = (ptrdiff_t)w;
            size_t remaining = (size_t)di;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vint8m1_t v = __riscv_vlse8_v_i8m1(p, stride, vl);
                vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)'X', vl);
                if (__riscv_vcpop_m_b8(m, vl)) {
                    return -1;
                }
                p += (ptrdiff_t)vl * stride;
                remaining -= vl;
            }
        }

        if (dj) {
            if (ti < 0 || ti >= h) {
                return -1;
            }

            int min_j = (j0 < tj) ? (j0 + 1) : tj;
            int max_j = (j0 < tj) ? tj : (j0 - 1);
            if (min_j < 0 || max_j >= w) {
                return -1;
            }

            const int8_t *p = (const int8_t *)(grid + (size_t)ti * (size_t)w + (size_t)min_j);
            size_t remaining = (size_t)dj;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vint8m1_t v = __riscv_vle8_v_i8m1(p, vl);
                vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)'X', vl);
                if (__riscv_vcpop_m_b8(m, vl)) {
                    return -1;
                }
                p += vl;
                remaining -= vl;
            }
        }

        total += di + dj;
        ++idx;
    }

    return total;
}
