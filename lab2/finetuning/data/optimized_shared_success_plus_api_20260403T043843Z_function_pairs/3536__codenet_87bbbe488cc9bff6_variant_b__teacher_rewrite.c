/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3536
 * Dataset record id: teacher::codenet_87bbbe488cc9bff6_variant_b::grounded_direct_v1
 * sample_id: codenet_87bbbe488cc9bff6_variant_b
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
void reorder_and_smooth_rows(int rows, int cols, int mat[rows][cols]) {
    if (rows < 2 || cols < 1) {
        return;
    }

    for (int tail = rows - 1; tail >= 1; --tail) {
        for (int c = 0; c < cols; ++c) {
            int tmp = mat[tail][c];
            mat[tail][c] = mat[0][c];
            mat[0][c] = tmp;
        }

        for (int base = 0; base < cols; base += 8) {
            int stop = base + 8;
            if (stop > cols) {
                stop = cols;
            }
            for (int c = base; c < stop; ++c) {
                int center = mat[0][c];
                int left = (c > 0) ? mat[0][c - 1] : center;
                int right = (c + 1 < cols) ? mat[0][c + 1] : center;
                int down = mat[1][c];
                mat[0][c] = (center * 2 + left + right + down) / 5;
            }
        }

        int r = 0;
        while (r + 1 < tail) {
            long long score_cur = 0;
            long long score_next = 0;

            for (int c = 0; c < cols; ++c) {
                int cur = mat[r][c];
                int cur_down = mat[r + 1][c];
                int d0 = cur_down - cur;
                score_cur += (d0 >= 0) ? d0 : -d0;

                int next = mat[r + 1][c];
                int next_down = (r + 2 <= tail) ? mat[r + 2][c] : mat[r + 1][c];
                int d1 = next_down - next;
                score_next += (d1 >= 0) ? d1 : -d1;
            }

            if (score_cur >= score_next) {
                break;
            }

            for (int c = 0; c < cols; ++c) {
                int tmp = mat[r][c];
                mat[r][c] = mat[r + 1][c];
                mat[r + 1][c] = tmp;
            }
            ++r;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_and_smooth_rows(int rows, int cols, int mat[rows][cols]) {
    if (rows < 2 || cols < 1) {
        return;
    }

    for (int tail = rows - 1; tail >= 1; --tail) {
        int *row0 = &mat[0][0];
        int *rowt = &mat[tail][0];

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_rowt = __riscv_vle32_v_i32m1((const int32_t *)(rowt + c), vl);
            vint32m1_t v_row0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(rowt + c), v_row0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row0 + c), v_rowt, vl);
            c += (int)vl;
        }

        for (int base = 0; base < cols; base += 8) {
            int stop = base + 8;
            if (stop > cols) {
                stop = cols;
            }
            for (int cc = base; cc < stop; ++cc) {
                int center = mat[0][cc];
                int left = (cc > 0) ? mat[0][cc - 1] : center;
                int right = (cc + 1 < cols) ? mat[0][cc + 1] : center;
                int down = mat[1][cc];
                mat[0][cc] = (center * 2 + left + right + down) / 5;
            }
        }

        int r = 0;
        while (r + 1 < tail) {
            const int *rowp0 = &mat[r][0];
            const int *rowp1 = &mat[r + 1][0];
            const int *rowp2 = (r + 2 <= tail) ? &mat[r + 2][0] : &mat[r + 1][0];

            int remaining = cols;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            size_t vl_init = vl;
            vint64m2_t acc_cur = __riscv_vmv_v_x_i64m2(0, vl_init);
            vint64m2_t acc_next = __riscv_vmv_v_x_i64m2(0, vl_init);

            const int32_t *p0 = (const int32_t *)rowp0;
            const int32_t *p1 = (const int32_t *)rowp1;
            const int32_t *p2 = (const int32_t *)rowp2;

            while (remaining > 0) {
                vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(p2, vl);

                vint32m1_t d0 = __riscv_vsub_vv_i32m1(v1, v0, vl);
                vint32m1_t d1 = __riscv_vsub_vv_i32m1(v2, v1, vl);

                vbool32_t m0 = __riscv_vmslt_vx_i32m1_b32(d0, 0, vl);
                vbool32_t m1 = __riscv_vmslt_vx_i32m1_b32(d1, 0, vl);
                vint32m1_t nd0 = __riscv_vneg_v_i32m1(d0, vl);
                vint32m1_t nd1 = __riscv_vneg_v_i32m1(d1, vl);
                vint32m1_t ad0 = __riscv_vmerge_vvm_i32m1(d0, nd0, m0, vl);
                vint32m1_t ad1 = __riscv_vmerge_vvm_i32m1(d1, nd1, m1, vl);

                vint64m2_t w0 = __riscv_vsext_vf2_i64m2(ad0, vl);
                vint64m2_t w1 = __riscv_vsext_vf2_i64m2(ad1, vl);

                acc_cur = __riscv_vadd_vv_i64m2(acc_cur, w0, vl);
                acc_next = __riscv_vadd_vv_i64m2(acc_next, w1, vl);

                p0 += vl;
                p1 += vl;
                p2 += vl;
                remaining -= (int)vl;
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
            long long score_cur = (long long)__riscv_vmv_x_s_i64m1_i64(
                __riscv_vredsum_vs_i64m2_i64m1(acc_cur, vzero, vl_init));
            long long score_next = (long long)__riscv_vmv_x_s_i64m1_i64(
                __riscv_vredsum_vs_i64m2_i64m1(acc_next, vzero, vl_init));

            if (score_cur >= score_next) {
                break;
            }

            int *rowr = &mat[r][0];
            int *rowr1 = &mat[r + 1][0];

            int sc = 0;
            while (sc < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - sc));
                vint32m1_t v_r = __riscv_vle32_v_i32m1((const int32_t *)(rowr + sc), vl);
                vint32m1_t v_r1 = __riscv_vle32_v_i32m1((const int32_t *)(rowr1 + sc), vl);
                __riscv_vse32_v_i32m1((int32_t *)(rowr + sc), v_r1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(rowr1 + sc), v_r, vl);
                sc += (int)vl;
            }

            ++r;
        }
    }
}
