/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7014
 * Dataset record id: teacher::codenet_aae99e3e90f0925a_variant_b::grounded_direct_v1
 * sample_id: codenet_aae99e3e90f0925a_variant_b
 * split: val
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
long long compute_matrix_block_falling_scores(int rows, int cols, const int a[rows][cols], long long row_scores[rows]) {
    long long total = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        long long row_acc = 0;

        for (int c = 0; c < cols; ++c) {
            int m = a[r][c];
            if (m < 0) {
                m = -m;
            }
            if (m > 10) {
                m = 10;
            }

            long long falling = 1;
            for (int i = 1; i <= m; ++i) {
                falling *= (m - i + 1);
            }

            int block_sum = 0;
            for (int br = r; br < r + 2 && br < rows; ++br) {
                for (int bc = c; bc < c + 2 && bc < cols; ++bc) {
                    block_sum += a[br][bc];
                }
            }

            row_acc += falling * (long long)(block_sum + 1);
        }

        row_scores[r] = row_acc;
        total += row_acc;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compute_matrix_block_falling_scores(int rows, int cols, const int a[rows][cols], long long row_scores[rows]) {
    static const int fac[11] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800};

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total = 0;
    for (int r = 0; r < rows; ++r) {
        const int *row0 = a[r];
        long long row_acc = 0;

        if (cols > 1) {
            int c = 0;
            const int limit = cols - 1;

            size_t vlmax64 = __riscv_vsetvl_e64m1((size_t)-1);
            vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax64);

            if (r + 1 < rows) {
                const int *row1 = a[r + 1];

                while (c < limit) {
                    size_t vl = __riscv_vsetvl_e32mf2((size_t)(limit - c));

                    vint32mf2_t v00 = __riscv_vle32_v_i32mf2(&row0[c], vl);
                    vint32mf2_t vneg = __riscv_vneg_v_i32mf2(v00, vl);
                    vint32mf2_t vm = __riscv_vmax_vv_i32mf2(v00, vneg, vl);
                    vm = __riscv_vmin_vx_i32mf2(vm, 10, vl);

                    vuint32mf2_t idx = __riscv_vreinterpret_v_i32mf2_u32mf2(vm);
                    idx = __riscv_vmul_vx_u32mf2(idx, 4, vl);
                    vint32mf2_t vfac = __riscv_vloxei32_v_i32mf2(fac, idx, vl);

                    vint32mf2_t v01 = __riscv_vle32_v_i32mf2(&row0[c + 1], vl);
                    vint32mf2_t v10 = __riscv_vle32_v_i32mf2(&row1[c], vl);
                    vint32mf2_t v11 = __riscv_vle32_v_i32mf2(&row1[c + 1], vl);

                    vint32mf2_t vbs = __riscv_vadd_vv_i32mf2(v00, v01, vl);
                    vbs = __riscv_vadd_vv_i32mf2(vbs, v10, vl);
                    vbs = __riscv_vadd_vv_i32mf2(vbs, v11, vl);
                    vbs = __riscv_vadd_vx_i32mf2(vbs, 1, vl);

                    vacc = __riscv_vwmacc_vv_i64m1(vacc, vfac, vbs, vl);
                    c += (int)vl;
                }
            } else {
                while (c < limit) {
                    size_t vl = __riscv_vsetvl_e32mf2((size_t)(limit - c));

                    vint32mf2_t v00 = __riscv_vle32_v_i32mf2(&row0[c], vl);
                    vint32mf2_t vneg = __riscv_vneg_v_i32mf2(v00, vl);
                    vint32mf2_t vm = __riscv_vmax_vv_i32mf2(v00, vneg, vl);
                    vm = __riscv_vmin_vx_i32mf2(vm, 10, vl);

                    vuint32mf2_t idx = __riscv_vreinterpret_v_i32mf2_u32mf2(vm);
                    idx = __riscv_vmul_vx_u32mf2(idx, 4, vl);
                    vint32mf2_t vfac = __riscv_vloxei32_v_i32mf2(fac, idx, vl);

                    vint32mf2_t v01 = __riscv_vle32_v_i32mf2(&row0[c + 1], vl);
                    vint32mf2_t vbs = __riscv_vadd_vv_i32mf2(v00, v01, vl);
                    vbs = __riscv_vadd_vx_i32mf2(vbs, 1, vl);

                    vacc = __riscv_vwmacc_vv_i64m1(vacc, vfac, vbs, vl);
                    c += (int)vl;
                }
            }

            size_t vlred = __riscv_vsetvl_e64m1((size_t)-1);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlred);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlred);
            row_acc += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
        }

        {
            const int lastc = cols - 1;
            int m = row0[lastc];
            if (m < 0) {
                m = -m;
            }
            if (m > 10) {
                m = 10;
            }

            int block_sum = row0[lastc];
            if (r + 1 < rows) {
                block_sum += a[r + 1][lastc];
            }

            row_acc += (long long)fac[m] * (long long)(block_sum + 1);
        }

        row_scores[r] = row_acc;
        total += row_acc;
    }

    return total;
}
