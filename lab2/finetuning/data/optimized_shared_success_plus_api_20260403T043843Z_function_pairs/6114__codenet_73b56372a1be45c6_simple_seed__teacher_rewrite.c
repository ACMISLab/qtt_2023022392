/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6114
 * Dataset record id: teacher::codenet_73b56372a1be45c6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_73b56372a1be45c6_simple_seed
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
int next(int count, int R, int C, const int *data, const _Bool *gyou) {
    if (count != R) return 0;
    int best = 0;
    for (int j = 0; j < C; ++j) {
        int sum = 0;
        for (int i = 0; i < R; ++i) {
            if (gyou[i]) sum += data[i * C + j];
        }
        if (j == 0 || sum > best) best = sum;
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int next(int count, int R, int C, const int *data, const _Bool *gyou) {
    if (count != R) return 0;

    if (C <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0, vlmax);

    int first = 1;
    int j = 0;
    while (j < C) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < R; ++i) {
            if (gyou[i]) {
                const int32_t *rowp = (const int32_t *)(data + (int64_t)i * (int64_t)C + j);
                vint32m1_t vrow = __riscv_vle32_v_i32m1(rowp, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
            }
        }

        if (first) {
            vbest = vsum;
            first = 0;
        } else {
            vbest = __riscv_vmax_vv_i32m1(vbest, vsum, vl);
        }

        j += (int)vl;
    }

    vint32m1_t vmaxv = __riscv_vredmax_vs_i32m1_i32m1(vbest, vbest, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vmaxv);
}
