/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0838
 * Dataset record id: teacher::codenet_134af15b1084c545_simple_seed::grounded_direct_v1
 * sample_id: codenet_134af15b1084c545_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int min_row_sum_id(const int *d, int V) {
    long long resSum = 0;
    int resId = -1;
    for (int i = 0; i < V; ++i) {
        long long cur = 0;
        for (int j = 0; j < V; ++j) {
            cur += d[i * V + j];
        }
        if (resId == -1 || cur < resSum) {
            resSum = cur;
            resId = i;
        }
    }
    return resId;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_row_sum_id(const int *d, int V)
{
    long long resSum = 0;
    int resId = -1;

    for (int i = 0; i < V; ++i) {
        const int *row = d + i * V;
        long long cur = 0;
        if (V > 0) {
            size_t vlmax = __riscv_vsetvl_e64m2((size_t)V);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            int j = 0;
            while (j < V) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(V - j));
                vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                j += (int)vl;
            }

            size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
            int64_t out;
            __riscv_vse64_v_i64m1(&out, vsum, vl1);
            cur = (long long)out;
        }

        if (resId == -1 || cur < resSum) {
            resSum = cur;
            resId = i;
        }
    }

    return resId;
}
