/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2524
 * Dataset record id: teacher::codenet_5b0967842f1d2ce4_simple_seed::grounded_direct_v1
 * sample_id: codenet_5b0967842f1d2ce4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int compute_senbei_score(int r, int c, const int *keel, const int *senbei) {
    int ma = 0;
    for (int j = 0; j < c; j++) {
        int ones = 0;
        for (int i = 0; i < r; i++) {
            int v = senbei[i * c + j];
            if (keel[i] == 1) v = 1 - v;
            ones += v;
        }
        ma += (ones > r - ones) ? ones : (r - ones);
    }
    return ma;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_senbei_score(int r, int c, const int *keel, const int *senbei)
{
    int ma = 0;
    if (r <= 0 || c <= 0) return 0;

    for (int j = 0; j < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < r; i++) {
            const size_t off = (size_t)i * (size_t)c + (size_t)j;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(senbei + off), vl);

            if (keel[i] == 1) {
                v = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(v, -1, vl), 1, vl);
            }

            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vzeros = __riscv_vsub_vv_i32m1(vr, vacc, vl);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vacc, vzeros, vl);
        vint32m1_t vma =
            __riscv_vredsum_vs_i32m1_i32m1(vbest, __riscv_vmv_v_x_i32m1(0, vl), vl);
        ma += (int)__riscv_vmv_x_s_i32m1_i32(vma);

        j += (int)vl;
    }

    return ma;
}
