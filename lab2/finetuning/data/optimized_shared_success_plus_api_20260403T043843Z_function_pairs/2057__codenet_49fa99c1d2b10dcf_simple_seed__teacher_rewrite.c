/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2057
 * Dataset record id: teacher::codenet_49fa99c1d2b10dcf_simple_seed::grounded_direct_v1
 * sample_id: codenet_49fa99c1d2b10dcf_simple_seed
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
void fill_min_steps(const int C[6], int MAX, int T[]) {
    for (int j = 0; j <= MAX; j++) T[j] = 10000;
    T[0] = 0;
    for (int i = 0; i < 6; i++) {
        for (int j = C[i]; j <= MAX; j++) {
            int candidate = T[j - C[i]] + 1;
            if (candidate < T[j]) T[j] = candidate;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_min_steps(const int C[6], int MAX, int T[])
{
    if (MAX >= 0) {
        int j = 0;
        while (j <= MAX) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(MAX - j + 1));
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)10000, vl);
            __riscv_vse32_v_i32m1((int32_t *)(T + j), vfill, vl);
            j += (int)vl;
        }
    }

    T[0] = 0;

    for (int i = 0; i < 6; ++i) {
        int ci = C[i];
        for (int j0 = ci; j0 <= MAX; j0 += ci) {
            int len = MAX - j0 + 1;
            if (len > ci) len = ci;

            int k = 0;
            while (k < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - k));
                const int *prev_ptr = T + (j0 - ci) + k;
                int *cur_ptr = T + j0 + k;

                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)prev_ptr, vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, (int32_t)1, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)cur_ptr, vl);

                vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vcand, vcur, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vcur, vcand, m, vl);
                __riscv_vse32_v_i32m1((int32_t *)cur_ptr, vout, vl);
                k += (int)vl;
            }
        }
    }
}
