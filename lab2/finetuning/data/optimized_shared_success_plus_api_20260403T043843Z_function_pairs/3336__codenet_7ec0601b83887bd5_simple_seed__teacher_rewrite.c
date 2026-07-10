/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3336
 * Dataset record id: teacher::codenet_7ec0601b83887bd5_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ec0601b83887bd5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void mark_prime_candidates(const int *values, int *is_candidate, int n) {
    for (int i = 0; i < n; ++i) {
        int x = values[i];
        is_candidate[i] = (x > 1 && (x % 2) != 0) ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_candidates(const int *values, int *is_candidate, int n)
{
    int i = 0;
    const int32_t *vin = (const int32_t *)values;
    int32_t *vout = (int32_t *)is_candidate;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1(vin + i, vl);

        vbool32_t gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        vint32m1_t lsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(lsb, 0, vl);
        vbool32_t m = __riscv_vmand_mm_b32(gt1, odd, vl);

        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t res = __riscv_vmerge_vxm_i32m1(zeros, 1, m, vl);

        __riscv_vse32_v_i32m1(vout + i, res, vl);
        i += (int)vl;
    }
}
