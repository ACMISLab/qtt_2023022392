/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6354
 * Dataset record id: teacher::codenet_7244bb193cb413a2_simple_seed::skeleton_first_v1
 * sample_id: codenet_7244bb193cb413a2_simple_seed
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
int mark_basic_prime_candidates(const int *arr, int *is_prime, int n) {
    int i = 0;
    int count = 0;
    while (i < n) {
        int a = arr[i];
        int v = (a == 2) || ((a > 2) && ((a & 1) != 0));
        is_prime[i] = v;
        count += v;
        i++;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_basic_prime_candidates(const int *arr, int *is_prime, int n)
{
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(va, 2, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(va, 2, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(va, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t m = __riscv_vmor_mm_b32(m_eq2, __riscv_vmand_mm_b32(m_gt2, m_odd, vl), vl);

        vint32m1_t vv = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(is_prime + i), vv, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vv, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
