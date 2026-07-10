/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5248
 * Dataset record id: teacher::codenet_cfe8a6a8be15f670_simple_seed::grounded_direct_v1
 * sample_id: codenet_cfe8a6a8be15f670_simple_seed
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
void flag_prime_like(const int *arr, int *flag, int n) {
    for (int i = 0; i < n; ++i) {
        int x = arr[i];
        flag[i] = (x == 2) || ((x > 2) && ((x & 1) != 0) && ((x % 3) != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flag_prime_like(const int *arr, int *flag, int n)
{
    if (n <= 0) return;

    uintptr_t arr_lo = (uintptr_t)arr;
    uintptr_t arr_hi = (uintptr_t)(arr + n);
    uintptr_t flag_lo = (uintptr_t)flag;
    uintptr_t flag_hi = (uintptr_t)(flag + n);
    if (!(flag_hi <= arr_lo || flag_lo >= arr_hi)) {
        for (int i = 0; i < n; ++i) {
            int x = arr[i];
            flag[i] = (x == 2) || ((x > 2) && ((x & 1) != 0) && ((x % 3) != 0));
        }
        return;
    }

    const int32_t *a = (const int32_t *)arr;
    int32_t *f = (int32_t *)flag;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1(a + i, vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, (int32_t)2, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vx, (int32_t)2, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, (int32_t)1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, (int32_t)0, vl);

        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, (int32_t)3, vl);
        vbool32_t m_rnz = __riscv_vmsne_vx_i32m1_b32(vrem, (int32_t)0, vl);

        vbool32_t m = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);
        m = __riscv_vmand_mm_b32(m, m_rnz, vl);
        m = __riscv_vmor_mm_b32(m_eq2, m, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, (int32_t)1, m, vl);
        __riscv_vse32_v_i32m1(f + i, vout, vl);
        i += (int)vl;
    }
}
