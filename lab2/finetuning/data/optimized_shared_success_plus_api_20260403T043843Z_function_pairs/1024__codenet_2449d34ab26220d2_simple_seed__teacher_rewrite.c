/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1024
 * Dataset record id: teacher::codenet_2449d34ab26220d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_2449d34ab26220d2_simple_seed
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
void prime_flags_simple(const int *values, int *flags, int n) {
    int idx = 0;
    while (idx < n) {
        int x = values[idx];
        int no_div = 1;
        int i = 3;
        while (i <= x / i) {
            no_div = no_div & ((x % i) != 0);
            i = i + 2;
        }
        flags[idx] = (x == 2) || ((x > 2) && ((x % 2) != 0) && no_div);
        idx = idx + 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_flags_simple(const int *values, int *flags, int n)
{
    for (int idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(values + idx), vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vx, 1, vl), 0, vl);
        vbool32_t active = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);

        vbool32_t no_div = active;

        for (int i = 3; ; i += 2) {
            int64_t i2_64 = (int64_t)i * (int64_t)i;
            if (i2_64 > 2147483647LL) {
                break;
            }
            int32_t i2 = (int32_t)i2_64;

            vbool32_t m_need = __riscv_vmand_mm_b32(no_div, __riscv_vmsge_vx_i32m1_b32(vx, i2, vl), vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, i, vl);
            vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t composite = __riscv_vmand_mm_b32(m_need, div0, vl);
            no_div = __riscv_vmand_mm_b32(no_div, __riscv_vmnot_m_b32(composite, vl), vl);
        }

        vint32m1_t vflag = __riscv_vmv_v_x_i32m1(0, vl);
        vflag = __riscv_vmerge_vxm_i32m1(vflag, 1, m_eq2, vl);
        vflag = __riscv_vmerge_vxm_i32m1(vflag, 1, no_div, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + idx), vflag, vl);

        idx += (int)vl;
    }
}
