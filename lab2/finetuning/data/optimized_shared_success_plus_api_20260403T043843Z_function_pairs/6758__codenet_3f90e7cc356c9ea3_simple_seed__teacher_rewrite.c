/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6758
 * Dataset record id: teacher::codenet_3f90e7cc356c9ea3_simple_seed::grounded_direct_v1
 * sample_id: codenet_3f90e7cc356c9ea3_simple_seed
 * split: val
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
void mark_prime_candidate(const int *nums, int *flags, int n, int divisor){
    int d = divisor == 0 ? 1 : divisor;
    for(int i = 0; i < n; ++i){
        int x = nums[i];
        flags[i] = (x > 1) && (x % d != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_candidate(const int *nums, int *flags, int n, int divisor)
{
    int d = (divisor == 0) ? 1 : divisor;
    if (n <= 0) return;

    if (d == 1 || d == -1) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            __riscv_vse32_v_i32m1((int32_t *)(flags + i),
                                  __riscv_vmv_v_x_i32m1(0, vl), vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(nums + i), vl);

        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, (int32_t)d, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
        m = __riscv_vmand_mm_b32(m, __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl), vl);

        vint32m1_t vres = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl),
                                                   1, m, vl);

        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vres, vl);
        i += (int)vl;
    }
}
