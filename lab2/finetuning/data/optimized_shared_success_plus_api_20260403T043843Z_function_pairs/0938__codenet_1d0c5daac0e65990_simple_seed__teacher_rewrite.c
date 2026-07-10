/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0938
 * Dataset record id: teacher::codenet_1d0c5daac0e65990_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d0c5daac0e65990_simple_seed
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
void prime(const int *values, int *flags, int n) {
    for (int i = 0; i < n; ++i) {
        int x = values[i];
        int ge2 = x >= 2;
        int eq2 = x == 2;
        int odd = (x & 1) != 0;
        flags[i] = ge2 && (eq2 || odd);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime(const int *values, int *flags, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);

        const vbool32_t ge2 = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
        const vbool32_t eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        const vint32m1_t voddbits = __riscv_vand_vx_i32m1(vx, 1, vl);
        const vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(voddbits, 0, vl);

        const vbool32_t eq2_or_odd = __riscv_vmor_mm_b32(eq2, odd, vl);
        const vbool32_t is_prime = __riscv_vmand_mm_b32(ge2, eq2_or_odd, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero, 1, is_prime, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflags, vl);

        i += (int)vl;
    }
}
