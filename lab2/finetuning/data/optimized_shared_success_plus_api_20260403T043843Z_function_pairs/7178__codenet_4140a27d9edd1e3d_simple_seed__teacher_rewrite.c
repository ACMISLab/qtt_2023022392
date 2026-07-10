/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7178
 * Dataset record id: teacher::codenet_4140a27d9edd1e3d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_4140a27d9edd1e3d_simple_seed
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
void mark_prime_candidates(const int *values, int *flags, int n) {
    for (int i = 0; i < n; ++i) {
        int p = values[i];
        int gt1 = p > 1;
        int eq2 = p == 2;
        int odd = (p % 2) != 0;
        flags[i] = gt1 && (eq2 || odd);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_candidates(const int *values, int *flags, int n)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);

        vbool32_t gt1 = __riscv_vmsgt_vx_i32m1_b32(vp, 1, vl);
        vbool32_t eq2 = __riscv_vmseq_vx_i32m1_b32(vp, 2, vl);

        vint32m1_t vlow = __riscv_vand_vx_i32m1(vp, 1, vl);
        vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(vlow, 0, vl);

        vbool32_t tmp = __riscv_vmor_mm_b32(eq2, odd, vl);
        vbool32_t ok = __riscv_vmand_mm_b32(gt1, tmp, vl);

        vint32m1_t out = __riscv_vmv_v_x_i32m1(0, vl);
        out = __riscv_vadd_vx_i32m1_m(ok, out, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + i), out, vl);

        i += (int)vl;
    }
}
