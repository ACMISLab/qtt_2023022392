/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5566
 * Dataset record id: teacher::codenet_de7e38b7d33e6146_simple_seed::grounded_direct_v1
 * sample_id: codenet_de7e38b7d33e6146_simple_seed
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
void mark_prime_step(const int *arr, int *out, int n, int d) {
    if (d == 0) d = 1;
    for (int i = 0; i < n; ++i) {
        int x = arr[i];
        out[i] = (x > 1) && (x % d != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_step(const int *arr, int *out, int n, int d)
{
    if (d == 0) d = 1;
    if (n <= 0) return;

    const int32_t *in = (const int32_t *)arr;
    int32_t *outp = (int32_t *)out;
    size_t remaining = (size_t)n;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vx = __riscv_vle32_v_i32m1(in, vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, (int32_t)d, vl);
        vbool32_t m_ne0 = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_gt1, m_ne0, vl);

        vint32m1_t vout =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);

        __riscv_vse32_v_i32m1(outp, vout, vl);
        in += (ptrdiff_t)vl;
        outp += (ptrdiff_t)vl;
        remaining -= vl;
    }
}
