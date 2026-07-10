/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4948
 * Dataset record id: teacher::codenet_c17bea31e760b86b_simple_seed::grounded_direct_v1
 * sample_id: codenet_c17bea31e760b86b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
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
void eratos(int n, float *prime){
    if (!prime) return;
    if (n >= 0) prime[0] = 0.0f;
    if (n >= 1) prime[1] = 0.0f;
    for (int i = 2; i <= n; ++i) {
        float x = prime[i];
        float flag = (i == 2 || (i & 1)) ? 1.0f : 0.0f;
        prime[i] = x * 0.0f + flag;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, float *prime)
{
    if (!prime) return;
    if (n >= 0) prime[0] = 0.0f;
    if (n >= 1) prime[1] = 0.0f;

    if (n < 2) return;
    prime[2] = 1.0f;

    for (int i = 3; i <= n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vind, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);

        vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(prime + i, vout, vl);
        vout = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        __riscv_vse32_v_f32m1_m(m_odd, prime + i, vout, vl);

        i += (int)vl;
    }
}
