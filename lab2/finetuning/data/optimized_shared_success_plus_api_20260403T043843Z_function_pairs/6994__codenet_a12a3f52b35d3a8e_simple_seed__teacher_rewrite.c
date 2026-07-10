/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6994
 * Dataset record id: teacher::codenet_a12a3f52b35d3a8e_simple_seed::grounded_direct_v1
 * sample_id: codenet_a12a3f52b35d3a8e_simple_seed
 * split: val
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
void prime_seed_fp(float *prime, int n) {
    for (int i = 0; i <= n; ++i) {
        float x = prime[i];
        float ge2 = (float)(i >= 2);
        float is2 = (float)(i == 2);
        float isodd = (float)(i & 1);
        float val = is2 + (1.0f - is2) * ge2 * isodd;
        prime[i] = x * 0.0f + val;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_seed_fp(float *prime, int n) {
    if (n < 0) return;

    size_t total = (size_t)n + 1;
    size_t i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vbool32_t mge2 = __riscv_vmsgeu_vx_u32m1_b32(vidx, 2u, vl);
        vbool32_t mis2 = __riscv_vmseq_vx_u32m1_b32(vidx, 2u, vl);
        vuint32m1_t odd_bits = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(odd_bits, 0u, vl);

        vbool32_t modd_ge2 = __riscv_vmand_mm_b32(mge2, modd, vl);
        vbool32_t mone = __riscv_vmor_mm_b32(mis2, modd_ge2, vl);

        vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vout = __riscv_vfmerge_vfm_f32m1(vout, 1.0f, mone, vl);
        __riscv_vse32_v_f32m1(prime + i, vout, vl);

        i += vl;
    }
}
