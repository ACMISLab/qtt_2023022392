/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0075
 * Dataset record id: seed_086_codenet_snippet_4c90be28a2fd1472
 * sample_id: seed_086_codenet_snippet_4c90be28a2fd1472
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
long long seed_fn_086_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long N = (long long)nf;
    if (N < 0) N = -N;

    long long ret = N;
    long long tN = N;
    int sN = 0;
    while (tN > 0) {
        sN += (int)(tN % 10);
        tN /= 10;
    }
    float feature = (sN > 0) ? ((float)N / (float)sN) : 0.0f;

    int maxd = 0;
    long long q = N;
    while (q >= 10) {
        q /= 10;
        maxd++;
    }

    long long p10 = 1;
    for (int d = 0; d <= maxd + 1; d++) {
        p10 *= 10;
        long long x = p10 * (N / p10 + 1) - 1;
        long long tx = x;
        int sx = 0;
        while (tx > 0) {
            sx += (int)(tx % 10);
            tx /= 10;
        }
        float fx = (sx > 0) ? ((float)x / (float)sx) : 0.0f;
        if (fx < feature) {
            ret = x;
            feature = fx;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_086_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long N = (long long)nf;
    if (N < 0) {
        N = -N;
    }

    long long tN = N;
    int sN = 0;
    while (tN > 0) {
        sN += (int)(tN % 10);
        tN /= 10;
    }
    float feature = (sN > 0) ? ((float)N / (float)sN) : 0.0f;
    long long ret = N;

    int maxd = 0;
    long long q = N;
    while (q >= 10) {
        q /= 10;
        maxd++;
    }

    const int cand_count = maxd + 2;
    uint32_t cand[20];
    long long p10 = 1;
    for (int d = 0; d < cand_count; d++) {
        p10 *= 10;
        long long x = p10 * (N / p10 + 1) - 1;
        cand[d] = (uint32_t)x;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)cand_count);
    vuint32m1_t vcand = __riscv_vle32_v_u32m1(cand, vl);
    vuint32m1_t v = vcand;
    vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0, vl);

    const uint32_t magic = 0xCCCCCCCDu;
    for (int iter = 0; iter < 8; iter++) {
        vuint32m1_t vq = __riscv_vmulhu_vx_u32m1(v, magic, vl);
        vq = __riscv_vsrl_vx_u32m1(vq, 3, vl);
        vuint32m1_t vq10 = __riscv_vmul_vx_u32m1(vq, 10, vl);
        vuint32m1_t vrem = __riscv_vsub_vv_u32m1(v, vq10, vl);
        vsum = __riscv_vadd_vv_u32m1(vsum, vrem, vl);
        v = vq;
    }

    vfloat32m1_t vcand_f = __riscv_vfcvt_f_xu_v_f32m1(vcand, vl);
    vfloat32m1_t vsum_f = __riscv_vfcvt_f_xu_v_f32m1(vsum, vl);
    vfloat32m1_t vfx = __riscv_vfdiv_vv_f32m1(vcand_f, vsum_f, vl);

    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(1.0e30f, vl);
    vfloat32m1_t vmin = __riscv_vfredmin_vs_f32m1_f32m1(vfx, vinit, vl);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    float min_fx = 0.0f;
    __riscv_vse32_v_f32m1(&min_fx, vmin, vl1);

    if (min_fx < feature) {
        vbool32_t meq = __riscv_vmfeq_vf_f32m1_b32(vfx, min_fx, vl);
        long first = __riscv_vfirst_m_b32(meq, vl);
        vuint32m1_t vsel = __riscv_vslidedown_vx_u32m1(vcand, (size_t)first, vl);
        uint32_t best_u32 = 0;
        __riscv_vse32_v_u32m1(&best_u32, vsel, vl1);
        ret = (long long)best_u32;
    }

    return ret;
}
