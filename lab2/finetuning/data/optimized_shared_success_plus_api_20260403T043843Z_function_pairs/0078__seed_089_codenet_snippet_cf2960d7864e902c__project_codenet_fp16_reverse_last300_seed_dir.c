/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0078
 * Dataset record id: seed_089_codenet_snippet_cf2960d7864e902c
 * sample_id: seed_089_codenet_snippet_cf2960d7864e902c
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
long long seed_fn_089_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long n = (long long)nf;
    if (n < 0) n = -n;

    int d = 0;
    long long t = n;
    while (t >= 10) {
        t /= 10;
        d++;
    }

    float MIN = 1.0e30f;
    long long res = n;
    long long p10 = 1;

    for (int i = 0; i <= d; i++) {
        p10 *= 10;
        long long cand = p10 * (n / p10 + 1) - 1;

        long long u = cand;
        int sum = 0;
        while (u > 0) {
            sum += (int)(u % 10);
            u /= 10;
        }

        float score = (sum > 0) ? ((float)cand / (float)sum) : 0.0f;
        if (MIN > score) {
            MIN = score;
            res = cand;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_089_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long n = (long long)nf;
    if (n < 0) {
        n = -n;
    }

    int d = 0;
    long long t = n;
    while (t >= 10) {
        t /= 10;
        d++;
    }

    const int cand_count = d + 1;
    unsigned int cand[20];
    long long p10 = 1;
    for (int i = 0; i < cand_count; i++) {
        p10 *= 10;
        long long x = p10 * (n / p10 + 1) - 1;
        cand[i] = (unsigned int)x;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)cand_count);
    vuint32m1_t vcand = __riscv_vle32_v_u32m1(cand, vl);
    vuint32m1_t v = vcand;
    vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0, vl);

    const unsigned int magic = 0xCCCCCCCDu;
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
    vfloat32m1_t vscore = __riscv_vfdiv_vv_f32m1(vcand_f, vsum_f, vl);

    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(1.0e30f, vl);
    vfloat32m1_t vmin = __riscv_vfredmin_vs_f32m1_f32m1(vscore, vinit, vl);
    float min_score = __riscv_vfmv_f_s_f32m1_f32(vmin);

    vbool32_t meq = __riscv_vmfeq_vf_f32m1_b32(vscore, min_score, vl);
    long first = __riscv_vfirst_m_b32(meq, vl);
    vuint32m1_t vbest = __riscv_vslidedown_vx_u32m1(vcand, (size_t)first, vl);
    unsigned int best_u32 = __riscv_vmv_x_s_u32m1_u32(vbest);
    return (long long)best_u32;
}
