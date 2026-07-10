/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0079
 * Dataset record id: seed_090_codenet_snippet_a3fe3e2ee9259c79
 * sample_id: seed_090_codenet_snippet_a3fe3e2ee9259c79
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
double seed_fn_090_codenet_snip(const _Float16 *restrict in, int idx) {
    float base = (float)in[idx];
    if (base < 0.0f) {
        base = -base;
    }

    long long rounded = (long long)(base + 0.5f);
    if (rounded < 1) {
        rounded = 1;
    }

    float frac = base - (float)rounded;
    if (frac < 0.0f) {
        frac = -frac;
    }

    long long best_value = rounded;
    long long tmp = rounded;
    int best_sum = 0;
    while (tmp > 0) {
        best_sum += (int)(tmp % 10);
        tmp /= 10;
    }
    float best_ratio = (float)best_value / (float)(best_sum > 0 ? best_sum : 1);

    long long probe = rounded;
    long long place = 1;
    while (probe >= 10 && place <= 1000000000000000000LL / 10) {
        int digit = (int)(probe % 10);
        long long cand = rounded + (long long)(9 - digit) * place;
        long long cur = cand;
        int sum = 0;
        while (cur > 0) {
            sum += (int)(cur % 10);
            cur /= 10;
        }

        float ratio = (float)cand / (float)(sum > 0 ? sum : 1) + 0.05f * frac;
        if (ratio < best_ratio) {
            best_ratio = ratio;
            best_value = cand;
        }

        probe /= 10;
        place *= 10;
    }
    return (double)best_value + 0.001 * (double)best_ratio;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_090_codenet_snip(const _Float16 *restrict in, int idx) {
    float base = (float)in[idx];
    if (base < 0.0f) {
        base = -base;
    }

    long long rounded = (long long)(base + 0.5f);
    if (rounded < 1) {
        rounded = 1;
    }

    float frac = base - (float)rounded;
    if (frac < 0.0f) {
        frac = -frac;
    }
    const float adj = 0.05f * frac;

    long long best_value = rounded;
    long long tmp = rounded;
    int best_sum = 0;
    while (tmp > 0) {
        best_sum += (int)(tmp % 10);
        tmp /= 10;
    }
    float best_ratio = (float)best_value / (float)(best_sum > 0 ? best_sum : 1);

    unsigned int cand_arr[20];
    int cand_count = 0;
    long long probe = rounded;
    long long place = 1;
    while (probe >= 10 && place <= 1000000000000000000LL / 10) {
        int digit = (int)(probe % 10);
        long long cand = rounded + (long long)(9 - digit) * place;
        cand_arr[cand_count++] = (unsigned int)cand;
        probe /= 10;
        place *= 10;
    }

    if (cand_count > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)cand_count);
        vuint32m1_t vcand = __riscv_vle32_v_u32m1(cand_arr, vl);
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

        vuint32m1_t vsum_safe = __riscv_vmaxu_vx_u32m1(vsum, 1, vl);
        vfloat32m1_t vcand_f = __riscv_vfcvt_f_xu_v_f32m1(vcand, vl);
        vfloat32m1_t vsum_f = __riscv_vfcvt_f_xu_v_f32m1(vsum_safe, vl);
        vfloat32m1_t vratio = __riscv_vfdiv_vv_f32m1(vcand_f, vsum_f, vl);
        vfloat32m1_t vadj = __riscv_vfmv_v_f_f32m1(adj, vl);
        vratio = __riscv_vfadd_vv_f32m1(vratio, vadj, vl);

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(1.0e30f, vl);
        vfloat32m1_t vmin = __riscv_vfredmin_vs_f32m1_f32m1(vratio, vinit, vl);
        float min_ratio = __riscv_vfmv_f_s_f32m1_f32(vmin);

        if (min_ratio < best_ratio) {
            vbool32_t meq = __riscv_vmfeq_vf_f32m1_b32(vratio, min_ratio, vl);
            long first = __riscv_vfirst_m_b32(meq, vl);
            vuint32m1_t vbest = __riscv_vslidedown_vx_u32m1(vcand, (size_t)first, vl);
            unsigned int best_u32 = __riscv_vmv_x_s_u32m1_u32(vbest);
            best_value = (long long)best_u32;
            best_ratio = min_ratio;
        }
    }

    return (double)best_value + 0.001 * (double)best_ratio;
}
