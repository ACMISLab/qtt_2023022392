/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0076
 * Dataset record id: seed_087_codenet_snippet_592d15c58a376b76
 * sample_id: seed_087_codenet_snippet_592d15c58a376b76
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
long long seed_fn_087_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long N = (long long)nf;
    if (N < 0) N = -N;

    int digits[32];
    int len = 0;
    if (N == 0) {
        digits[len++] = 0;
    } else {
        long long t = N;
        while (t > 0 && len < 32) {
            digits[len++] = (int)(t % 10);
            t /= 10;
        }
        for (int i = 0; i < len / 2; i++) {
            int tmp = digits[i];
            digits[i] = digits[len - 1 - i];
            digits[len - 1 - i] = tmp;
        }
    }

    float mini = 1.0e30f;
    long long snuke = N;

    for (int i = 0; i < len; i++) {
        int start = digits[i];
        for (int j = start; j <= 9; j++) {
            long long M = 0;
            for (int k = 0; k < len; k++) {
                int d = digits[k];
                if (k == i) d = j;
                else if (k > i) d = 9;
                M = M * 10 + (long long)d;
            }

            long long v = M;
            long long ds = 0;
            for (int k = 0; k < 20; k++) {
                ds += v % 10;
                v /= 10;
            }

            float temp = (ds > 0) ? ((float)M / (float)ds) : 0.0f;
            if (mini > temp) {
                mini = temp;
                snuke = M;
            }
        }
    }
    return snuke;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_087_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long N = (long long)nf;
    if (N < 0) {
        N = -N;
    }

    int digits[32];
    int len = 0;
    if (N == 0) {
        digits[len++] = 0;
    } else {
        long long t = N;
        while (t > 0 && len < 32) {
            digits[len++] = (int)(t % 10);
            t /= 10;
        }
        for (int i = 0; i < len / 2; i++) {
            int tmp = digits[i];
            digits[i] = digits[len - 1 - i];
            digits[len - 1 - i] = tmp;
        }
    }

    float mini = 1.0e30f;
    long long snuke = N;

    long long pow10[32];
    pow10[0] = 1;
    for (int i = 1; i <= len; i++) {
        pow10[i] = pow10[i - 1] * 10;
    }

    long long prefix = 0;
    const unsigned int magic = 0xCCCCCCCDu;

    for (int i = 0; i < len; i++) {
        const int start = digits[i];
        const int cnt = 10 - start;
        const int suffix_len = len - 1 - i;
        const unsigned int pow = (unsigned int)pow10[suffix_len];
        const unsigned int base = (unsigned int)(prefix * (long long)pow * 10 + ((long long)pow - 1));

        size_t vl = __riscv_vsetvl_e32m1((size_t)cnt);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (unsigned int)start, vl);
        vuint32m1_t vM = __riscv_vmul_vx_u32m1(vj, pow, vl);
        vM = __riscv_vadd_vx_u32m1(vM, base, vl);

        vuint32m1_t v = vM;
        vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0, vl);
        for (int iter = 0; iter < 8; iter++) {
            vuint32m1_t vq = __riscv_vmulhu_vx_u32m1(v, magic, vl);
            vq = __riscv_vsrl_vx_u32m1(vq, 3, vl);
            vuint32m1_t vq10 = __riscv_vmul_vx_u32m1(vq, 10, vl);
            vuint32m1_t vrem = __riscv_vsub_vv_u32m1(v, vq10, vl);
            vsum = __riscv_vadd_vv_u32m1(vsum, vrem, vl);
            v = vq;
        }

        vuint32m1_t vsum_safe = __riscv_vmaxu_vx_u32m1(vsum, 1, vl);
        vfloat32m1_t vMf = __riscv_vfcvt_f_xu_v_f32m1(vM, vl);
        vfloat32m1_t vdsf = __riscv_vfcvt_f_xu_v_f32m1(vsum_safe, vl);
        vfloat32m1_t vratio = __riscv_vfdiv_vv_f32m1(vMf, vdsf, vl);

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(1.0e30f, vl);
        vfloat32m1_t vmin = __riscv_vfredmin_vs_f32m1_f32m1(vratio, vinit, vl);
        float local_min = __riscv_vfmv_f_s_f32m1_f32(vmin);

        if (local_min < mini) {
            vbool32_t meq = __riscv_vmfeq_vf_f32m1_b32(vratio, local_min, vl);
            long first = __riscv_vfirst_m_b32(meq, vl);
            vuint32m1_t vbest = __riscv_vslidedown_vx_u32m1(vM, (size_t)first, vl);
            unsigned int best_u32 = __riscv_vmv_x_s_u32m1_u32(vbest);
            mini = local_min;
            snuke = (long long)best_u32;
        }

        prefix = prefix * 10 + digits[i];
    }

    return snuke;
}
