/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0074
 * Dataset record id: seed_085_codenet_snippet_1485cb31ca3ce48e
 * sample_id: seed_085_codenet_snippet_1485cb31ca3ce48e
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
long long seed_fn_085_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long n = (long long)nf;
    if (n < 0) n = -n;
    long long res = n;

    long long t0 = n;
    int s0 = 0;
    while (t0 > 0) {
        s0 += (int)(t0 % 10);
        t0 /= 10;
    }
    float bestScore = (s0 > 0) ? ((float)n / (float)s0) : 0.0f;

    long long tenPower = 1;
    while (n / tenPower >= 1 && tenPower <= 1000000000000000000LL / 10) {
        tenPower *= 10;
        long long cand = tenPower * (n / tenPower + 1) - 1;

        long long tc = cand;
        int sc = 0;
        while (tc > 0) {
            sc += (int)(tc % 10);
            tc /= 10;
        }
        float score = (sc > 0) ? ((float)cand / (float)sc) : 0.0f;
        if (bestScore > score) {
            res = cand;
            bestScore = score;
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_085_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long n = (long long)nf;
    if (n < 0) n = -n;
    long long res = n;

    const unsigned int pow10_arr[5] = {1u, 10u, 100u, 1000u, 10000u};
    size_t vl = __riscv_vsetvl_e32m2(5);
    vuint32m2_t vpow10 = __riscv_vle32_v_u32m2(pow10_arr, vl);

    unsigned int vn = (unsigned int)n;
    vuint32m2_t vvn = __riscv_vmv_v_x_u32m2(vn, vl);
    vuint32m2_t qn = __riscv_vdivu_vv_u32m2(vvn, vpow10, vl);
    vuint32m2_t dn = __riscv_vremu_vx_u32m2(qn, 10, vl);
    vuint32m1_t redn = __riscv_vredsum_vs_u32m2_u32m1(dn, __riscv_vmv_v_x_u32m1(0, 1), vl);
    int s0 = (int)__riscv_vmv_x_s_u32m1_u32(redn);

    float bestScore = (s0 > 0) ? ((float)n / (float)s0) : 0.0f;

    long long tenPower = 1;
    while (n / tenPower >= 1 && tenPower <= 1000000000000000000LL / 10) {
        tenPower *= 10;
        long long cand = tenPower * (n / tenPower + 1) - 1;

        unsigned int vc = (unsigned int)cand;
        vuint32m2_t vvc = __riscv_vmv_v_x_u32m2(vc, vl);
        vuint32m2_t qc = __riscv_vdivu_vv_u32m2(vvc, vpow10, vl);
        vuint32m2_t dc = __riscv_vremu_vx_u32m2(qc, 10, vl);
        vuint32m1_t redc = __riscv_vredsum_vs_u32m2_u32m1(dc, __riscv_vmv_v_x_u32m1(0, 1), vl);
        int sc = (int)__riscv_vmv_x_s_u32m1_u32(redc);

        float score = (sc > 0) ? ((float)cand / (float)sc) : 0.0f;
        if (bestScore > score) {
            res = cand;
            bestScore = score;
        }
    }

    return res;
}
