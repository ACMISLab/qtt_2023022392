/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0073
 * Dataset record id: seed_084_codenet_snippet_2b48a4cb2dac0c18
 * sample_id: seed_084_codenet_snippet_2b48a4cb2dac0c18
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
long long seed_fn_084_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long n = (long long)nf;
    if (n < 0) n = -n;
    long long f = n;

    long long tn = n;
    int sn = 0;
    if (tn == 0) {
        sn = 0;
    } else {
        while (tn > 0) {
            sn += (int)(tn % 10);
            tn /= 10;
        }
    }
    float mn = (sn > 0) ? ((float)n / (float)sn) : 0.0f;

    for (long long d = 1; d <= n && d <= 1000000000000000000LL / 10; d *= 10) {
        long long block = d * 10;
        long long t = (n / block) * block + block - 1;
        long long tt = t;
        int st = 0;
        while (tt > 0) {
            st += (int)(tt % 10);
            tt /= 10;
        }
        float s = (st > 0) ? ((float)t / (float)st) : 0.0f;
        if (s < mn) {
            mn = s;
            f = t;
        }
    }
    return f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_084_codenet_snip(const _Float16 *restrict in, int idx) {
    float nf = (float)in[idx];
    long long n = (long long)nf;
    if (n < 0) n = -n;
    long long f = n;

    const unsigned int pow10_arr[5] = {1u, 10u, 100u, 1000u, 10000u};
    size_t vl = __riscv_vsetvl_e32m2(5);
    vuint32m2_t vpow10 = __riscv_vle32_v_u32m2(pow10_arr, vl);

    unsigned int vn = (unsigned int)n;
    vuint32m2_t vvn = __riscv_vmv_v_x_u32m2(vn, vl);
    vuint32m2_t qn = __riscv_vdivu_vv_u32m2(vvn, vpow10, vl);
    vuint32m2_t dn = __riscv_vremu_vx_u32m2(qn, 10, vl);
    vuint32m1_t redn = __riscv_vredsum_vs_u32m2_u32m1(dn, __riscv_vmv_v_x_u32m1(0, 1), vl);
    int sn = (int)__riscv_vmv_x_s_u32m1_u32(redn);

    float mn = (sn > 0) ? ((float)n / (float)sn) : 0.0f;

    for (long long d = 1; d <= n && d <= 1000000000000000000LL / 10; d *= 10) {
        long long block = d * 10;
        long long t = (n / block) * block + block - 1;

        unsigned int vt = (unsigned int)t;
        vuint32m2_t vvt = __riscv_vmv_v_x_u32m2(vt, vl);
        vuint32m2_t qt = __riscv_vdivu_vv_u32m2(vvt, vpow10, vl);
        vuint32m2_t dt = __riscv_vremu_vx_u32m2(qt, 10, vl);
        vuint32m1_t redt = __riscv_vredsum_vs_u32m2_u32m1(dt, __riscv_vmv_v_x_u32m1(0, 1), vl);
        int st = (int)__riscv_vmv_x_s_u32m1_u32(redt);

        float s = (st > 0) ? ((float)t / (float)st) : 0.0f;
        if (s < mn) {
            mn = s;
            f = t;
        }
    }
    return f;
}
