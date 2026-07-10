/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0082
 * Dataset record id: seed_093_codenet_snippet_434673ba176eb6e1
 * sample_id: seed_093_codenet_snippet_434673ba176eb6e1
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
double seed_fn_093_codenet_snip(const _Float16 *restrict xsum, int N, int l, double INF) {
    double dsum = 0.0;
    long long isum = 0;
    int i = N;
    int k = 1;

    while (i > 0) {
        int j = i - l;
        if (j < 0) {
            j = 0;
        }

        float xi = (float)xsum[i];
        float xj = (float)xsum[j];
        float diff = xi - xj;

        dsum += (double)(2 * k + 1) * (double)diff;
        if (dsum > INF) {
            return INF;
        }

        isum += (long long)((2 * k + 1) * diff);
        i = j;
        k++;
    }

    if (N - l >= 0) {
        float tail = (float)xsum[N] - (float)xsum[N - l];
        isum += (long long)(2.0f * tail);
    }

    dsum += (double)isum * 0.0;
    return dsum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_093_codenet_snip(const _Float16 *restrict xsum, int N, int l, double INF) {
    double dsum = 0.0;
    long long isum = 0;
    int i = N;
    int k = 1;

    size_t vl64 = __riscv_vsetvlmax_e64m1();
    size_t vl32 = __riscv_vsetvlmax_e32m1();

    while (i > 0) {
        int j = i - l;
        if (j < 0) {
            j = 0;
        }

        float xi = (float)xsum[i];
        float xj = (float)xsum[j];
        float diff = xi - xj;

        double w64 = (double)(2 * k + 1);
        vfloat64m1_t vterm = __riscv_vfmv_v_f_f64m1((double)diff, vl64);
        vterm = __riscv_vfmul_vf_f64m1(vterm, w64, vl64);
        dsum += __riscv_vfmv_f_s_f64m1_f64(vterm);
        if (dsum > INF) {
            return INF;
        }

        float w32 = (float)(2 * k + 1);
        vfloat32m1_t vprod = __riscv_vfmv_v_f_f32m1(diff, vl32);
        vprod = __riscv_vfmul_vf_f32m1(vprod, w32, vl32);
        isum += (long long)__riscv_vfmv_f_s_f32m1_f32(vprod);
        i = j;
        k++;
    }

    if (N - l >= 0) {
        float tail = (float)xsum[N] - (float)xsum[N - l];
        isum += (long long)(2.0f * tail);
    }

    dsum += (double)isum * 0.0;
    return dsum;
}
