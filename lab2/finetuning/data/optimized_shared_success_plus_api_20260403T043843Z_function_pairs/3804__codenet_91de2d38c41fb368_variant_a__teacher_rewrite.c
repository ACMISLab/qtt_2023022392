/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3804
 * Dataset record id: teacher::codenet_91de2d38c41fb368_variant_a::grounded_direct_v1
 * sample_id: codenet_91de2d38c41fb368_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
double geometric_stride_filter(const double *src, double *dst, int n, int stride, double alpha)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    double growth = 1.0;
    int rounds = n - 1;
    if (rounds > 20) {
        rounds = 20;
    }
    for (int i = 0; i < rounds; ++i) {
        growth *= 1.4;
    }

    int gate = (int)growth + 1;
    double acc = 0.0;
    int hit = 0;

    for (int i = 0; i < n; ++i) {
        dst[i] = 0.0;
    }

    for (int i = 0; i < n; i += stride) {
        double v = src[i];
        double shifted = v - alpha * (double)(i % gate);
        if (shifted > 0.0) {
            dst[i] = shifted;
            acc += shifted;
            hit++;
        } else {
            dst[i] = v * 0.25;
            acc += dst[i];
        }
    }

    for (int i = 1; i < n; ++i) {
        dst[i] += 0.15 * dst[i - 1];
    }

    if (hit == 0) {
        return acc / (double)n;
    }
    return acc / (double)hit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double geometric_stride_filter(const double *src, double *dst, int n, int stride, double alpha)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    double growth = 1.0;
    int rounds = n - 1;
    if (rounds > 20) {
        rounds = 20;
    }
    for (int i = 0; i < rounds; ++i) {
        growth *= 1.4;
    }

    int gate = (int)growth + 1;
    double acc = 0.0;
    int hit = 0;

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(dst + i, vz, vl);
            i += (int)vl;
        }
    }

    bool overlap = false;
    {
        uintptr_t src_addr = (uintptr_t)src;
        uintptr_t dst_addr = (uintptr_t)dst;
        size_t bytes = (size_t)n * sizeof(double);
        overlap = (src_addr < (dst_addr + bytes)) && (dst_addr < (src_addr + bytes));
    }

    if (overlap && src != dst) {
        for (int i = 0; i < n; i += stride) {
            double v = src[i];
            double shifted = v - alpha * (double)(i % gate);
            if (shifted > 0.0) {
                dst[i] = shifted;
                acc += shifted;
                hit++;
            } else {
                dst[i] = v * 0.25;
                acc += dst[i];
            }
        }
    } else if (gate <= 1024) {
        double mod_table[1024];
        for (int r = 0; r < gate; ++r) {
            int m = (int)(((int64_t)r * (int64_t)stride) % (int64_t)gate);
            mod_table[r] = alpha * (double)m;
        }

        int count = (n - 1) / stride + 1;
        ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        vfloat64m1_t vacc_sum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vacc_hit = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int k = 0;
        int mod = 0;
        while (k < count) {
            int remain = count - k;
            int gate_rem = gate - mod;
            size_t avl = (size_t)remain;
            if (avl > (size_t)gate_rem) {
                avl = (size_t)gate_rem;
            }
            size_t vl = __riscv_vsetvl_e64m1(avl);

            const double *sp = src + (size_t)k * (size_t)stride;
            double *dp = dst + (size_t)k * (size_t)stride;

            vfloat64m1_t v = __riscv_vlse64_v_f64m1(sp, stride_bytes, vl);
            vfloat64m1_t vmod = __riscv_vle64_v_f64m1(mod_table + mod, vl);
            vfloat64m1_t shifted = __riscv_vfsub_vv_f64m1(v, vmod, vl);

            vbool64_t mpos = __riscv_vmfgt_vf_f64m1_b64(shifted, 0.0, vl);
            vfloat64m1_t elsev = __riscv_vfmul_vf_f64m1(v, 0.25, vl);

            __riscv_vsse64_v_f64m1(dp, stride_bytes, elsev, vl);
            __riscv_vsse64_v_f64m1_m(mpos, dp, stride_bytes, shifted, vl);

            vacc_sum = __riscv_vfadd_vv_f64m1(vacc_sum, elsev, vl);
            vfloat64m1_t diff = __riscv_vfsub_vv_f64m1(shifted, elsev, vl);
            vacc_sum = __riscv_vfadd_vv_f64m1_m(mpos, vacc_sum, diff, vl);

            vacc_hit = __riscv_vfadd_vf_f64m1_m(mpos, vacc_hit, 1.0, vl);

            k += (int)vl;
            mod += (int)vl;
            if (mod == gate) {
                mod = 0;
            }
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        vfloat64m1_t red_sum = __riscv_vfredusum_vs_f64m1_f64m1(vacc_sum, vzero, vlmax);
        acc = __riscv_vfmv_f_s_f64m1_f64(red_sum);

        vfloat64m1_t red_hit = __riscv_vfredusum_vs_f64m1_f64m1(vacc_hit, vzero, vlmax);
        double hit_d = __riscv_vfmv_f_s_f64m1_f64(red_hit);
        hit = (int)hit_d;
    } else {
        for (int i = 0; i < n; i += stride) {
            double v = src[i];
            double shifted = v - alpha * (double)(i % gate);
            if (shifted > 0.0) {
                dst[i] = shifted;
                acc += shifted;
                hit++;
            } else {
                dst[i] = v * 0.25;
                acc += dst[i];
            }
        }
    }

    for (int i = 1; i < n; ++i) {
        dst[i] += 0.15 * dst[i - 1];
    }

    if (hit == 0) {
        return acc / (double)n;
    }
    return acc / (double)hit;
}
