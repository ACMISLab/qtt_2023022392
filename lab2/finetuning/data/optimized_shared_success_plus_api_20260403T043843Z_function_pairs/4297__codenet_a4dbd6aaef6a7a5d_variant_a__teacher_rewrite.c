/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4297
 * Dataset record id: teacher::codenet_a4dbd6aaef6a7a5d_variant_a::grounded_direct_v1
 * sample_id: codenet_a4dbd6aaef6a7a5d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
int factor_bins_stride_reduce(unsigned long long n, int *bins, int bins_len, int stride) {
    if (bins == 0 || bins_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int score = 0;
    unsigned long long prime = 2ull;

    while ((n % 2ull) == 0ull) {
        int idx = (int)(((prime % (unsigned long long)bins_len) * (unsigned long long)stride) % (unsigned long long)bins_len);
        int *slot = bins + idx;
        if (*slot >= 0) {
            *slot += 1;
        } else {
            *slot -= 1;
        }
        score += *slot;
        n /= 2ull;
    }

    prime = 3ull;
    while (prime <= n / prime) {
        while ((n % prime) == 0ull) {
            int idx = (int)(((prime % (unsigned long long)bins_len) * (unsigned long long)stride) % (unsigned long long)bins_len);
            int *slot = bins + idx;
            if ((*slot & 1) == 0) {
                *slot += 2;
            } else {
                *slot -= 1;
            }
            score += *slot;
            n /= prime;
        }
        prime += 2ull;
    }

    if (n > 1ull) {
        int idx = (int)(((n % (unsigned long long)bins_len) * (unsigned long long)stride) % (unsigned long long)bins_len);
        int *slot = bins + idx;
        if (*slot < 8) {
            *slot += 1;
        } else {
            *slot -= 2;
        }
        score += *slot;
    }

    int i = 0;
    while (i < bins_len) {
        int idx = (int)(((unsigned long long)i * (unsigned long long)stride) % (unsigned long long)bins_len);
        int v = *(bins + idx);
        if (v > 0) {
            score += v;
        } else if (v < 0) {
            score -= v;
        }
        i++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int factor_bins_stride_reduce(unsigned long long n, int *bins, int bins_len, int stride) {
    if (bins == 0 || bins_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int score = 0;
    unsigned long long prime = 2ull;

    while ((n % 2ull) == 0ull) {
        int idx = (int)(((prime % (unsigned long long)bins_len) * (unsigned long long)stride) %
                        (unsigned long long)bins_len);
        int *slot = bins + idx;
        if (*slot >= 0) {
            *slot += 1;
        } else {
            *slot -= 1;
        }
        score += *slot;
        n /= 2ull;
    }

    prime = 3ull;
    while (prime <= n / prime) {
        while ((n % prime) == 0ull) {
            int idx = (int)(((prime % (unsigned long long)bins_len) * (unsigned long long)stride) %
                            (unsigned long long)bins_len);
            int *slot = bins + idx;
            if ((*slot & 1) == 0) {
                *slot += 2;
            } else {
                *slot -= 1;
            }
            score += *slot;
            n /= prime;
        }
        prime += 2ull;
    }

    if (n > 1ull) {
        int idx = (int)(((n % (unsigned long long)bins_len) * (unsigned long long)stride) %
                        (unsigned long long)bins_len);
        int *slot = bins + idx;
        if (*slot < 8) {
            *slot += 1;
        } else {
            *slot -= 2;
        }
        score += *slot;
    }

    if (stride == 1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)bins_len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        while (i < bins_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(bins_len - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(bins + i), vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vneg = __riscv_vrsub_vx_i32m1(v, 0, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);
            i += (int)vl;
        }
        vint32m1_t vred =
            __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        score += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    } else {
        int i = 0;
        while (i < bins_len) {
            int idx = (int)(((unsigned long long)i * (unsigned long long)stride) %
                            (unsigned long long)bins_len);
            int v = *(bins + idx);
            if (v > 0) {
                score += v;
            } else if (v < 0) {
                score -= v;
            }
            i++;
        }
    }

    return score;
}
