/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3075
 * Dataset record id: teacher::codenet_735cba9449168a73_variant_a::grounded_direct_v1
 * sample_id: codenet_735cba9449168a73_variant_a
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
int choose_stride_divisor(const int *x, int n, int stride, int min_hits, int *reduced_sum)
{
    if (reduced_sum) {
        *reduced_sum = 0;
    }
    if (!x || n <= 0) {
        return 1;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (min_hits <= 0) {
        min_hits = 1;
    }

    int max_abs = 0;
    for (int i = 0; i < n; i += stride) {
        long long v = x[i];
        if (v < 0) {
            v = -v;
        }
        if (v > max_abs) {
            max_abs = (v > 2147483647LL) ? 2147483647 : (int)v;
        }
    }
    if (max_abs < 2) {
        return 1;
    }

    int best_divisor = 1;
    int best_hits = 0;
    long long best_sum = 0;
    long long best_abs_sum = -1;

    for (int d = 2; d <= max_abs; ++d) {
        int hits = 0;
        long long sum = 0;

        for (int i = 0; i < n; i += stride) {
            int v = x[i];
            long long av = v;
            if (av < 0) {
                av = -av;
            }
            if (av != 0 && av % d == 0) {
                ++hits;
                sum += v / d;
            }
        }

        if (hits >= min_hits) {
            long long abs_sum = (sum < 0) ? -sum : sum;
            if (hits > best_hits ||
                (hits == best_hits && abs_sum > best_abs_sum) ||
                (hits == best_hits && abs_sum == best_abs_sum && d > best_divisor)) {
                best_hits = hits;
                best_divisor = d;
                best_abs_sum = abs_sum;
                best_sum = sum;
            }
        }
    }

    if (reduced_sum) {
        if (best_sum > 2147483647LL) {
            *reduced_sum = 2147483647;
        } else if (best_sum < -2147483647LL - 1LL) {
            *reduced_sum = -2147483647 - 1;
        } else {
            *reduced_sum = (int)best_sum;
        }
    }

    return best_divisor;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_stride_divisor(const int *x, int n, int stride, int min_hits, int *reduced_sum)
{
    if (reduced_sum) {
        *reduced_sum = 0;
    }
    if (!x || n <= 0) {
        return 1;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (min_hits <= 0) {
        min_hits = 1;
    }

    int count = (n + stride - 1) / stride;
    if (min_hits > count) {
        return 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int max_abs = 0;
    for (int i = 0; i < n; i += stride) {
        long long v = x[i];
        if (v < 0) {
            v = -v;
        }
        if (v > max_abs) {
            max_abs = (v > 2147483647LL) ? 2147483647 : (int)v;
        }
    }

    if (max_abs < 2) {
        return 1;
    }

    int best_divisor = 1;
    int best_hits = 0;
    long long best_sum = 0;
    long long best_abs_sum = -1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero32_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vzero64_max = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int d = 2; d <= max_abs; ++d) {
        vint32m1_t vacc_hits = vzero32_max;
        vint64m2_t vacc_sum = vzero64_max;

        for (int idx = 0; idx < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
            const int32_t *base = (const int32_t *)x + (ptrdiff_t)idx * (ptrdiff_t)stride;

            vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vl);

            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(vabs, 0, vl);
            vint32m1_t vabs_nz = __riscv_vmerge_vxm_i32m1(vabs, 1, mz, vl);

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vabs_nz, d, vl);
            vbool32_t mhit = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero32, 1, mhit, vl);
            vacc_hits = __riscv_vadd_vv_i32m1(vacc_hits, vhit, vl);

            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vx, d, vl);
            vint32m1_t vdiv_m = __riscv_vmerge_vvm_i32m1(vzero32, vdiv, mhit, vl);
            vint64m2_t vdiv_w = __riscv_vwadd_vx_i64m2(vdiv_m, 0, vl);
            vacc_sum = __riscv_vadd_vv_i64m2(vacc_sum, vdiv_w, vl);

            idx += (int)vl;
        }

        vint32m1_t vhits_red = __riscv_vredsum_vs_i32m1_i32m1(vacc_hits, vzero32_max, vlmax);
        int32_t hits32 = 0;
        __riscv_vse32_v_i32m1(&hits32, vhits_red, 1);
        int hits = (int)hits32;

        if (hits >= min_hits) {
            vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vacc_sum, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
            int64_t sum64 = 0;
            __riscv_vse64_v_i64m1(&sum64, vsum_red, 1);
            long long sum = (long long)sum64;

            long long abs_sum = (sum < 0) ? -sum : sum;
            if (hits > best_hits ||
                (hits == best_hits && abs_sum > best_abs_sum) ||
                (hits == best_hits && abs_sum == best_abs_sum && d > best_divisor)) {
                best_hits = hits;
                best_divisor = d;
                best_abs_sum = abs_sum;
                best_sum = sum;
            }
        }
    }

    if (reduced_sum) {
        if (best_sum > 2147483647LL) {
            *reduced_sum = 2147483647;
        } else if (best_sum < -2147483647LL - 1LL) {
            *reduced_sum = -2147483647 - 1;
        } else {
            *reduced_sum = (int)best_sum;
        }
    }

    return best_divisor;
}
