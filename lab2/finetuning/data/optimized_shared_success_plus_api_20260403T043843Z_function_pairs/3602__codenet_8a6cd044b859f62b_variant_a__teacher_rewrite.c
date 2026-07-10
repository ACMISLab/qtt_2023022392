/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3602
 * Dataset record id: teacher::codenet_8a6cd044b859f62b_variant_a::grounded_direct_v1
 * sample_id: codenet_8a6cd044b859f62b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int suppress_harmonic_peaks(const int *anchor, int n, int *signal, int threshold, long long *penalty_sum)
{
    int i, j;
    int updates = 0;
    long long reduced = 0;

    if (penalty_sum) {
        *penalty_sum = 0;
    }
    if (n <= 1 || anchor == 0 || signal == 0) {
        return 0;
    }

    for (i = 1; i < n; ++i) {
        if (anchor[i] <= threshold) {
            continue;
        }

        int cut = anchor[i] - threshold;
        for (j = i + i; j < n; j += i) {
            int before = signal[j];
            if (before > cut) {
                signal[j] = before - cut;
            } else {
                signal[j] = 0;
            }
            reduced += (long long)(before - signal[j]);
            ++updates;
        }
    }

    if (penalty_sum) {
        *penalty_sum = reduced;
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int suppress_harmonic_peaks(const int *anchor, int n, int *signal, int threshold, long long *penalty_sum)
{
    int updates = 0;
    long long reduced = 0;

    if (penalty_sum) {
        *penalty_sum = 0;
    }
    if (n <= 1 || anchor == 0 || signal == 0) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        int ai = anchor[i];
        if (ai <= threshold) {
            continue;
        }

        int start = i + i;
        if (start >= n) {
            continue;
        }

        int cut = ai - threshold;
        int last_k = (n - 1) / i;
        int count = last_k - 1;
        if (count <= 0) {
            continue;
        }

        updates += count;

        long stride_bytes = (long)i * (long)sizeof(int32_t);
        int32_t *ptr = (int32_t *)(signal + start);
        size_t len = (size_t)count;

        size_t vlmax = __riscv_vsetvl_e32m1(len);
        size_t full = (len / vlmax) * vlmax;
        size_t rem = len - full;

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        size_t done = 0;
        while (done < full) {
            vint32m1_t vbefore = __riscv_vlse32_v_i32m1((const int32_t *)ptr, stride_bytes, vlmax);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vbefore, cut, vlmax);
            vint32m1_t vafter = __riscv_vsub_vx_i32m1(vbefore, cut, vlmax);
            vafter = __riscv_vmerge_vvm_i32m1(vafter, vzero32, m, vlmax);
            __riscv_vsse32_v_i32m1(ptr, stride_bytes, vafter, vlmax);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vbefore, vafter, vlmax);
            vint64m2_t vdiff64 = __riscv_vwadd_vx_i64m2(vdiff, 0, vlmax);
            vacc = __riscv_vadd_vv_i64m2(vacc, vdiff64, vlmax);

            ptr += (long)vlmax * (long)i;
            done += vlmax;
        }

        vint64m1_t init64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, init64, vlmax);
        reduced += (long long)__riscv_vmv_x_s_i64m1_i64(red);

        if (rem) {
            size_t vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint64m2_t z64 = __riscv_vmv_v_x_i64m2(0, vl);

            vint32m1_t vbefore = __riscv_vlse32_v_i32m1((const int32_t *)ptr, stride_bytes, vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vbefore, cut, vl);
            vint32m1_t vafter = __riscv_vsub_vx_i32m1(vbefore, cut, vl);
            vafter = __riscv_vmerge_vvm_i32m1(vafter, z32, m, vl);
            __riscv_vsse32_v_i32m1(ptr, stride_bytes, vafter, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vbefore, vafter, vl);
            vint64m2_t vdiff64 = __riscv_vwadd_vx_i64m2(vdiff, 0, vl);
            z64 = __riscv_vadd_vv_i64m2(z64, vdiff64, vl);

            vint64m1_t init = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(z64, init, vl);
            reduced += (long long)__riscv_vmv_x_s_i64m1_i64(red);
        }
    }

    if (penalty_sum) {
        *penalty_sum = reduced;
    }
    return updates;
}
