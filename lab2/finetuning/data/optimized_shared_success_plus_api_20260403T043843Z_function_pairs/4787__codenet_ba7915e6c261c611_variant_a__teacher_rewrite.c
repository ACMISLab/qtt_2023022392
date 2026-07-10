/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4787
 * Dataset record id: teacher::codenet_ba7915e6c261c611_variant_a::grounded_direct_v1
 * sample_id: codenet_ba7915e6c261c611_variant_a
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
int build_strided_gain_map(const int *x, int n, int *gain, long long *total_gain) {
    if (!x || !gain || !total_gain || n <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        gain[i] = 0;
    }

    long long sum = 0;
    int touched = 0;

    for (int i = 2; (long long)i * i < n; ++i) {
        int pivot = x[i];
        int prev = x[i - 1];
        if (pivot <= prev) {
            continue;
        }

        for (int j = i * i; j < n; j += i) {
            int inc = x[j] - prev;
            if (inc > 0) {
                if (gain[j] == 0) {
                    ++touched;
                }
                gain[j] += inc;
                sum += (long long)inc;
            } else if (gain[j] > 0) {
                gain[j] -= 1;
                sum -= 1;
            }
        }
    }

    long long stride_bonus = 0;
    for (int k = 1; k < n; k += 2) {
        if (gain[k] > 0) {
            stride_bonus += (long long)gain[k] * (k + 1);
        }
    }

    *total_gain = sum + stride_bonus;
    return touched;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_gain_map(const int *x, int n, int *gain, long long *total_gain)
{
    if (!x || !gain || !total_gain || n <= 0) {
        return -1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(gain + i, vz, vl);
        i += (int)vl;
    }

    long long sum = 0;
    int touched = 0;

    for (int i = 2; (long long)i * i < n; ++i) {
        int pivot = x[i];
        int prev = x[i - 1];
        if (pivot <= prev) {
            continue;
        }

        for (int j = i * i; j < n; j += i) {
            int inc = x[j] - prev;
            if (inc > 0) {
                if (gain[j] == 0) {
                    ++touched;
                }
                gain[j] += inc;
                sum += (long long)inc;
            } else if (gain[j] > 0) {
                gain[j] -= 1;
                sum -= 1;
            }
        }
    }

    long long stride_bonus = 0;
    int count = n / 2;
    if (count > 0) {
        long byte_stride = (long)(2 * (int)sizeof(int));
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)count);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int k = 1; k < n;) {
            int remaining = (n - k + 1) / 2;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vg = __riscv_vlse32_v_i32m1(gain + k, byte_stride, vl);
            vg = __riscv_vmax_vx_i32m1(vg, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vid = __riscv_vmul_vx_u32m1(vid, 2u, vl);
            vid = __riscv_vadd_vx_u32m1(vid, (unsigned)(k + 1), vl);
            vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vid);

            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vg, vidx, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

            k += (int)vl * 2;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        stride_bonus = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    *total_gain = sum + stride_bonus;
    return touched;
}
