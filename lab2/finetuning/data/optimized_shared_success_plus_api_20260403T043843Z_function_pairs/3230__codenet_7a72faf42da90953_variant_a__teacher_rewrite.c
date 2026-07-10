/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3230
 * Dataset record id: teacher::codenet_7a72faf42da90953_variant_a::grounded_direct_v1
 * sample_id: codenet_7a72faf42da90953_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int next_greater_stride_reduce(const int *arr, int n, int stride, int *next_val, long long *delta_sum)
{
    int found = 0;
    long long sum = 0;

    if (arr == 0 || next_val == 0 || n <= 0) {
        if (delta_sum != 0) {
            *delta_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        int base = arr[i];
        next_val[i] = -1;

        for (int j = i + stride; j < n; j += stride) {
            int candidate = *(arr + j);
            if (candidate > base) {
                next_val[i] = candidate;
                sum += (long long)(candidate - base);
                ++found;
                break;
            }
        }
    }

    if (delta_sum != 0) {
        *delta_sum = sum;
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int next_greater_stride_reduce(const int *arr, int n, int stride, int *next_val, long long *delta_sum)
{
    int found = 0;

    if (arr == 0 || next_val == 0 || n <= 0) {
        if (delta_sum != 0) {
            *delta_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    long byte_stride = (long)stride * (long)sizeof(int);
    int do_sum = (delta_sum != 0);
    unsigned long vl64 = 1;
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vbuf = __riscv_vmv_v_x_i64m1(0, 1);
    int buf_count = 0;

    if (do_sum) {
        vl64 = __riscv_vsetvl_e64m1((unsigned long)-1);
        vsum = __riscv_vmv_v_x_i64m1(0, vl64);
        vbuf = __riscv_vmv_v_x_i64m1(0, vl64);
    }

    for (int i = 0; i < n; ++i) {
        int base = arr[i];
        next_val[i] = -1;

        for (int j = i + stride; j < n; ) {
            int remain = (n - j + stride - 1) / stride;
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)remain);

            vint32m1_t vc = __riscv_vlse32_v_i32m1(arr + j, byte_stride, vl);
            vbool32_t gt_mask = __riscv_vmsgt_vx_i32m1_b32(vc, base, vl);
            long first = __riscv_vfirst_m_b32(gt_mask, vl);

            if (first >= 0) {
                vint32m1_t vhit = __riscv_vslidedown_vx_i32m1(vc, (unsigned long)first, vl);
                int candidate;
                __riscv_vse32_v_i32m1((int32_t *)&candidate, vhit, 1);
                next_val[i] = candidate;
                ++found;

                if (do_sum) {
                    long long delta = (long long)candidate - (long long)base;
                    vbuf = __riscv_vslide1up_vx_i64m1(vbuf, (long)delta, vl64);
                    buf_count += 1;
                    if (buf_count == (int)vl64) {
                        vsum = __riscv_vadd_vv_i64m1(vsum, vbuf, vl64);
                        vbuf = __riscv_vmv_v_x_i64m1(0, vl64);
                        buf_count = 0;
                    }
                }
                break;
            }

            j += (int)vl * stride;
        }
    }

    if (do_sum) {
        if (buf_count != 0) {
            vsum = __riscv_vadd_vv_i64m1(vsum, vbuf, vl64);
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vl64);
        long long sum;
        __riscv_vse64_v_i64m1((int64_t *)&sum, vred, 1);
        *delta_sum = sum;
    }

    return found;
}
