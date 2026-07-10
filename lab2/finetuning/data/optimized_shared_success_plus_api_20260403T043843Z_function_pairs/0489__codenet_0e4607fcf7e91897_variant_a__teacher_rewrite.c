/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0489
 * Dataset record id: teacher::codenet_0e4607fcf7e91897_variant_a::grounded_direct_v1
 * sample_id: codenet_0e4607fcf7e91897_variant_a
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
int stabilize_stride_segments(int *arr, int n, int stride, int rounds, long long *total_variation)
{
    int r, i;
    long long tv = 0;

    if (arr == 0 || total_variation == 0 || n <= 1 || stride <= 0 || rounds <= 0) {
        return -1;
    }

    for (r = 0; r < rounds; ++r) {
        int changed = 0;

        for (i = 0; i + stride < n; ++i) {
            int *left = arr + i;
            int *right = arr + i + stride;

            if (*left > *right) {
                int gap = *left - *right;
                int move = gap / 2;
                *left -= move;
                *right += gap - move;
                changed++;
            } else if (((i + r) % 3) == 0) {
                *right -= (*right - *left) / 4;
            }
        }

        for (i = (r & 1); i < n; i += 2) {
            int v = arr[i];
            tv += (v >= 0) ? (long long)v : -(long long)v;
        }

        if (changed == 0) {
            break;
        }
    }

    *total_variation = tv;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_stride_segments(int *arr, int n, int stride, int rounds, long long *total_variation)
{
    long long tv = 0;

    if (arr == 0 || total_variation == 0 || n <= 1 || stride <= 0 || rounds <= 0) {
        return -1;
    }

    for (int r = 0; r < rounds; ++r) {
        int changed = 0;

        for (int i = 0; i + stride < n; ++i) {
            int *left = arr + i;
            int *right = arr + i + stride;

            if (*left > *right) {
                int gap = *left - *right;
                int move = gap / 2;
                *left -= move;
                *right += gap - move;
                changed++;
            } else if (((i + r) % 3) == 0) {
                *right -= (*right - *left) / 4;
            }
        }

        {
            int start = (r & 1);
            if (start < n) {
                int count = (n - start + 1) / 2;
                int pos = 0;
                ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

                while (pos < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
                    const int *base = arr + start + (pos << 1);

                    vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);

                    vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
                    vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
                    vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(v64, vneg, neg, vl);

                    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);
                    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vabs, vacc, vl);

                    int64_t part;
                    __riscv_vse64_v_i64m1(&part, vsum, 1);
                    tv += (long long)part;

                    pos += (int)vl;
                }
            }
        }

        if (changed == 0) {
            break;
        }
    }

    *total_variation = tv;
    return 0;
}
