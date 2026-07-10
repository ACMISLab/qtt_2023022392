/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0401
 * Dataset record id: teacher::codenet_086a309aadd65c20_variant_a::grounded_direct_v1
 * sample_id: codenet_086a309aadd65c20_variant_a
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
long long relabel_and_prune(int n, int *mask, const int *values, int stride)
{
    long long acc = 0;
    int label = 1;

    if (n <= 2 || mask == 0 || values == 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 2; i < n; ++i) {
        if (mask[i] != 0) {
            mask[i] = label++;
            for (int j = i + i; j < n; j += i) {
                if (mask[j] != 0 && values[j] <= values[i]) {
                    mask[j] = 0;
                }
            }
        }
    }

    for (int k = 0; k < n; k += stride) {
        if (mask[k] > 0) {
            acc += (long long)mask[k] * (long long)*(values + k);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long relabel_and_prune(int n, int *mask, const int *values, int stride)
{
    long long acc = 0;
    int label = 1;

    if (n <= 2 || mask == 0 || values == 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 2; i < n; ++i) {
        if (mask[i] != 0) {
            mask[i] = label++;
            for (int j = i + i; j < n; j += i) {
                if (mask[j] != 0 && values[j] <= values[i]) {
                    mask[j] = 0;
                }
            }
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int k = 0; k < n; ) {
        int remaining = ((n - 1 - k) / stride) + 1;
        if (remaining <= 0) {
            break;
        }
        if (remaining == 1) {
            if (mask[k] > 0) {
                acc += (long long)mask[k] * (long long)values[k];
            }
            break;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        if (vl < 2) {
            if (mask[k] > 0) {
                acc += (long long)mask[k] * (long long)values[k];
            }
            k += stride;
            continue;
        }

        vint32m1_t vmask = __riscv_vlse32_v_i32m1((const int32_t *)(mask + k), byte_stride, vl);
        vint32m1_t vvals = __riscv_vlse32_v_i32m1((const int32_t *)(values + k), byte_stride, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vmask, 0, vl);

        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vmask, vvals, vl);
        vprod = __riscv_vmerge_vvm_i64m2(__riscv_vmv_v_x_i64m2(0, vl), vprod, mpos, vl);

        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vprod, __riscv_vmv_v_x_i64m1(0, vl), vl);
        int64_t partial = 0;
        __riscv_vse64_v_i64m1(&partial, vsum, 1);
        acc += (long long)partial;

        k += (int)vl * stride;
    }

    return acc;
}
