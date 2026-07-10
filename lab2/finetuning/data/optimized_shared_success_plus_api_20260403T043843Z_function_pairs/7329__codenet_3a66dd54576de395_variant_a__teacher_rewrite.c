/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7329
 * Dataset record id: teacher::codenet_3a66dd54576de395_variant_a::whitelist_strict_v1
 * sample_id: codenet_3a66dd54576de395_variant_a
 * split: test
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
int update_stride_flags(const int *data, int n, int stride, int tolerance, int *flags, int *counts) {
    if (!data || !flags || !counts || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        flags[i] = (*(data + i) >= 0) ? 1 : 0;
        counts[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        if (flags[i]) {
            int peak = data[i];
            for (int j = i + stride; j < n; j += stride) {
                int v = data[j];
                if (peak - v > tolerance) {
                    flags[j] = 0;
                } else if (v > peak) {
                    peak = v;
                }
            }
        }
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        if (flags[i]) {
            running += 1;
        }
        counts[i] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_stride_flags(const int *data, int n, int stride, int tolerance, int *flags, int *counts)
{
    if (!data || !flags || !counts || n <= 0 || stride <= 0) {
        return 0;
    }

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vdata = __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
            vbool32_t ge0 = __riscv_vmsgt_vx_i32m1_b32(vdata, -1, vl);
            vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzeros, 1, ge0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflags, vl);
            __riscv_vse32_v_i32m1((int32_t *)(counts + i), vzeros, vl);
            i += (int)vl;
        }
    }

    for (int i = 0; i < n; i += stride) {
        if (flags[i]) {
            int peak = data[i];
            for (int j = i + stride; j < n; j += stride) {
                int v = data[j];
                if (peak - v > tolerance) {
                    flags[j] = 0;
                } else if (v > peak) {
                    peak = v;
                }
            }
        }
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        if (flags[i]) {
            running += 1;
        }
        counts[i] = running;
    }

    return running;
}
