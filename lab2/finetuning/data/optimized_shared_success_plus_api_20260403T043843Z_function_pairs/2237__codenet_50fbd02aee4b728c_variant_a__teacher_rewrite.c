/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2237
 * Dataset record id: teacher::codenet_50fbd02aee4b728c_variant_a::grounded_direct_v1
 * sample_id: codenet_50fbd02aee4b728c_variant_a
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
int stride_conditional_compact(const int *src, int n, int step, int delta, unsigned char *mark, long long *sum_out, int *compacted) {
    if (n <= 0 || step <= 0 || src == 0 || mark == 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mark[i] = 1;
    }

    for (int i = 2; i < n; ++i) {
        if (!mark[i]) {
            continue;
        }
        int pivot = *(src + i * step);
        for (int j = i + i; j < n; j += i) {
            int v = *(src + j * step);
            if (v < pivot - delta || v > pivot + delta) {
                mark[j] = 0;
            }
        }
    }

    long long acc = 0;
    int out_count = 0;
    for (int i = 1; i < n; ++i) {
        if (!mark[i]) {
            continue;
        }

        int cur = *(src + i * step);
        int prev = *(src + (i - 1) * step);

        if (cur >= prev) {
            acc += (long long)(cur - prev);
        } else {
            acc -= (long long)(prev - cur);
        }

        if (compacted) {
            compacted[out_count] = cur;
        }
        ++out_count;
    }

    if (sum_out) {
        *sum_out = acc;
    }
    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_compact(const int *src, int n, int step, int delta, unsigned char *mark, long long *sum_out, int *compacted)
{
    if (n <= 0 || step <= 0 || src == 0 || mark == 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    {
        int idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - idx));
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(mark + idx), vone, vl);
            idx += (int)vl;
        }
    }

    for (int i = 2; i < n; ++i) {
        if (!mark[i]) {
            continue;
        }

        int pivot = *(src + (ptrdiff_t)i * step);
        int low = pivot - delta;
        int high = pivot + delta;
        int j = i + i;
        ptrdiff_t src_stride_bytes = (ptrdiff_t)i * (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

        while (j < n) {
            int remaining = (n - j + i - 1) / i;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const int32_t *base = (const int32_t *)(src + (ptrdiff_t)j * step);
            vint32m1_t vv = __riscv_vlse32_v_i32m1(base, src_stride_bytes, vl);

            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vv, (int32_t)low, vl);
            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vv, (int32_t)high, vl);
            vbool32_t mbad = __riscv_vmor_mm_b32(mlt, mgt, vl);

            vuint8mf4_t vzero8 = __riscv_vmv_v_x_u8mf4(0, vl);
            __riscv_vsse8_v_u8mf4_m(mbad, (uint8_t *)(mark + j), (ptrdiff_t)i, vzero8, vl);

            j += (int)vl * i;
        }
    }

    long long acc = 0;
    int out_count = 0;
    for (int i = 1; i < n; ++i) {
        if (!mark[i]) {
            continue;
        }

        int cur = *(src + (ptrdiff_t)i * step);
        int prev = *(src + (ptrdiff_t)(i - 1) * step);

        if (cur >= prev) {
            acc += (long long)(cur - prev);
        } else {
            acc -= (long long)(prev - cur);
        }

        if (compacted) {
            compacted[out_count] = cur;
        }
        ++out_count;
    }

    if (sum_out) {
        *sum_out = acc;
    }
    return out_count;
}
