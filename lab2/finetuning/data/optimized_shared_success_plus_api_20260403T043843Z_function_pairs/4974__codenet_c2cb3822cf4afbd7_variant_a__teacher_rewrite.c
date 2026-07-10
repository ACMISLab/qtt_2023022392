/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4974
 * Dataset record id: teacher::codenet_c2cb3822cf4afbd7_variant_a::grounded_direct_v1
 * sample_id: codenet_c2cb3822cf4afbd7_variant_a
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
float flatten_row_eliminate_reduce(float *arr, int n, int row_width, int pivot_row)
{
    if (arr == 0 || n <= 0 || row_width <= 0 || pivot_row < 0) {
        return 0.0f;
    }

    int pivot_start = pivot_row * row_width;
    if (pivot_start >= n) {
        return 0.0f;
    }

    float pivot = arr[pivot_start];
    if (pivot > -1e-12f && pivot < 1e-12f) {
        return 0.0f;
    }

    for (int row = pivot_start + row_width; row < n; row += row_width) {
        float factor = -arr[row] / pivot;
        for (int col = 0; col < row_width; ++col) {
            int p = pivot_start + col;
            int q = row + col;
            if (p >= n || q >= n) {
                break;
            }

            float updated = arr[q] + arr[p] * factor;
            if (col > 0 && updated > arr[q - 1]) {
                updated = 0.5f * (updated + arr[q - 1]);
            }
            arr[q] = updated;
        }
    }

    float sum = 0.0f;
    for (int idx = pivot_start; idx < n; idx += 2) {
        float v = arr[idx];
        sum += (v >= 0.0f) ? v : (-0.25f * v);
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float flatten_row_eliminate_reduce(float *arr, int n, int row_width, int pivot_row)
{
    if (arr == 0 || n <= 0 || row_width <= 0 || pivot_row < 0) {
        return 0.0f;
    }

    int pivot_start = pivot_row * row_width;
    if (pivot_start >= n) {
        return 0.0f;
    }

    float pivot = arr[pivot_start];
    if (pivot > -1e-12f && pivot < 1e-12f) {
        return 0.0f;
    }

    for (int row = pivot_start + row_width; row < n; row += row_width) {
        float factor = -arr[row] / pivot;

        int max_cols = row_width;
        int limit_p = n - pivot_start;
        if (limit_p < max_cols) {
            max_cols = limit_p;
        }
        int limit_q = n - row;
        if (limit_q < max_cols) {
            max_cols = limit_q;
        }
        if (max_cols <= 0) {
            continue;
        }

        int col = 0;
        while (col < max_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_cols - col));
            vfloat32m1_t vp = __riscv_vle32_v_f32m1(arr + pivot_start + col, vl);
            vfloat32m1_t vq = __riscv_vle32_v_f32m1(arr + row + col, vl);
            vfloat32m1_t vu = __riscv_vfmacc_vf_f32m1(vq, factor, vp, vl);
            __riscv_vse32_v_f32m1(arr + row + col, vu, vl);
            col += (int)vl;
        }

        for (int c = 1; c < max_cols; ++c) {
            int q = row + c;
            float updated = arr[q];
            if (updated > arr[q - 1]) {
                updated = 0.5f * (updated + arr[q - 1]);
            }
            arr[q] = updated;
        }
    }

    float sum = 0.0f;
    {
        int remaining = n - pivot_start;
        size_t count = 0;
        if (remaining > 0) {
            count = ((size_t)remaining + 1u) / 2u;
        }

        if (count != 0) {
            ptrdiff_t stride_bytes = (ptrdiff_t)(2u * sizeof(float));
            size_t vlmax = __riscv_vsetvl_e32m1(count);

            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

            size_t off = 0;
            while (off < count) {
                size_t chunk = count - off;
                if (chunk > vlmax) {
                    chunk = vlmax;
                }

                vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);
                const float *base = arr + pivot_start + (ptrdiff_t)(2u * off);
                vfloat32m1_t v = __riscv_vlse32_v_f32m1_m(mactive, base, stride_bytes, vlmax);
                v = __riscv_vmerge_vvm_f32m1(vzero, v, mactive, vlmax);

                vbool32_t mneg = __riscv_vmflt_vf_f32m1_b32(v, 0.0f, vlmax);
                vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(v, -0.25f, vlmax);
                vfloat32m1_t vterm = __riscv_vmerge_vvm_f32m1(v, vscaled, mneg, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vterm, vlmax);

                off += chunk;
            }

            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vinit, vlmax);
            sum = __riscv_vfmv_f_s_f32m1_f32(vred);
        }
    }

    return sum;
}
