/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3275
 * Dataset record id: teacher::codenet_7c0d2fb84dd56170_variant_a::grounded_direct_v1
 * sample_id: codenet_7c0d2fb84dd56170_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int compact_strided_by_threshold(float *values, int *flags, int size, int stride, float threshold, float *removed_total) {
    int logical_size = size;
    float total = 0.0f;

    if (values == 0 || flags == 0 || stride <= 0 || size < 0) {
        if (removed_total != 0) {
            *removed_total = 0.0f;
        }
        return 0;
    }

    for (int i = logical_size - 1; i >= 0; --i) {
        int idx = i * stride;
        if (flags[i] == 0 || values[idx] < threshold) {
            int tail = logical_size - 1;
            int tail_idx = tail * stride;
            total += values[idx];
            values[idx] = values[tail_idx];
            flags[i] = flags[tail];
            --logical_size;
        }
    }

    if (removed_total != 0) {
        *removed_total = total;
    }
    return logical_size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_strided_by_threshold(float *values, int *flags, int size, int stride, float threshold, float *removed_total)
{
    int logical_size = size;
    float total = 0.0f;

    if (values == 0 || flags == 0 || stride <= 0 || size < 0) {
        if (removed_total != 0) {
            *removed_total = 0.0f;
        }
        return 0;
    }

    if (size > 0) {
        int *remove_mask = (int *)malloc((size_t)size * sizeof(int));
        if (remove_mask != 0) {
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

            int base = 0;
            while (base < size) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(size - base));

                vfloat32m1_t vvals =
                    __riscv_vlse32_v_f32m1(values + (ptrdiff_t)base * (ptrdiff_t)stride, byte_stride, vl);
                vint32m1_t vflags = __riscv_vle32_v_i32m1((const int32_t *)(flags + base), vl);

                vbool32_t m_flag0 = __riscv_vmseq_vx_i32m1_b32(vflags, 0, vl);
                vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vvals, threshold, vl);
                vbool32_t m_remove = __riscv_vmor_mm_b32(m_flag0, m_lt, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vmask = __riscv_vmerge_vxm_i32m1(vzero, 1, m_remove, vl);
                __riscv_vse32_v_i32m1((int32_t *)(remove_mask + base), vmask, vl);

                base += (int)vl;
            }

            for (int i = logical_size - 1; i >= 0; --i) {
                if (remove_mask[i]) {
                    int tail = logical_size - 1;
                    int idx = i * stride;
                    int tail_idx = tail * stride;
                    total += values[idx];
                    values[idx] = values[tail_idx];
                    flags[i] = flags[tail];
                    --logical_size;
                }
            }

            free(remove_mask);
        } else {
            for (int i = logical_size - 1; i >= 0; --i) {
                int idx = i * stride;
                if (flags[i] == 0 || values[idx] < threshold) {
                    int tail = logical_size - 1;
                    int tail_idx = tail * stride;
                    total += values[idx];
                    values[idx] = values[tail_idx];
                    flags[i] = flags[tail];
                    --logical_size;
                }
            }
        }
    }

    if (removed_total != 0) {
        *removed_total = total;
    }
    return logical_size;
}
