/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3958
 * Dataset record id: teacher::codenet_977f9fe6c5891a8c_variant_a::grounded_direct_v1
 * sample_id: codenet_977f9fe6c5891a8c_variant_a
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
int sieve_like_stride_reduce(const int *data, int n, int stride, int threshold, int *mark, int *selected, long long *score)
{
    if (!data || !mark || !selected || !score || n <= 0 || stride <= 0) {
        if (score) {
            *score = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mark[i] = 1;
    }

    int count = 0;
    long long total = 0;

    for (int i = 0; i < n; ++i) {
        if (!mark[i]) {
            continue;
        }

        int pivot = data[i * stride];
        if (pivot < threshold) {
            mark[i] = 0;
            continue;
        }

        selected[count++] = i;
        total += (long long)pivot;

        int step = pivot % 7;
        if (step < 0) {
            step = -step;
        }
        step += 1;

        for (int j = i + step; j < n; j += step) {
            int v = data[j * stride];
            if (v <= pivot) {
                mark[j] = 0;
            } else if (((v - pivot) % 3) == 0) {
                mark[j] = 1;
            }
        }
    }

    for (int k = 0; k < count; ++k) {
        int idx = selected[k];
        total += (long long)(k + 1) * data[idx * stride];
    }

    *score = total;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_stride_reduce(const int *data, int n, int stride, int threshold, int *mark, int *selected, long long *score)
{
    if (!data || !mark || !selected || !score || n <= 0 || stride <= 0) {
        if (score) {
            *score = 0;
        }
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(mark + i, ones, vl);
        i += (int)vl;
    }

    int count = 0;
    long long total = 0;

    for (int i = 0; i < n; ++i) {
        if (!mark[i]) {
            continue;
        }

        int pivot = data[(ptrdiff_t)i * stride];
        if (pivot < threshold) {
            mark[i] = 0;
            continue;
        }

        selected[count++] = i;
        total += (long long)pivot;

        int step = pivot % 7;
        if (step < 0) {
            step = -step;
        }
        step += 1;

        int j = i + step;
        if (j >= n) {
            continue;
        }

        ptrdiff_t data_stride_elems = (ptrdiff_t)step * (ptrdiff_t)stride;
        ptrdiff_t data_stride_bytes = data_stride_elems * (ptrdiff_t)sizeof(int);
        ptrdiff_t mark_stride_bytes = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        const int *data_ptr = data + (ptrdiff_t)j * stride;
        int *mark_ptr = mark + j;

        while (j < n) {
            int remaining = (n - j + step - 1) / step;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v = __riscv_vlse32_v_i32m1(data_ptr, data_stride_bytes, vl);

            vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, pivot, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, pivot, vl);

            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1_m(m_le, mark_ptr, mark_stride_bytes, zeros, vl);

            vint32m1_t diff = __riscv_vsub_vx_i32m1(v, pivot, vl);
            vint32m1_t rem = __riscv_vrem_vx_i32m1(diff, 3, vl);
            vbool32_t m_mod0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            vbool32_t m_set1 = __riscv_vmand_mm_b32(m_gt, m_mod0, vl);

            vint32m1_t onesv = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vsse32_v_i32m1_m(m_set1, mark_ptr, mark_stride_bytes, onesv, vl);

            j += (int)vl * step;
            data_ptr += (ptrdiff_t)vl * data_stride_elems;
            mark_ptr += (ptrdiff_t)vl * (ptrdiff_t)step;
        }
    }

    for (int k = 0; k < count; ++k) {
        int idx = selected[k];
        total += (long long)(k + 1) * data[(ptrdiff_t)idx * stride];
    }

    *score = total;
    return count;
}
