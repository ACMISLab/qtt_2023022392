/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6247
 * Dataset record id: teacher::codenet_c8528b2e180c2002_variant_a::whitelist_strict_v1
 * sample_id: codenet_c8528b2e180c2002_variant_a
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
int reduce_strided_peaks(const int *data, int n, int stride, int *blocked) {
    if (!data || !blocked || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        blocked[i] = 0;
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        if (blocked[i]) {
            continue;
        }

        int pivot = *(data + i * stride);
        sum += pivot;

        int step = (i % 5) + 2;
        for (int j = i + step; j < n; j += step) {
            int v = *(data + j * stride);
            if (v <= pivot) {
                blocked[j] = 1;
            } else if (v - pivot > step) {
                blocked[j] = 2;
            }
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_peaks(const int *data, int n, int stride, int *blocked)
{
    if (!data || !blocked || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(blocked + i, vzero, vl);
        i += (int)vl;
    }

    int sum = 0;
    ptrdiff_t data_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ++i) {
        if (blocked[i]) {
            continue;
        }

        int pivot = *(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        sum += pivot;

        int step = (i % 5) + 2;
        int j = i + step;
        if (j >= n) {
            continue;
        }

        int remaining = 1 + (n - 1 - j) / step;
        ptrdiff_t data_step_stride = (ptrdiff_t)step * data_byte_stride;
        ptrdiff_t blocked_step_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        int done = 0;
        while (done < remaining) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - done));

            const int *dptr = data + ((ptrdiff_t)(j + done * step) * (ptrdiff_t)stride);
            int *bptr = blocked + (j + done * step);

            vint32m1_t vdata = __riscv_vlse32_v_i32m1(dptr, data_step_stride, vl);
            vint32m1_t vblocked = __riscv_vlse32_v_i32m1(bptr, blocked_step_stride, vl);

            vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdata, pivot, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vdata, pivot, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdiff, step, vl);

            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vblocked, 1, m_le, vl);
            vout = __riscv_vmerge_vxm_i32m1(vout, 2, m_gt, vl);
            __riscv_vsse32_v_i32m1(bptr, blocked_step_stride, vout, vl);

            done += (int)vl;
        }
    }

    return sum;
}
