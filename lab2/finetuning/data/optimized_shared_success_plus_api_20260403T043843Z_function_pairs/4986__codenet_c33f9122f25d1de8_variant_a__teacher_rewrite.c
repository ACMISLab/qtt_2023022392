/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4986
 * Dataset record id: teacher::codenet_c33f9122f25d1de8_variant_a::grounded_direct_v1
 * sample_id: codenet_c33f9122f25d1de8_variant_a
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
int count_stride_peaks(const int *arr, int n, int stride, int min_gap) {
    if (arr == 0 || n < 3 || stride <= 0) {
        return 0;
    }

    int count = 0;
    for (int i = stride; i + stride < n; i += stride) {
        int left = arr[i - stride];
        int center = arr[i];
        int right = arr[i + stride];

        if (center - left >= min_gap && center - right >= min_gap) {
            count++;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_peaks(const int *arr, int n, int stride, int min_gap)
{
    if (arr == 0 || n < 3 || stride <= 0) {
        return 0;
    }

    int total_centers = (n - 1) / stride - 1;
    if (total_centers <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);

    size_t c = 0;
    if (stride == 1)
    {
        const int32_t *p = (const int32_t *)(const void *)arr;
        while (c < (size_t)total_centers)
        {
            size_t vl = __riscv_vsetvl_e32m1((size_t)total_centers - c);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(p + c, vl);
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(p + c + 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(p + c + 2, vl);

            vint32m1_t vdl = __riscv_vsub_vv_i32m1(vcenter, vleft, vl);
            vint32m1_t vdr = __riscv_vsub_vv_i32m1(vcenter, vright, vl);
            vbool32_t m1 = __riscv_vmsge_vx_i32m1_b32(vdl, min_gap, vl);
            vbool32_t m2 = __riscv_vmsge_vx_i32m1_b32(vdr, min_gap, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m1, m2, vl);
            vuint32m1_t vhit = __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl);
            vcnt = __riscv_vadd_vv_u32m1(vcnt, vhit, vl);

            c += vl;
        }
    }
    else
    {
        while (c < (size_t)total_centers)
        {
            size_t vl = __riscv_vsetvl_e32m1((size_t)total_centers - c);

            const int32_t *left_base = (const int32_t *)(const void *)(arr + (ptrdiff_t)c * (ptrdiff_t)stride);
            const int32_t *center_base = (const int32_t *)(const void *)(arr + (ptrdiff_t)(c + 1) * (ptrdiff_t)stride);
            const int32_t *right_base = (const int32_t *)(const void *)(arr + (ptrdiff_t)(c + 2) * (ptrdiff_t)stride);

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_base, byte_stride, vl);
            vint32m1_t vcenter = __riscv_vlse32_v_i32m1(center_base, byte_stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(right_base, byte_stride, vl);

            vint32m1_t vdl = __riscv_vsub_vv_i32m1(vcenter, vleft, vl);
            vint32m1_t vdr = __riscv_vsub_vv_i32m1(vcenter, vright, vl);
            vbool32_t m1 = __riscv_vmsge_vx_i32m1_b32(vdl, min_gap, vl);
            vbool32_t m2 = __riscv_vmsge_vx_i32m1_b32(vdr, min_gap, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m1, m2, vl);
            vuint32m1_t vhit = __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl);
            vcnt = __riscv_vadd_vv_u32m1(vcnt, vhit, vl);

            c += vl;
        }
    }

    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
