/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2115
 * Dataset record id: teacher::codenet_4c7e759bafa3a8c1_variant_a::grounded_direct_v1
 * sample_id: codenet_4c7e759bafa3a8c1_variant_a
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
int partitioned_stride_clip_reduce(int *a, int n, int stride, int limit)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    int i = 0;
    int j = n - 1;
    int pivot = (a[i] + a[j]) / 2;

    while (i <= j) {
        while (i < n && a[i] < pivot) {
            i++;
        }
        while (j >= 0 && a[j] > pivot) {
            j--;
        }
        if (i <= j) {
            int tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
            i++;
            j--;
        }
    }

    int k = 0;
    int sum = 0;
    while (k < n) {
        int v = a[k];
        if (v > pivot + limit) {
            v = pivot + limit;
        } else if (v < pivot - limit) {
            v = pivot - limit;
        } else if (((k / stride) & 1) && v > pivot) {
            v -= (v - pivot) / 2;
        }
        a[k] = v;
        sum += v;
        k += stride;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partitioned_stride_clip_reduce(int *a, int n, int stride, int limit)
{
    if (a == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    int i = 0;
    int j = n - 1;
    int pivot = (a[i] + a[j]) / 2;

    while (i <= j) {
        while (i < n && a[i] < pivot) {
            i++;
        }
        while (j >= 0 && a[j] > pivot) {
            j--;
        }
        if (i <= j) {
            int tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
            i++;
            j--;
        }
    }

    int count = (n - 1) / stride + 1;
    int high = pivot + limit;
    int low = pivot - limit;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int t = 0; t < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
        int32_t *base = (int32_t *)(a + (ptrdiff_t)t * (ptrdiff_t)stride);

        vint32m1_t v0 = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t m_gt_high = __riscv_vmsgt_vx_i32m1_b32(v0, high, vl);
        vbool32_t m_lt_low = __riscv_vmslt_vx_i32m1_b32(v0, low, vl);

        vint32m1_t v = v0;
        v = __riscv_vmerge_vxm_i32m1(v, high, m_gt_high, vl);
        v = __riscv_vmerge_vxm_i32m1(v, low, m_lt_low, vl);

        vbool32_t m_out = __riscv_vmor_mm_b32(m_gt_high, m_lt_low, vl);
        vbool32_t m_in = __riscv_vmnot_m_b32(m_out, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
        vuint32m1_t idx1 = __riscv_vand_vx_u32m1(idx, 1u, vl);
        vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(idx1, 1u, vl);

        vbool32_t m_gt_pivot = __riscv_vmsgt_vx_i32m1_b32(v0, pivot, vl);
        vbool32_t m_adj = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(m_in, m_odd, vl), m_gt_pivot, vl);

        vint32m1_t diff = __riscv_vsub_vx_i32m1(v, pivot, vl);
        vint32m1_t half = __riscv_vsra_vx_i32m1(diff, 1, vl);
        vint32m1_t v_adj = __riscv_vsub_vv_i32m1(v, half, vl);
        v = __riscv_vmerge_vvm_i32m1(v, v_adj, m_adj, vl);

        __riscv_vsse32_v_i32m1(base, byte_stride, v, vl);

        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
        t += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
