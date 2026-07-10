/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3382
 * Dataset record id: teacher::codenet_80c5d7bab42886f7_variant_a::grounded_direct_v1
 * sample_id: codenet_80c5d7bab42886f7_variant_a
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
int partition_with_stride_stats(int *x, int n, int pivot, long long *sum_le, long long *sum_gt) {
    int i, j, idx;
    long long left = 0;
    long long right = 0;

    if (sum_le) *sum_le = 0;
    if (sum_gt) *sum_gt = 0;
    if (x == 0 || sum_le == 0 || sum_gt == 0 || n <= 0) return 0;

    i = 0;
    j = n - 1;
    while (i <= j) {
        while (i < n && x[i] < pivot) {
            i++;
        }
        while (j >= 0 && x[j] > pivot) {
            j--;
        }
        if (i >= j) {
            break;
        }
        {
            int tmp = x[i];
            x[i] = x[j];
            x[j] = tmp;
        }
        i++;
        j--;
    }

    idx = 0;
    while (idx < n) {
        int v = x[idx];
        if (v <= pivot) {
            left += (long long)v;
            if (v < 0) {
                x[idx] = 0;
            }
        } else {
            right += (long long)v;
            if ((idx & 3) == 0) {
                x[idx] = v - 1;
            }
        }
        idx += 2;
    }

    idx = 1;
    while (idx < n) {
        int v = x[idx];
        if (v <= pivot) {
            left += (long long)v;
            if ((idx & 1) && v > 0) {
                x[idx] = v + 1;
            }
        } else {
            right += (long long)v;
            if ((v & 1) == 0) {
                x[idx] = v - pivot / 8;
            }
        }
        idx += 2;
    }

    *sum_le = left;
    *sum_gt = right;
    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_with_stride_stats(int *x, int n, int pivot, long long *sum_le, long long *sum_gt)
{
    int i, j;
    long long left = 0;
    long long right = 0;

    if (sum_le) {
        *sum_le = 0;
    }
    if (sum_gt) {
        *sum_gt = 0;
    }
    if (x == 0 || sum_le == 0 || sum_gt == 0 || n <= 0) {
        return 0;
    }

    i = 0;
    j = n - 1;
    while (i <= j) {
        while (i < n && x[i] < pivot) {
            i++;
        }
        while (j >= 0 && x[j] > pivot) {
            j--;
        }
        if (i >= j) {
            break;
        }
        {
            int tmp = x[i];
            x[i] = x[j];
            x[j] = tmp;
        }
        i++;
        j--;
    }

    const int pivot_div8 = pivot / 8;

    /* Even indices divisible by 4: idx = 0,4,8,... */
    {
        const int start = 0;
        const int count = (n + 3) / 4;
        if (count > 0) {
            const ptrdiff_t bstride = (ptrdiff_t)4 * (ptrdiff_t)sizeof(int);
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint64m2_t vsum_le = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint64m2_t vsum_gt = __riscv_vmv_v_x_i64m2(0, vlmax);

            int k = 0;
            while (k < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                int32_t *base = (int32_t *)x + start + 4 * k;

                vint32m1_t vx = __riscv_vlse32_v_i32m1(base, bstride, vl);

                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vx, pivot, vl);
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, pivot, vl);

                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vx, 0, vl);
                vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
                vint64m2_t vle = __riscv_vmerge_vvm_i64m2(vzero64, v64, m_le, vl);
                vint64m2_t vgt = __riscv_vmerge_vvm_i64m2(vzero64, v64, m_gt, vl);
                vsum_le = __riscv_vadd_vv_i64m2(vsum_le, vle, vl);
                vsum_gt = __riscv_vadd_vv_i64m2(vsum_gt, vgt, vl);

                vint32m1_t vnew = vx;
                vint32m1_t vdec1 = __riscv_vsub_vx_i32m1(vx, 1, vl);
                vnew = __riscv_vmerge_vvm_i32m1(vnew, vdec1, m_gt, vl);

                vbool32_t m_lt0 = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vbool32_t m_zero = __riscv_vmand_mm_b32(m_le, m_lt0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vnew = __riscv_vmerge_vvm_i32m1(vnew, vzero, m_zero, vl);

                __riscv_vsse32_v_i32m1(base, bstride, vnew, vl);

                k += (int)vl;
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t rle = __riscv_vredsum_vs_i64m2_i64m1(vsum_le, vzero, vlmax);
            vint64m1_t rgt = __riscv_vredsum_vs_i64m2_i64m1(vsum_gt, vzero, vlmax);
            left += (long long)__riscv_vmv_x_s_i64m1_i64(rle);
            right += (long long)__riscv_vmv_x_s_i64m1_i64(rgt);
        }
    }

    /* Even indices with idx % 4 == 2: idx = 2,6,10,... */
    {
        const int start = 2;
        const int count = (n > 2) ? ((n - 2 + 3) / 4) : 0;
        if (count > 0) {
            const ptrdiff_t bstride = (ptrdiff_t)4 * (ptrdiff_t)sizeof(int);
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint64m2_t vsum_le = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint64m2_t vsum_gt = __riscv_vmv_v_x_i64m2(0, vlmax);

            int k = 0;
            while (k < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                int32_t *base = (int32_t *)x + start + 4 * k;

                vint32m1_t vx = __riscv_vlse32_v_i32m1(base, bstride, vl);

                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vx, pivot, vl);
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, pivot, vl);

                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vx, 0, vl);
                vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
                vint64m2_t vle = __riscv_vmerge_vvm_i64m2(vzero64, v64, m_le, vl);
                vint64m2_t vgt = __riscv_vmerge_vvm_i64m2(vzero64, v64, m_gt, vl);
                vsum_le = __riscv_vadd_vv_i64m2(vsum_le, vle, vl);
                vsum_gt = __riscv_vadd_vv_i64m2(vsum_gt, vgt, vl);

                vbool32_t m_lt0 = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vbool32_t m_zero = __riscv_vmand_mm_b32(m_le, m_lt0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vx, vzero, m_zero, vl);

                __riscv_vsse32_v_i32m1(base, bstride, vnew, vl);

                k += (int)vl;
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t rle = __riscv_vredsum_vs_i64m2_i64m1(vsum_le, vzero, vlmax);
            vint64m1_t rgt = __riscv_vredsum_vs_i64m2_i64m1(vsum_gt, vzero, vlmax);
            left += (long long)__riscv_vmv_x_s_i64m1_i64(rle);
            right += (long long)__riscv_vmv_x_s_i64m1_i64(rgt);
        }
    }

    /* Odd indices: idx = 1,3,5,... */
    {
        const int count = n / 2;
        if (count > 0) {
            const ptrdiff_t bstride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint64m2_t vsum_le = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint64m2_t vsum_gt = __riscv_vmv_v_x_i64m2(0, vlmax);

            int k = 0;
            while (k < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                int32_t *base = (int32_t *)x + 1 + 2 * k;

                vint32m1_t vx = __riscv_vlse32_v_i32m1(base, bstride, vl);

                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vx, pivot, vl);
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, pivot, vl);

                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vx, 0, vl);
                vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
                vint64m2_t vle = __riscv_vmerge_vvm_i64m2(vzero64, v64, m_le, vl);
                vint64m2_t vgt = __riscv_vmerge_vvm_i64m2(vzero64, v64, m_gt, vl);
                vsum_le = __riscv_vadd_vv_i64m2(vsum_le, vle, vl);
                vsum_gt = __riscv_vadd_vv_i64m2(vsum_gt, vgt, vl);

                vint32m1_t vnew = vx;

                vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vl);
                vbool32_t m_inc = __riscv_vmand_mm_b32(m_le, m_pos, vl);
                vint32m1_t vinc1 = __riscv_vadd_vx_i32m1(vx, 1, vl);
                vnew = __riscv_vmerge_vvm_i32m1(vnew, vinc1, m_inc, vl);

                vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
                vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
                vbool32_t m_sub = __riscv_vmand_mm_b32(m_gt, m_even, vl);
                vint32m1_t vsub = __riscv_vsub_vx_i32m1(vx, pivot_div8, vl);
                vnew = __riscv_vmerge_vvm_i32m1(vnew, vsub, m_sub, vl);

                __riscv_vsse32_v_i32m1(base, bstride, vnew, vl);

                k += (int)vl;
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t rle = __riscv_vredsum_vs_i64m2_i64m1(vsum_le, vzero, vlmax);
            vint64m1_t rgt = __riscv_vredsum_vs_i64m2_i64m1(vsum_gt, vzero, vlmax);
            left += (long long)__riscv_vmv_x_s_i64m1_i64(rle);
            right += (long long)__riscv_vmv_x_s_i64m1_i64(rgt);
        }
    }

    *sum_le = left;
    *sum_gt = right;
    return i;
}
