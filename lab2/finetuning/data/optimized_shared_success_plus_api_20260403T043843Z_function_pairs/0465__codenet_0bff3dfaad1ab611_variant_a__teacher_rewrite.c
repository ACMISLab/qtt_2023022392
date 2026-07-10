/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0465
 * Dataset record id: teacher::codenet_0bff3dfaad1ab611_variant_a::grounded_direct_v1
 * sample_id: codenet_0bff3dfaad1ab611_variant_a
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
long long partitioned_stride_reduce(int *x, int n, int stride) {
    if (x == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int right = n - 1;
    int pivot = x[(left + right) / 2];
    long long swap_delta = 0;

    while (1) {
        while (left < n && x[left] < pivot) {
            left++;
        }
        while (right >= 0 && x[right] > pivot) {
            right--;
        }
        if (left >= right) {
            break;
        }

        int tmp = x[left];
        x[left] = x[right];
        x[right] = tmp;

        swap_delta += (long long)x[left] - (long long)x[right];
        left++;
        right--;
    }

    long long acc = 0;
    int idx = 0;
    while (idx < n) {
        int *p = x + idx;
        if (*p < pivot) {
            *p += (pivot - *p) / 2;
        } else if (*p > pivot) {
            *p -= (*p - pivot) / 3;
        }

        if ((idx & 1) == 0) {
            acc += *p;
        } else {
            acc -= *p;
        }
        idx += stride;
    }

    return acc + swap_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long partitioned_stride_reduce(int *x, int n, int stride)
{
    if (x == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int right = n - 1;
    int pivot = x[(left + right) / 2];
    long long swap_delta = 0;

    while (1) {
        while (left < n && x[left] < pivot) {
            left++;
        }
        while (right >= 0 && x[right] > pivot) {
            right--;
        }
        if (left >= right) {
            break;
        }

        int tmp = x[left];
        x[left] = x[right];
        x[right] = tmp;

        swap_delta += (long long)x[left] - (long long)x[right];
        left++;
        right--;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax64 = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);

    if ((stride & 1) == 0) {
        int count = (n + stride - 1) / stride;
        int t = 0;
        while (t < count) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
            int *base = x + t * stride;

            vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
            const vint32m1_t vpivot = __riscv_vmv_v_x_i32m1(pivot, vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(v, vpivot, vl);
            vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(v, vpivot, vl);

            vint32m1_t diff_lt = __riscv_vsub_vv_i32m1(vpivot, v, vl);
            vint32m1_t half = __riscv_vsra_vx_i32m1(diff_lt, 1, vl);
            vint32m1_t v_lt = __riscv_vadd_vv_i32m1(v, half, vl);

            vint32m1_t diff_gt = __riscv_vsub_vv_i32m1(v, vpivot, vl);
            vint32m1_t div3 = __riscv_vdiv_vx_i32m1(diff_gt, 3, vl);
            vint32m1_t v_gt = __riscv_vsub_vv_i32m1(v, div3, vl);

            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(v, v_lt, m_lt, vl);
            vnew = __riscv_vmerge_vvm_i32m1(vnew, v_gt, m_gt, vl);

            __riscv_vsse32_v_i32m1(base, stride_bytes, vnew, vl);

            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vnew, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);

            t += (int)vl;
        }
    } else {
        int count = (n + stride - 1) / stride;
        int pairs = count / 2;
        int p = 0;
        const ptrdiff_t pair_stride_bytes = stride_bytes * 2;

        while (p < pairs) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - p));
            int *even_base = x + (2 * p) * stride;
            int *odd_base = even_base + stride;

            vint32m1_t ve = __riscv_vlse32_v_i32m1(even_base, pair_stride_bytes, vl);
            vint32m1_t vo = __riscv_vlse32_v_i32m1(odd_base, pair_stride_bytes, vl);
            const vint32m1_t vpivot = __riscv_vmv_v_x_i32m1(pivot, vl);

            vbool32_t e_lt = __riscv_vmslt_vv_i32m1_b32(ve, vpivot, vl);
            vbool32_t e_gt = __riscv_vmsgt_vv_i32m1_b32(ve, vpivot, vl);
            vint32m1_t e_diff_lt = __riscv_vsub_vv_i32m1(vpivot, ve, vl);
            vint32m1_t e_half = __riscv_vsra_vx_i32m1(e_diff_lt, 1, vl);
            vint32m1_t ve_lt = __riscv_vadd_vv_i32m1(ve, e_half, vl);
            vint32m1_t e_diff_gt = __riscv_vsub_vv_i32m1(ve, vpivot, vl);
            vint32m1_t e_div3 = __riscv_vdiv_vx_i32m1(e_diff_gt, 3, vl);
            vint32m1_t ve_gt = __riscv_vsub_vv_i32m1(ve, e_div3, vl);
            vint32m1_t ve_new = __riscv_vmerge_vvm_i32m1(ve, ve_lt, e_lt, vl);
            ve_new = __riscv_vmerge_vvm_i32m1(ve_new, ve_gt, e_gt, vl);

            vbool32_t o_lt = __riscv_vmslt_vv_i32m1_b32(vo, vpivot, vl);
            vbool32_t o_gt = __riscv_vmsgt_vv_i32m1_b32(vo, vpivot, vl);
            vint32m1_t o_diff_lt = __riscv_vsub_vv_i32m1(vpivot, vo, vl);
            vint32m1_t o_half = __riscv_vsra_vx_i32m1(o_diff_lt, 1, vl);
            vint32m1_t vo_lt = __riscv_vadd_vv_i32m1(vo, o_half, vl);
            vint32m1_t o_diff_gt = __riscv_vsub_vv_i32m1(vo, vpivot, vl);
            vint32m1_t o_div3 = __riscv_vdiv_vx_i32m1(o_diff_gt, 3, vl);
            vint32m1_t vo_gt = __riscv_vsub_vv_i32m1(vo, o_div3, vl);
            vint32m1_t vo_new = __riscv_vmerge_vvm_i32m1(vo, vo_lt, o_lt, vl);
            vo_new = __riscv_vmerge_vvm_i32m1(vo_new, vo_gt, o_gt, vl);

            __riscv_vsse32_v_i32m1(even_base, pair_stride_bytes, ve_new, vl);
            __riscv_vsse32_v_i32m1(odd_base, pair_stride_bytes, vo_new, vl);

            vint64m2_t ve64 = __riscv_vsext_vf2_i64m2(ve_new, vl);
            vint64m2_t vo64 = __riscv_vsext_vf2_i64m2(vo_new, vl);
            vint64m2_t vdiff = __riscv_vsub_vv_i64m2(ve64, vo64, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vdiff, vl);

            p += (int)vl;
        }

        if ((count & 1) != 0) {
            int idx = (count - 1) * stride;
            int *p1 = x + idx;
            if (*p1 < pivot) {
                *p1 += (pivot - *p1) / 2;
            } else if (*p1 > pivot) {
                *p1 -= (*p1 - pivot) / 3;
            }
            vacc = __riscv_vadd_vx_i64m2(vacc, (long long)(*p1), 1);
        }
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax64);
    int64_t acc64 = 0;
    __riscv_vse64_v_i64m1(&acc64, vred, vl1);

    return (long long)acc64 + swap_delta;
}
