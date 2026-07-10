/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1775
 * Dataset record id: teacher::codenet_3f7f68eb66ae318c_variant_a::grounded_direct_v1
 * sample_id: codenet_3f7f68eb66ae318c_variant_a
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
int partition_stride_rebalance(int *a, int n, int pivot, int stride, int max_step, int *split_index)
{
    if (a == 0 || n <= 0) {
        if (split_index) {
            *split_index = 0;
        }
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_step < 0) {
        max_step = 0;
    }

    int i = 0;
    int j = n - 1;
    while (1) {
        while (i <= j && a[i] < pivot) {
            i++;
        }
        while (i <= j && a[j] > pivot) {
            j--;
        }
        if (i >= j) {
            break;
        }
        int tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
        i++;
        j--;
    }

    if (split_index) {
        *split_index = j + 1;
    }

    int k = 0;
    int reduced = 0;
    while (k < n) {
        int *slot = a + k;
        int v = *slot;
        if (v < pivot) {
            int delta = pivot - v;
            if (delta > max_step) {
                delta = max_step;
            }
            *slot = v + delta;
            reduced += delta;
        } else if (v > pivot) {
            int delta = v - pivot;
            if (delta > max_step) {
                delta = max_step;
            }
            *slot = v - delta;
            reduced -= delta;
        } else {
            reduced += 1;
        }
        k += stride;
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_rebalance(int *a, int n, int pivot, int stride, int max_step, int *split_index)
{
    if (a == 0 || n <= 0) {
        if (split_index) {
            *split_index = 0;
        }
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (max_step < 0) {
        max_step = 0;
    }

    int i = 0;
    int j = n - 1;
    while (1) {
        while (i <= j && a[i] < pivot) {
            i++;
        }
        while (i <= j && a[j] > pivot) {
            j--;
        }
        if (i >= j) {
            break;
        }
        int tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
        i++;
        j--;
    }

    if (split_index) {
        *split_index = j + 1;
    }

    int count = 1 + (n - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(a + idx * stride), byte_stride, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        const vint32m1_t vpos1 = vone;
        const vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        const vint32m1_t vpivot = __riscv_vmv_v_x_i32m1(pivot, vl);

        const vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vs, vpivot, vl);
        const vbool32_t m_gt = __riscv_vmslt_vv_i32m1_b32(vpivot, vs, vl);
        const vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vs, vpivot, vl);

        vint32m1_t sign = __riscv_vmerge_vvm_i32m1(vzero, vneg1, m_lt, vl);
        sign = __riscv_vmerge_vvm_i32m1(sign, vpos1, m_gt, vl);

        const vint32m1_t diff = __riscv_vsub_vv_i32m1(vs, vpivot, vl);
        const vint32m1_t absdiff = __riscv_vmul_vv_i32m1(diff, sign, vl);
        const vint32m1_t delta = __riscv_vmin_vx_i32m1(absdiff, max_step, vl);
        const vint32m1_t delta_signed = __riscv_vmul_vv_i32m1(delta, sign, vl);

        const vint32m1_t out = __riscv_vsub_vv_i32m1(vs, delta_signed, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(a + idx * stride), byte_stride, out, vl);

        const vint32m1_t neg_delta_signed = __riscv_vsub_vv_i32m1(vzero, delta_signed, vl);
        const vint32m1_t eq1 = __riscv_vmerge_vvm_i32m1(vzero, vone, m_eq, vl);
        const vint32m1_t contrib = __riscv_vadd_vv_i32m1(neg_delta_signed, eq1, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, contrib, vl);

        idx += (int)vl;
    }

    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
    int reduced = 0;
    __riscv_vse32_v_i32m1(&reduced, red, 1);
    return reduced;
}
