/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4983
 * Dataset record id: teacher::codenet_c32f723ff1859386_variant_a::grounded_direct_v1
 * sample_id: codenet_c32f723ff1859386_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int stride_clip_partition(int *a, int n, int pivot, int stride, long long *accum) {
    if (a == 0 || accum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int i = 0;
    int j = n - 1;
    while (i < j) {
        while (i < j && a[i] <= pivot) {
            i++;
        }
        while (i < j && a[j] > pivot) {
            j--;
        }
        if (i < j) {
            int t = a[i];
            a[i] = a[j];
            a[j] = t;
            if (a[i] < pivot) {
                a[i]++;
            }
            if (a[j] > pivot) {
                a[j]--;
            }
            i++;
            j--;
        }
    }

    long long sum = 0;
    int k = 0;
    while (k < n) {
        int v = *(a + k);
        if (v >= pivot) {
            sum += (long long)(v - pivot);
        } else {
            int d = pivot - v;
            sum += (long long)d * 2;
            if ((k / stride) & 1) {
                a[k] = v + 1;
            }
        }
        k += stride;
    }

    *accum = sum;
    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_clip_partition(int *a, int n, int pivot, int stride, long long *accum) {
    if (a == 0 || accum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int i = 0;
    int j = n - 1;
    while (i < j) {
        while (i < j && a[i] <= pivot) {
            i++;
        }
        while (i < j && a[j] > pivot) {
            j--;
        }
        if (i < j) {
            int t_swap = a[i];
            a[i] = a[j];
            a[j] = t_swap;
            if (a[i] < pivot) {
                a[i]++;
            }
            if (a[j] > pivot) {
                a[j]--;
            }
            i++;
            j--;
        }
    }

    const long stride_bytes = (long)stride * (long)sizeof(int);
    const int steps = (n - 1) / stride + 1;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)steps);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int k = 0;
    int step_idx = 0;
    while (k < n) {
        const int remaining = (n - 1 - k) / stride + 1;
        const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        const vint32m1_t vv = __riscv_vlse32_v_i32m1(a + k, stride_bytes, vl);

        const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, pivot, vl);
        const vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);

        const vint32m1_t diff_ge = __riscv_vsub_vx_i32m1(vv, pivot, vl);
        const vint64m2_t w_ge = __riscv_vwadd_vx_i64m2(diff_ge, 0, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m_ge, vacc, w_ge, vl);

        const vint32m1_t diff_lt = __riscv_vrsub_vx_i32m1(vv, pivot, vl);
        const vint64m2_t w_lt2 = __riscv_vwmul_vx_i64m2(diff_lt, 2, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m_lt, vacc, w_lt2, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)step_idx, vl);
        const vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        const vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(vlsb, 1u, vl);
        const vbool32_t m_update = __riscv_vmand_mm_b32(m_lt, m_odd, vl);
        const vint32m1_t vplus = __riscv_vadd_vx_i32m1(vv, 1, vl);
        __riscv_vsse32_v_i32m1_m(m_update, a + k, stride_bytes, vplus, vl);

        k += (int)vl * stride;
        step_idx += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t red =
        __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
    *accum = __riscv_vmv_x_s_i64m1_i64(red);
    return i;
}
