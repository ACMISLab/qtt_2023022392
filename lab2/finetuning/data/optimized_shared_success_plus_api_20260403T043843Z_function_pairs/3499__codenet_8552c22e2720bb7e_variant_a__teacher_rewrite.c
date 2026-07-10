/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3499
 * Dataset record id: teacher::codenet_8552c22e2720bb7e_variant_a::grounded_direct_v1
 * sample_id: codenet_8552c22e2720bb7e_variant_a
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
int collect_strided_match_stats(const int *arr, int n, int key, int pivot, int stride, int *stats)
{
    if (arr == 0 || stats == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int exact = 0;
    int off = 0;
    int weighted = 0;

    for (int idx = 0; idx < n; idx += stride) {
        int v = *(arr + idx);
        if (v == key) {
            if (idx == pivot) {
                exact++;
                weighted += v * 3;
            } else {
                off++;
                weighted += v;
            }
        } else if (idx > 0 && arr[idx - 1] == key) {
            weighted -= v;
        }
    }

    for (int idx = 1; idx < n; ++idx) {
        int diff = arr[idx] - arr[idx - 1];
        if (diff > 0) {
            weighted += diff;
        }
    }

    stats[0] = exact;
    stats[1] = off;
    stats[2] = weighted;
    return exact + off;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_match_stats(const int *arr, int n, int key, int pivot, int stride, int *stats)
{
    if (arr == 0 || stats == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int exact = 0;
    if (pivot >= 0 && pivot < n && (pivot % stride) == 0 && arr[pivot] == key) {
        exact = 1;
    }

    int key_hits = 0;
    int weighted = 0;

    {
        int v0 = arr[0];
        if (v0 == key) {
            key_hits = 1;
            weighted = v0;
        }

        int count = (n - 1) / stride + 1;
        if (count > 1) {
            size_t remaining = (size_t)(count - 1);
            size_t vlmax = __riscv_vsetvl_e32m1(remaining);

            vint32m1_t vacc_hits = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vacc_weight = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

            int k = 1;
            while (k < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                const int32_t *p = (const int32_t *)(arr + (ptrdiff_t)k * (ptrdiff_t)stride);

                vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
                vint32m1_t vprev = __riscv_vlse32_v_i32m1(p - 1, byte_stride, vl);

                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v, key, vl);
                vbool32_t m_prev_eq = __riscv_vmseq_vx_i32m1_b32(vprev, key, vl);
                vbool32_t m_neq = __riscv_vmsne_vx_i32m1_b32(v, key, vl);
                vbool32_t m_sub = __riscv_vmand_mm_b32(m_prev_eq, m_neq, vl);

                vacc_hits = __riscv_vadd_vv_i32m1_m(m_eq, vacc_hits, vone, vl);
                vacc_weight = __riscv_vadd_vv_i32m1_m(m_eq, vacc_weight, v, vl);
                vacc_weight = __riscv_vsub_vv_i32m1_m(m_sub, vacc_weight, v, vl);

                k += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vhits = __riscv_vredsum_vs_i32m1_i32m1(vacc_hits, vzero, vlmax);
            int hits_add = 0;
            __riscv_vse32_v_i32m1(&hits_add, vhits, 1);
            key_hits += hits_add;

            vint32m1_t vwsum = __riscv_vredsum_vs_i32m1_i32m1(vacc_weight, vzero, vlmax);
            int weight_add = 0;
            __riscv_vse32_v_i32m1(&weight_add, vwsum, 1);
            weighted += weight_add;
        }

        if (exact) {
            weighted += key * 2;
        }
    }

    if (n > 1) {
        size_t remaining = (size_t)(n - 1);
        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int idx = 1;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(arr + idx, vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(arr + idx - 1, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vint32m1_t vpos = __riscv_vmax_vx_i32m1(vdiff, 0, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vl);
            idx += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int diff_add = 0;
        __riscv_vse32_v_i32m1(&diff_add, vred, 1);
        weighted += diff_add;
    }

    int off = key_hits - exact;
    stats[0] = exact;
    stats[1] = off;
    stats[2] = weighted;
    return key_hits;
}
