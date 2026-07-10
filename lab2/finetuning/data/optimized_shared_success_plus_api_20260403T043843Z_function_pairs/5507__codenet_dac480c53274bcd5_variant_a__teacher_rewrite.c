/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5507
 * Dataset record id: teacher::codenet_dac480c53274bcd5_variant_a::grounded_direct_v1
 * sample_id: codenet_dac480c53274bcd5_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int stride_clip_reduce(int *array, int n, int stride, int max_delta, int *changed_count) {
    if (changed_count) {
        *changed_count = 0;
    }
    if (!array || n <= 0 || stride <= 0 || max_delta < 0) {
        return 0;
    }

    int changed = 0;
    int sum = 0;

    for (int start = 0; start < stride && start < n; ++start) {
        int prev = array[start];
        sum += prev;

        for (int idx = start + stride; idx < n; idx += stride) {
            int v = array[idx];
            int diff = v - prev;

            if (diff > max_delta) {
                v = prev + max_delta;
            } else if (diff < -max_delta) {
                v = prev - max_delta;
            }

            if (v != array[idx]) {
                array[idx] = v;
                ++changed;
            }

            prev = array[idx];
            sum += array[idx];
        }
    }

    if (changed_count) {
        *changed_count = changed;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_clip_reduce(int *array, int n, int stride, int max_delta, int *changed_count)
{
    if (changed_count) {
        *changed_count = 0;
    }
    if (!array || n <= 0 || stride <= 0 || max_delta < 0) {
        return 0;
    }

    const int start_limit = (stride < n) ? stride : n;
    const int neg_max = -max_delta;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vsum_acc = vzero;
    vint32m1_t vchg_acc = vzero;

    for (int start_base = 0; start_base < start_limit; ) {
        const size_t vl_chunk = __riscv_vsetvl_e32m1((size_t)(start_limit - start_base));
        size_t vl_active = vl_chunk;

        vint32m1_t vprev = __riscv_vle32_v_i32m1(array + start_base, vl_chunk);
        vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vprev, vl_chunk);

        for (ptrdiff_t step = 1; step > 0; ++step) {
            const ptrdiff_t base_idx = (ptrdiff_t)start_base + step * (ptrdiff_t)stride;
            if (base_idx >= (ptrdiff_t)n) {
                break;
            }

            const ptrdiff_t avail = (ptrdiff_t)n - base_idx;
            size_t avl = (size_t)avail;
            if (avl > vl_active) {
                avl = vl_active;
            }
            const size_t vl = __riscv_vsetvl_e32m1(avl);
            if (vl == 0) {
                break;
            }

            vint32m1_t vcur0 = __riscv_vle32_v_i32m1(array + base_idx, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur0, vprev, vl);

            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vdiff, max_delta, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vdiff, neg_max, vl);

            vint32m1_t vhi = __riscv_vadd_vx_i32m1(vprev, max_delta, vl);
            vint32m1_t vlo = __riscv_vadd_vx_i32m1(vprev, neg_max, vl);

            vint32m1_t vcur = __riscv_vmerge_vvm_i32m1(vcur0, vhi, m_hi, vl);
            vcur = __riscv_vmerge_vvm_i32m1(vcur, vlo, m_lo, vl);

            vbool32_t m_chg = __riscv_vmsne_vv_i32m1_b32(vcur, vcur0, vl);
            vint32m1_t vchg_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_chg, vl);
            vchg_acc = __riscv_vadd_vv_i32m1(vchg_acc, vchg_inc, vl);

            __riscv_vse32_v_i32m1(array + base_idx, vcur, vl);

            vprev = vcur;
            vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vcur, vl);

            vl_active = vl;
        }

        start_base += (int)vl_chunk;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vsum_red);

    vint32m1_t vchg_red = __riscv_vredsum_vs_i32m1_i32m1(vchg_acc, vzero, vlmax);
    int changed = __riscv_vmv_x_s_i32m1_i32(vchg_red);

    if (changed_count) {
        *changed_count = changed;
    }
    return sum;
}
