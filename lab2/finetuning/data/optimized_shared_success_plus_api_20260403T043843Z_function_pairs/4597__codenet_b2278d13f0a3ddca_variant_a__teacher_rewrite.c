/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4597
 * Dataset record id: teacher::codenet_b2278d13f0a3ddca_variant_a::grounded_direct_v1
 * sample_id: codenet_b2278d13f0a3ddca_variant_a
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
int reduce_chain_with_stride(const int *next_index, const int *values, int *visited, int length, int start, int stride, int window, int *out_sum)
{
    if (next_index == 0 || values == 0 || visited == 0 || out_sum == 0 ||
        length <= 0 || stride <= 0 || window <= 0) {
        return -1;
    }

    int idx = start;
    int traversed = 0;
    int total = 0;

    while (idx >= 0 && idx < length && traversed < length) {
        int k = 0;
        int local = 0;

        while (k < window) {
            int pos = idx + k * stride;
            if (pos < 0 || pos >= length) {
                break;
            }

            int v = values[pos];
            if (visited[pos] == 0) {
                local += v;
                visited[pos] = 1;
            } else if ((v & 1) == 0) {
                local -= v / 2;
            }

            k++;
        }

        if (local > 0) {
            total += local;
        }

        idx = next_index[idx];
        traversed++;
    }

    *out_sum = total;
    return traversed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_chain_with_stride(const int *next_index, const int *values, int *visited, int length, int start, int stride, int window, int *out_sum)
{
    if (next_index == 0 || values == 0 || visited == 0 || out_sum == 0 ||
        length <= 0 || stride <= 0 || window <= 0) {
        return -1;
    }

    int idx = start;
    int traversed = 0;
    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (idx >= 0 && idx < length && traversed < length) {
        int max_by_bound = (length - idx + stride - 1) / stride;
        int count = window < max_by_bound ? window : max_by_bound;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int k = 0; k < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            const int *vptr = values + idx + k * stride;
            int *mptr = visited + idx + k * stride;

            vint32m1_t vv = __riscv_vlse32_v_i32m1(vptr, byte_stride, vl);
            vint32m1_t vm = __riscv_vlse32_v_i32m1(mptr, byte_stride, vl);

            vbool32_t m_new = __riscv_vmseq_vx_i32m1_b32(vm, 0, vl);
            vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vsse32_v_i32m1_m(m_new, mptr, byte_stride, vones, vl);

            vint32m1_t vand1 = __riscv_vand_vx_i32m1(vv, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
            vbool32_t m_marked = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
            vbool32_t m_sub = __riscv_vmand_mm_b32(m_marked, m_even, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_add = __riscv_vmerge_vvm_i32m1(vzero, vv, m_new, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vv, 1, vl);
            vint32m1_t vneg_half = __riscv_vneg_v_i32m1(vhalf, vl);
            vint32m1_t v_sub = __riscv_vmerge_vvm_i32m1(vzero, vneg_half, m_sub, vl);

            vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(v_add, v_sub, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

            k += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int local = __riscv_vmv_x_s_i32m1_i32(vsum);

        if (local > 0) {
            total += local;
        }

        idx = next_index[idx];
        traversed++;
    }

    *out_sum = total;
    return traversed;
}
