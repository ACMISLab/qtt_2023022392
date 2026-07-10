/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6761
 * Dataset record id: teacher::codenet_4278449af397996f_variant_a::grounded_direct_v1
 * sample_id: codenet_4278449af397996f_variant_a
 * split: val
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
int summarize_runs_with_stride(const int *data, int length, int stride, int threshold, int *run_sums)
{
    int i = 0;
    int run_count = 0;
    int acc = 0;
    int in_run = 0;

    if (!data || !run_sums || length <= 0 || stride <= 0) {
        return 0;
    }

    while (i < length) {
        int v = data[i * stride];
        if (v > threshold) {
            acc += v;
            in_run = 1;
        } else if (in_run) {
            run_sums[run_count] = acc;
            run_count++;
            acc = 0;
            in_run = 0;
        }
        i++;
    }

    if (in_run) {
        run_sums[run_count] = acc;
        run_count++;
    }

    return run_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_runs_with_stride(const int *data, int length, int stride, int threshold, int *run_sums)
{
    int i = 0;
    int run_count = 0;
    int acc = 0;
    int in_run = 0;

    if (!data || !run_sums || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
        unsigned long ntrue = __riscv_vcpop_m_b32(m, vl);

        if (ntrue == 0) {
            if (in_run) {
                run_sums[run_count++] = acc;
                acc = 0;
                in_run = 0;
            }
        } else if (ntrue == vl) {
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsumv = __riscv_vredsum_vs_i32m1_i32m1(vs, v0, vl);
            int32_t sum = 0;
            __riscv_vse32_v_i32m1(&sum, vsumv, 1);
            acc += (int)sum;
            in_run = 1;
        } else {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            long first_true = __riscv_vfirst_m_b32(m, vl);
            if (in_run && first_true != 0) {
                run_sums[run_count++] = acc;
                acc = 0;
                in_run = 0;
            }

            int pos = 0;
            for (;;) {
                vbool32_t m_ge =
                    __riscv_vmsgeu_vx_u32m1_b32(vid, (uint32_t)pos, vl);
                vbool32_t m_tail = __riscv_vmand_mm_b32(m, m_ge, vl);
                long startl = __riscv_vfirst_m_b32(m_tail, vl);
                if (startl < 0) break;
                int start = (int)startl;

                vbool32_t m_ge_s =
                    __riscv_vmsgeu_vx_u32m1_b32(vid, (uint32_t)start, vl);
                vbool32_t m_false_tail =
                    __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m, vl), m_ge_s, vl);
                long endl = __riscv_vfirst_m_b32(m_false_tail, vl);
                int end = (endl < 0) ? (int)vl : (int)endl;

                vbool32_t m_lt_e =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)end, vl);
                vbool32_t m_seg =
                    __riscv_vmand_mm_b32(m, __riscv_vmand_mm_b32(m_ge_s, m_lt_e, vl), vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vmask = __riscv_vmerge_vxm_i32m1(vzero, 1, m_seg, vl);
                vint32m1_t vseg = __riscv_vmul_vv_i32m1(vs, vmask, vl);
                vint32m1_t vsumv =
                    __riscv_vredsum_vs_i32m1_i32m1(vseg, vzero, vl);
                int32_t segsum = 0;
                __riscv_vse32_v_i32m1(&segsum, vsumv, 1);

                if (in_run && start == 0) {
                    acc += (int)segsum;
                } else {
                    acc = (int)segsum;
                    in_run = 1;
                }

                if (end < (int)vl) {
                    run_sums[run_count++] = acc;
                    acc = 0;
                    in_run = 0;
                    pos = end + 1;
                } else {
                    pos = end;
                    break;
                }
            }
        }

        i += (int)vl;
    }

    if (in_run) {
        run_sums[run_count] = acc;
        run_count++;
    }

    return run_count;
}
