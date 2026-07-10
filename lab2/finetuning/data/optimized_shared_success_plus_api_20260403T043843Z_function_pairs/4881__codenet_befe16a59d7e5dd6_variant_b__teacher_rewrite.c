/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4881
 * Dataset record id: teacher::codenet_befe16a59d7e5dd6_variant_b::grounded_direct_v1
 * sample_id: codenet_befe16a59d7e5dd6_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
void accumulate_block_transition_scores(const int *input, int rows, int cols, int in_stride, int *output, int out_stride) {
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) return;
    if (in_stride < cols || out_stride < cols) return;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r * out_stride + c] = 0;
        }
    }

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int i00 = r * in_stride + c;
            int i01 = i00 + 1;
            int i10 = i00 + in_stride;
            int i11 = i10 + 1;

            int p00 = input[i00];
            int p01 = input[i01];
            int p10 = input[i10];
            int p11 = input[i11];

            int pos00 = p00 > 0;
            int pos01 = p01 > 0;
            int pos10 = p10 > 0;
            int pos11 = p11 > 0;

            int bridge = 0;
            if ((pos00 && pos01) ||
                (pos00 && p10 == 0) ||
                (p00 == 0 && pos01) ||
                (p00 < 0 && pos10) ||
                (p10 < 0 && pos11) ||
                (pos01 && p11 == 0)) {
                bridge = 1;
            }

            int grad_h = p01 - p00;
            if (grad_h < 0) grad_h = -grad_h;
            int grad_v = p10 - p00;
            if (grad_v < 0) grad_v = -grad_v;

            int diag = (p00 + p11) - (p01 + p10);
            if (diag < 0) diag = -diag;

            int score = p00 + p01 + p10 + p11 + grad_h + grad_v;
            if (bridge) score += diag;

            output[r * out_stride + c] += score;
            output[r * out_stride + (c + 1)] += score / 2;
            output[(r + 1) * out_stride + c] += score / 2;
            output[(r + 1) * out_stride + (c + 1)] += score;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int weight = 4;
            if (r == 0 || r == rows - 1) weight -= 1;
            if (c == 0 || c == cols - 1) weight -= 1;
            if (weight < 1) weight = 1;
            output[r * out_stride + c] /= weight;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_block_transition_scores(const int *input, int rows, int cols, int in_stride, int *output, int out_stride)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) return;
    if (in_stride < cols || out_stride < cols) return;

    for (int r = 0; r < rows; ++r) {
        int *out_row = output + r * out_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vz, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = input + r * in_stride;
        const int *row1 = input + (r + 1) * in_stride;
        int *out0 = output + r * out_stride;
        int *out1 = output + (r + 1) * out_stride;

        for (int c = 0; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const vint32m1_t vp00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            const vint32m1_t vp01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            const vint32m1_t vp10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            const vint32m1_t vp11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

            const vbool32_t m_pos00 = __riscv_vmsgt_vx_i32m1_b32(vp00, 0, vl);
            const vbool32_t m_pos01 = __riscv_vmsgt_vx_i32m1_b32(vp01, 0, vl);
            const vbool32_t m_pos10 = __riscv_vmsgt_vx_i32m1_b32(vp10, 0, vl);
            const vbool32_t m_pos11 = __riscv_vmsgt_vx_i32m1_b32(vp11, 0, vl);

            const vbool32_t m_p10_eq0 = __riscv_vmseq_vx_i32m1_b32(vp10, 0, vl);
            const vbool32_t m_p00_eq0 = __riscv_vmseq_vx_i32m1_b32(vp00, 0, vl);
            const vbool32_t m_p11_eq0 = __riscv_vmseq_vx_i32m1_b32(vp11, 0, vl);

            const vbool32_t m_p00_lt0 = __riscv_vmslt_vx_i32m1_b32(vp00, 0, vl);
            const vbool32_t m_p10_lt0 = __riscv_vmslt_vx_i32m1_b32(vp10, 0, vl);

            vbool32_t m_bridge = __riscv_vmand_mm_b32(m_pos00, m_pos01, vl);
            m_bridge = __riscv_vmor_mm_b32(m_bridge, __riscv_vmand_mm_b32(m_pos00, m_p10_eq0, vl), vl);
            m_bridge = __riscv_vmor_mm_b32(m_bridge, __riscv_vmand_mm_b32(m_p00_eq0, m_pos01, vl), vl);
            m_bridge = __riscv_vmor_mm_b32(m_bridge, __riscv_vmand_mm_b32(m_p00_lt0, m_pos10, vl), vl);
            m_bridge = __riscv_vmor_mm_b32(m_bridge, __riscv_vmand_mm_b32(m_p10_lt0, m_pos11, vl), vl);
            m_bridge = __riscv_vmor_mm_b32(m_bridge, __riscv_vmand_mm_b32(m_pos01, m_p11_eq0, vl), vl);

            vint32m1_t vgh = __riscv_vsub_vv_i32m1(vp01, vp00, vl);
            vint32m1_t vgh_sign = __riscv_vsra_vx_i32m1(vgh, 31, vl);
            vgh = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vgh, vgh_sign, vl), vgh_sign, vl);

            vint32m1_t vgv = __riscv_vsub_vv_i32m1(vp10, vp00, vl);
            vint32m1_t vgv_sign = __riscv_vsra_vx_i32m1(vgv, 31, vl);
            vgv = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vgv, vgv_sign, vl), vgv_sign, vl);

            vint32m1_t vdiag = __riscv_vsub_vv_i32m1(__riscv_vadd_vv_i32m1(vp00, vp11, vl),
                                                     __riscv_vadd_vv_i32m1(vp01, vp10, vl), vl);
            vint32m1_t vdiag_sign = __riscv_vsra_vx_i32m1(vdiag, 31, vl);
            vdiag = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vdiag, vdiag_sign, vl), vdiag_sign, vl);

            vint32m1_t vscore = __riscv_vadd_vv_i32m1(vp00, vp01, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vp10, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vp11, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vgh, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vgv, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore,
                                           __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vdiag, m_bridge, vl), vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vscore, 1, vl);
            const vint32m1_t vodd = __riscv_vand_vx_i32m1(vscore, 1, vl);
            const vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
            const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vscore, 0, vl);
            const vbool32_t m_corr = __riscv_vmand_mm_b32(m_neg, m_odd, vl);
            vhalf = __riscv_vadd_vx_i32m1_m(m_corr, vhalf, 1, vl);

            vint32m1_t vout0 = __riscv_vle32_v_i32m1((const int32_t *)(out0 + c), vl);
            vout0 = __riscv_vadd_vv_i32m1(vout0, vscore, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out0 + c), vout0, vl);

            vint32m1_t vout0s = __riscv_vle32_v_i32m1((const int32_t *)(out0 + c + 1), vl);
            vout0s = __riscv_vadd_vv_i32m1(vout0s, vhalf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out0 + c + 1), vout0s, vl);

            vint32m1_t vout1 = __riscv_vle32_v_i32m1((const int32_t *)(out1 + c), vl);
            vout1 = __riscv_vadd_vv_i32m1(vout1, vhalf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out1 + c), vout1, vl);

            vint32m1_t vout1s = __riscv_vle32_v_i32m1((const int32_t *)(out1 + c + 1), vl);
            vout1s = __riscv_vadd_vv_i32m1(vout1s, vscore, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out1 + c + 1), vout1s, vl);

            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int weight = 4;
            if (r == 0 || r == rows - 1) weight -= 1;
            if (c == 0 || c == cols - 1) weight -= 1;
            if (weight < 1) weight = 1;
            output[r * out_stride + c] /= weight;
        }
    }
}
