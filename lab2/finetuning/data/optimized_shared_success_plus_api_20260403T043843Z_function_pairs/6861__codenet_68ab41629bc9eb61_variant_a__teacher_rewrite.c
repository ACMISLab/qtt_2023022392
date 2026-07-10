/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6861
 * Dataset record id: teacher::codenet_68ab41629bc9eb61_variant_a::grounded_direct_v1
 * sample_id: codenet_68ab41629bc9eb61_variant_a
 * split: val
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
int fill_connected_stride(char *line, int n, int start, int stride, char target, char mark) {
    if (!line || n <= 0 || stride <= 0 || start < 0 || start >= n) return 0;
    if (target == mark || line[start] != target) return 0;

    line[start] = mark;
    int filled = 1;
    int changed = 1;

    while (changed) {
        changed = 0;
        for (int i = 0; i < n; i += stride) {
            if (line[i] != target) continue;

            int linked = 0;
            if (i - stride >= 0 && line[i - stride] == mark) linked = 1;
            if (i + stride < n && line[i + stride] == mark) linked = 1;

            if (linked) {
                line[i] = mark;
                ++filled;
                changed = 1;
            }
        }
    }

    return filled;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_connected_stride(char *line, int n, int start, int stride, char target, char mark)
{
    if (!line || n <= 0 || stride <= 0 || start < 0 || start >= n) return 0;
    if (target == mark || line[start] != target) return 0;

    line[start] = mark;
    int filled = 1;
    int changed = 1;

    const uint8_t target_u = (uint8_t)(unsigned char)target;
    const uint8_t mark_u = (uint8_t)(unsigned char)mark;
    const int count = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride;

    while (changed) {
        changed = 0;

        if (count > 1) {
            int i0 = 0;
            if ((uint8_t)(unsigned char)line[i0] == target_u && (uint8_t)(unsigned char)line[i0 + stride] == mark_u) {
                line[i0] = mark;
                ++filled;
                changed = 1;
            }

            int ilast = (count - 1) * stride;
            if ((uint8_t)(unsigned char)line[ilast] == target_u && (uint8_t)(unsigned char)line[ilast - stride] == mark_u) {
                line[ilast] = mark;
                ++filled;
                changed = 1;
            }
        }

        if (count > 2) {
            int pos = 1;
            const int end_pos = count - 1;
            vuint8m1_t vmark = __riscv_vmv_v_x_u8m1(mark_u, __riscv_vsetvlmax_e8m1());

            while (pos < end_pos) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(end_pos - pos));
                uint8_t *cur_ptr = (uint8_t *)line + (ptrdiff_t)pos * byte_stride;

                vuint8m1_t vcur = __riscv_vlse8_v_u8m1(cur_ptr, byte_stride, vl);
                vuint8m1_t vprev = __riscv_vlse8_v_u8m1(cur_ptr - byte_stride, byte_stride, vl);
                vuint8m1_t vnext = __riscv_vlse8_v_u8m1(cur_ptr + byte_stride, byte_stride, vl);

                vbool8_t m_target = __riscv_vmseq_vx_u8m1_b8(vcur, target_u, vl);
                vbool8_t m_prev = __riscv_vmseq_vx_u8m1_b8(vprev, mark_u, vl);
                vbool8_t m_next = __riscv_vmseq_vx_u8m1_b8(vnext, mark_u, vl);
                vbool8_t m_link = __riscv_vmor_mm_b8(m_prev, m_next, vl);
                vbool8_t m_new = __riscv_vmand_mm_b8(m_target, m_link, vl);

                __riscv_vsse8_v_u8m1_m(m_new, cur_ptr, byte_stride, vmark, vl);

                unsigned long added = __riscv_vcpop_m_b8(m_new, vl);
                if (added) {
                    filled += (int)added;
                    changed = 1;
                }

                pos += (int)vl;
            }
        }
    }

    return filled;
}
