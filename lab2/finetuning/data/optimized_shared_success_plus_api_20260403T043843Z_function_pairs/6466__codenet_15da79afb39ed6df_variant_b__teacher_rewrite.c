/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6466
 * Dataset record id: teacher::codenet_15da79afb39ed6df_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_15da79afb39ed6df_variant_b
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
int analyze_word_grid(const char *grid, int rows, int cols, int stride, int *neighbor_upper, int out_stride)
{
    if (!grid || !neighbor_upper || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols)
        return -1;

    int all_non_lower = 1;

    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            char center = grid[r * stride + c];
            if (center >= 'a' && center <= 'z')
                all_non_lower = 0;

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr)
            {
                int rr = r + dr;
                if (rr < 0 || rr >= rows)
                    continue;

                for (int dc = -1; dc <= 1; ++dc)
                {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols)
                        continue;

                    char ch = grid[rr * stride + cc];
                    if (ch >= 'A' && ch <= 'Z')
                        sum += (dr == 0 && dc == 0) ? 2 : 1;
                }
            }

            neighbor_upper[r * out_stride + c] = sum;
        }
    }

    return all_non_lower;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_word_grid(const char *grid, int rows, int cols, int stride, int *neighbor_upper, int out_stride)
{
    if (!grid || !neighbor_upper || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols)
        return -1;

    int all_non_lower = 1;

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                char center = grid[r * stride + c];
                if (center >= 'a' && center <= 'z') all_non_lower = 0;

                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) continue;
                        char ch = grid[rr * stride + cc];
                        if (ch >= 'A' && ch <= 'Z') sum += (dr == 0 && dc == 0) ? 2 : 1;
                    }
                }
                neighbor_upper[r * out_stride + c] = sum;
            }
            continue;
        }

        for (int edge = 0; edge < 2; ++edge) {
            int c = edge ? (cols - 1) : 0;
            char center = grid[r * stride + c];
            if (center >= 'a' && center <= 'z') all_non_lower = 0;

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;
                    char ch = grid[rr * stride + cc];
                    if (ch >= 'A' && ch <= 'Z') sum += (dr == 0 && dc == 0) ? 2 : 1;
                }
            }
            neighbor_upper[r * out_stride + c] = sum;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));

            const uint8_t *row_m1 = (const uint8_t *)(grid + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride + c);
            const uint8_t *row_0 = (const uint8_t *)(grid + (ptrdiff_t)r * (ptrdiff_t)stride + c);
            const uint8_t *row_p1 = (const uint8_t *)(grid + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride + c);

            vuint8m1_t m1_l = __riscv_vle8_v_u8m1(row_m1 - 1, vl);
            vuint8m1_t m1_c = __riscv_vle8_v_u8m1(row_m1, vl);
            vuint8m1_t m1_r = __riscv_vle8_v_u8m1(row_m1 + 1, vl);

            vuint8m1_t r0_l = __riscv_vle8_v_u8m1(row_0 - 1, vl);
            vuint8m1_t r0_c = __riscv_vle8_v_u8m1(row_0, vl);
            vuint8m1_t r0_r = __riscv_vle8_v_u8m1(row_0 + 1, vl);

            vuint8m1_t p1_l = __riscv_vle8_v_u8m1(row_p1 - 1, vl);
            vuint8m1_t p1_c = __riscv_vle8_v_u8m1(row_p1, vl);
            vuint8m1_t p1_r = __riscv_vle8_v_u8m1(row_p1 + 1, vl);

            vbool8_t m_lower;
            {
                vbool8_t lt_a = __riscv_vmsltu_vx_u8m1_b8(r0_c, (uint8_t)'a', vl);
                vbool8_t ge_a = __riscv_vmnot_m_b8(lt_a, vl);
                vbool8_t lt_z1 = __riscv_vmsltu_vx_u8m1_b8(r0_c, (uint8_t)('z' + 1), vl);
                m_lower = __riscv_vmand_mm_b8(ge_a, lt_z1, vl);
            }
            if (all_non_lower && __riscv_vcpop_m_b8(m_lower, vl) != 0) all_non_lower = 0;

            vint32m4_t sum = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);

            vbool8_t geA, ltZ1, mask;

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(m1_l, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(m1_l, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 1, mask, vl), vl);

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(m1_c, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(m1_c, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 1, mask, vl), vl);

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(m1_r, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(m1_r, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 1, mask, vl), vl);

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(r0_l, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(r0_l, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 1, mask, vl), vl);

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(r0_c, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(r0_c, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 2, mask, vl), vl);

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(r0_r, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(r0_r, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 1, mask, vl), vl);

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(p1_l, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(p1_l, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 1, mask, vl), vl);

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(p1_c, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(p1_c, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 1, mask, vl), vl);

            ltZ1 = __riscv_vmsltu_vx_u8m1_b8(p1_r, (uint8_t)('Z' + 1), vl);
            geA = __riscv_vmnot_m_b8(__riscv_vmsltu_vx_u8m1_b8(p1_r, (uint8_t)'A', vl), vl);
            mask = __riscv_vmand_mm_b8(geA, ltZ1, vl);
            sum = __riscv_vadd_vv_i32m4(sum, __riscv_vmerge_vxm_i32m4(vzero, 1, mask, vl), vl);

            __riscv_vse32_v_i32m4((int32_t *)(neighbor_upper + r * out_stride + c), sum, vl);
            c += (int)vl;
        }
    }

    return all_non_lower;
}
