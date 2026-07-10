/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1555
 * Dataset record id: teacher::codenet_379a5e3d7dbf3646_variant_b::grounded_direct_v1
 * sample_id: codenet_379a5e3d7dbf3646_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long build_block_neighborhood_codes(const char *digits, int rows, int cols, int in_stride, long long *codes, int out_stride)
{
    long long checksum = 0;

    if (!digits || !codes || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        long long *out_row = codes + r * out_stride;
        for (int c = 0; c < cols; ++c) {
            out_row[c] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int br = 1; br < rows - 1; br += 2) {
        int r_end = br + 2;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const char *row_top = digits + (r - 1) * in_stride;
                const char *row_mid = digits + r * in_stride;
                const char *row_bot = digits + (r + 1) * in_stride;
                long long *out_row = codes + r * out_stride;

                for (int c = bc; c < c_end; ++c) {
                    long long packed = 0;

                    for (int dc = -1; dc <= 1; ++dc) {
                        packed = packed * 10 + (long long)(row_top[c + dc] - '0');
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        packed = packed * 10 + (long long)(row_mid[c + dc] - '0');
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        packed = packed * 10 + (long long)(row_bot[c + dc] - '0');
                    }

                    long long cross_sum = 0;
                    cross_sum += (long long)(row_mid[c] - '0');
                    cross_sum += (long long)(row_top[c] - '0');
                    cross_sum += (long long)(row_bot[c] - '0');
                    cross_sum += (long long)(row_mid[c - 1] - '0');
                    cross_sum += (long long)(row_mid[c + 1] - '0');

                    out_row[c] = packed + cross_sum;
                    checksum += out_row[c];
                }
            }
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_block_neighborhood_codes(const char *digits, int rows, int cols, int in_stride, long long *codes, int out_stride)
{
    long long checksum = 0;

    if (!digits || !codes || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        uint64_t *out_row = (uint64_t *)(codes + (long long)r * (long long)out_stride);
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m4((size_t)(cols - c));
            vuint64m4_t z = __riscv_vmv_v_x_u64m4(0, vl);
            __riscv_vse64_v_u64m4(out_row + c, z, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m4();
    const vuint64m1_t vzero64 = __riscv_vmv_v_x_u64m1(0, 1);

    for (int r = 1; r < rows - 1; ++r) {
        const uint8_t *row_top = (const uint8_t *)(digits + (long long)(r - 1) * (long long)in_stride);
        const uint8_t *row_mid = (const uint8_t *)(digits + (long long)r * (long long)in_stride);
        const uint8_t *row_bot = (const uint8_t *)(digits + (long long)(r + 1) * (long long)in_stride);
        uint64_t *out_row = (uint64_t *)(codes + (long long)r * (long long)out_stride);

        vuint64m4_t vsum = __riscv_vmv_v_x_u64m4(0, vlmax);

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e8mf2((size_t)((cols - 1) - c));

            vuint8mf2_t t_m1 = __riscv_vle8_v_u8mf2(row_top + c - 1, vl);
            vuint8mf2_t t_0 = __riscv_vle8_v_u8mf2(row_top + c, vl);
            vuint8mf2_t t_p1 = __riscv_vle8_v_u8mf2(row_top + c + 1, vl);
            vuint8mf2_t m_m1 = __riscv_vle8_v_u8mf2(row_mid + c - 1, vl);
            vuint8mf2_t m_0 = __riscv_vle8_v_u8mf2(row_mid + c, vl);
            vuint8mf2_t m_p1 = __riscv_vle8_v_u8mf2(row_mid + c + 1, vl);
            vuint8mf2_t b_m1 = __riscv_vle8_v_u8mf2(row_bot + c - 1, vl);
            vuint8mf2_t b_0 = __riscv_vle8_v_u8mf2(row_bot + c, vl);
            vuint8mf2_t b_p1 = __riscv_vle8_v_u8mf2(row_bot + c + 1, vl);

            t_m1 = __riscv_vsub_vx_u8mf2(t_m1, (uint8_t)'0', vl);
            t_0 = __riscv_vsub_vx_u8mf2(t_0, (uint8_t)'0', vl);
            t_p1 = __riscv_vsub_vx_u8mf2(t_p1, (uint8_t)'0', vl);
            m_m1 = __riscv_vsub_vx_u8mf2(m_m1, (uint8_t)'0', vl);
            m_0 = __riscv_vsub_vx_u8mf2(m_0, (uint8_t)'0', vl);
            m_p1 = __riscv_vsub_vx_u8mf2(m_p1, (uint8_t)'0', vl);
            b_m1 = __riscv_vsub_vx_u8mf2(b_m1, (uint8_t)'0', vl);
            b_0 = __riscv_vsub_vx_u8mf2(b_0, (uint8_t)'0', vl);
            b_p1 = __riscv_vsub_vx_u8mf2(b_p1, (uint8_t)'0', vl);

            vuint32m2_t d0 = WIDEN_U8MF2_TO_U32M2(t_m1, vl);
            vuint32m2_t d1 = WIDEN_U8MF2_TO_U32M2(t_0, vl);
            vuint32m2_t d2 = WIDEN_U8MF2_TO_U32M2(t_p1, vl);
            vuint32m2_t d3 = WIDEN_U8MF2_TO_U32M2(m_m1, vl);
            vuint32m2_t d4 = WIDEN_U8MF2_TO_U32M2(m_0, vl);
            vuint32m2_t d5 = WIDEN_U8MF2_TO_U32M2(m_p1, vl);
            vuint32m2_t d6 = WIDEN_U8MF2_TO_U32M2(b_m1, vl);
            vuint32m2_t d7 = WIDEN_U8MF2_TO_U32M2(b_0, vl);
            vuint32m2_t d8 = WIDEN_U8MF2_TO_U32M2(b_p1, vl);

            vuint32m2_t packed = d0;
            packed = __riscv_vmul_vx_u32m2(packed, 10, vl);
            packed = __riscv_vadd_vv_u32m2(packed, d1, vl);
            packed = __riscv_vmul_vx_u32m2(packed, 10, vl);
            packed = __riscv_vadd_vv_u32m2(packed, d2, vl);
            packed = __riscv_vmul_vx_u32m2(packed, 10, vl);
            packed = __riscv_vadd_vv_u32m2(packed, d3, vl);
            packed = __riscv_vmul_vx_u32m2(packed, 10, vl);
            packed = __riscv_vadd_vv_u32m2(packed, d4, vl);
            packed = __riscv_vmul_vx_u32m2(packed, 10, vl);
            packed = __riscv_vadd_vv_u32m2(packed, d5, vl);
            packed = __riscv_vmul_vx_u32m2(packed, 10, vl);
            packed = __riscv_vadd_vv_u32m2(packed, d6, vl);
            packed = __riscv_vmul_vx_u32m2(packed, 10, vl);
            packed = __riscv_vadd_vv_u32m2(packed, d7, vl);
            packed = __riscv_vmul_vx_u32m2(packed, 10, vl);
            packed = __riscv_vadd_vv_u32m2(packed, d8, vl);

            vuint32m2_t cross_sum = __riscv_vadd_vv_u32m2(d4, d1, vl);
            cross_sum = __riscv_vadd_vv_u32m2(cross_sum, d7, vl);
            cross_sum = __riscv_vadd_vv_u32m2(cross_sum, d3, vl);
            cross_sum = __riscv_vadd_vv_u32m2(cross_sum, d5, vl);

            vuint32m2_t out32 = __riscv_vadd_vv_u32m2(packed, cross_sum, vl);
            vuint64m4_t out64 = __riscv_vwaddu_vx_u64m4(out32, 0, vl);

            __riscv_vse64_v_u64m4(out_row + c, out64, vl);
            vsum = __riscv_vadd_vv_u64m4_tu(vsum, vsum, out64, vl);

            c += (int)vl;
        }

        vuint64m1_t row_sum = __riscv_vredsum_vs_u64m4_u64m1(vsum, vzero64, vlmax);
        checksum += (long long)__riscv_vmv_x_s_u64m1_u64(row_sum);
    }

    return checksum;
}
