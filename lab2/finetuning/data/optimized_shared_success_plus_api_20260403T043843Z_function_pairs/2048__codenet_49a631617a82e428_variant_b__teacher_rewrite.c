/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2048
 * Dataset record id: teacher::codenet_49a631617a82e428_variant_b::grounded_direct_v1
 * sample_id: codenet_49a631617a82e428_variant_b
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
int first_unique_3x3_center(const unsigned char *matrix, int rows, int cols, int stride)
{
    int histogram[2296];
    int i;
    int r;
    int c;

    if (!matrix || rows < 3 || cols < 3 || stride < cols)
        return -1;

    for (i = 0; i < 2296; ++i)
        histogram[i] = 0;

    for (r = 1; r < rows - 1; ++r) {
        const unsigned char *row0 = matrix + (r - 1) * stride;
        const unsigned char *row1 = matrix + r * stride;
        const unsigned char *row2 = matrix + (r + 1) * stride;

        for (c = 1; c < cols - 1; ++c) {
            int sum = row0[c - 1] + row0[c] + row0[c + 1]
                    + row1[c - 1] + row1[c] + row1[c + 1]
                    + row2[c - 1] + row2[c] + row2[c + 1];
            histogram[sum] += 1;
        }
    }

    for (r = 1; r < rows - 1; ++r) {
        const unsigned char *row0 = matrix + (r - 1) * stride;
        const unsigned char *row1 = matrix + r * stride;
        const unsigned char *row2 = matrix + (r + 1) * stride;

        for (c = 1; c < cols - 1; ++c) {
            int sum = row0[c - 1] + row0[c] + row0[c + 1]
                    + row1[c - 1] + row1[c] + row1[c + 1]
                    + row2[c - 1] + row2[c] + row2[c + 1];
            if (histogram[sum] == 1)
                return r * cols + c;
        }
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int first_unique_3x3_center(const unsigned char *matrix, int rows, int cols, int stride)
{
    int histogram[2296];

    if (!matrix || rows < 3 || cols < 3 || stride < cols)
        return -1;

    for (int i = 0; i < 2296; ++i)
        histogram[i] = 0;

    for (int r = 1; r < rows - 1; ++r) {
        const unsigned char *row0 = matrix + (r - 1) * stride;
        const unsigned char *row1 = matrix + r * stride;
        const unsigned char *row2 = matrix + (r + 1) * stride;

        for (int c = 1; c < cols - 1; ++c) {
            int sum = row0[c - 1] + row0[c] + row0[c + 1] + row1[c - 1] + row1[c] + row1[c + 1] +
                      row2[c - 1] + row2[c] + row2[c + 1];
            histogram[sum] += 1;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        const unsigned char *row0 = matrix + (r - 1) * stride;
        const unsigned char *row1 = matrix + r * stride;
        const unsigned char *row2 = matrix + (r + 1) * stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vuint8mf4_t r0m1 = __riscv_vle8_v_u8mf4(row0 + c - 1, vl);
            vuint8mf4_t r00 = __riscv_vle8_v_u8mf4(row0 + c, vl);
            vuint8mf4_t r0p1 = __riscv_vle8_v_u8mf4(row0 + c + 1, vl);
            vuint8mf4_t r1m1 = __riscv_vle8_v_u8mf4(row1 + c - 1, vl);
            vuint8mf4_t r10 = __riscv_vle8_v_u8mf4(row1 + c, vl);
            vuint8mf4_t r1p1 = __riscv_vle8_v_u8mf4(row1 + c + 1, vl);
            vuint8mf4_t r2m1 = __riscv_vle8_v_u8mf4(row2 + c - 1, vl);
            vuint8mf4_t r20 = __riscv_vle8_v_u8mf4(row2 + c, vl);
            vuint8mf4_t r2p1 = __riscv_vle8_v_u8mf4(row2 + c + 1, vl);

            vuint16mf2_t sum16 = __riscv_vwaddu_vv_u16mf2(r0m1, r00, vl);
            sum16 = __riscv_vwaddu_wv_u16mf2(sum16, r0p1, vl);
            sum16 = __riscv_vwaddu_wv_u16mf2(sum16, r1m1, vl);
            sum16 = __riscv_vwaddu_wv_u16mf2(sum16, r10, vl);
            sum16 = __riscv_vwaddu_wv_u16mf2(sum16, r1p1, vl);
            sum16 = __riscv_vwaddu_wv_u16mf2(sum16, r2m1, vl);
            sum16 = __riscv_vwaddu_wv_u16mf2(sum16, r20, vl);
            sum16 = __riscv_vwaddu_wv_u16mf2(sum16, r2p1, vl);

            vuint32m1_t idx = __riscv_vwmulu_vx_u32m1(sum16, 4, vl);
            vint32m1_t vcnt = __riscv_vluxei32_v_i32m1((const int32_t *)histogram, idx, vl);
            vbool32_t m_unique = __riscv_vmseq_vx_i32m1_b32(vcnt, 1, vl);

            long first = __riscv_vfirst_m_b32(m_unique, vl);
            if (first >= 0) {
                return r * cols + (c + (int)first);
            }

            c += (int)vl;
        }
    }

    return -1;
}
