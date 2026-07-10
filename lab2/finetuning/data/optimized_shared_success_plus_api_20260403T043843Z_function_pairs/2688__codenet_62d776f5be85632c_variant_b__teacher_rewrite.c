/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2688
 * Dataset record id: teacher::codenet_62d776f5be85632c_variant_b::grounded_direct_v1
 * sample_id: codenet_62d776f5be85632c_variant_b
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
unsigned char matrix_block_hash(const unsigned char *mat, int rows, int cols, int stride)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    unsigned int hash = 0;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            unsigned int block_sum = 0;
            int r = br;
            int r_end = br + 2;
            if (r_end > rows) {
                r_end = rows;
            }

            while (r < r_end) {
                int c = bc;
                int c_end = bc + 2;
                if (c_end > cols) {
                    c_end = cols;
                }

                while (c < c_end) {
                    block_sum += mat[r * stride + c];
                    c++;
                }
                r++;
            }

            hash = (hash + ((block_sum ^ ((unsigned int)(br + 1) * 13u + (unsigned int)(bc + 1) * 29u)) & 0xffu)) & 0xffu;
            bc += 2;
        }
        br += 2;
    }

    return (unsigned char)((hash * 17u + 31u) & 0xffu);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned char matrix_block_hash(const unsigned char *mat, int rows, int cols, int stride)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    uint32_t scalar_extra = 0u;
    int row0_buf[cols];
    int row1_buf[cols];

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int br = 0; br < rows; br += 2) {
        const unsigned char *row0_src = mat + (ptrdiff_t)br * (ptrdiff_t)stride;
        for (int c = 0; c < cols; ++c) {
            row0_buf[c] = (int)row0_src[c];
        }

        int have_row1 = (br + 1 < rows);
        if (have_row1) {
            const unsigned char *row1_src = mat + (ptrdiff_t)(br + 1) * (ptrdiff_t)stride;
            for (int c = 0; c < cols; ++c) {
                row1_buf[c] = (int)row1_src[c];
            }
        }

        uint32_t row_term = (uint32_t)(br + 1) * 13u;
        int pair_count = cols / 2;
        int i = 0;
        while (i < pair_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - i));
            long byte_stride = (long)(2 * (int)sizeof(int));

            const uint32_t *r0 = (const uint32_t *)(row0_buf + 2 * i);
            vuint32m1_t e0 = __riscv_vlse32_v_u32m1(r0, byte_stride, vl);
            vuint32m1_t o0 = __riscv_vlse32_v_u32m1(r0 + 1, byte_stride, vl);
            vuint32m1_t sumv = __riscv_vadd_vv_u32m1(e0, o0, vl);

            if (have_row1) {
                const uint32_t *r1 = (const uint32_t *)(row1_buf + 2 * i);
                vuint32m1_t e1 = __riscv_vlse32_v_u32m1(r1, byte_stride, vl);
                vuint32m1_t o1 = __riscv_vlse32_v_u32m1(r1 + 1, byte_stride, vl);
                sumv = __riscv_vadd_vv_u32m1(sumv, e1, vl);
                sumv = __riscv_vadd_vv_u32m1(sumv, o1, vl);
            }

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vpair = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t vbc1 = __riscv_vmul_vx_u32m1(vpair, 2u, vl);
            vbc1 = __riscv_vadd_vx_u32m1(vbc1, 1u, vl);

            vuint32m1_t vmix = __riscv_vmul_vx_u32m1(vbc1, 29u, vl);
            vmix = __riscv_vadd_vx_u32m1(vmix, row_term, vl);

            vuint32m1_t vxor = __riscv_vxor_vv_u32m1(sumv, vmix, vl);
            vuint32m1_t vcontrib = __riscv_vand_vx_u32m1(vxor, 0xffu, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, vcontrib, vl);

            i += (int)vl;
        }

        if ((cols & 1) != 0) {
            int bc = cols - 1;
            uint32_t block_sum = (uint32_t)row0_buf[bc];
            if (have_row1) {
                block_sum += (uint32_t)row1_buf[bc];
            }
            uint32_t mix = row_term + (uint32_t)(bc + 1) * 29u;
            scalar_extra += (block_sum ^ mix) & 0xffu;
        }
    }

    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    uint32_t sum = __riscv_vmv_x_s_u32m1_u32(vsum);

    uint32_t hash = (sum + scalar_extra) & 0xffu;
    return (unsigned char)((hash * 17u + 31u) & 0xffu);
}
