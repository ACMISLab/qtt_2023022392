/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4477
 * Dataset record id: teacher::codenet_acbbcb8481aa2dbc_variant_b::grounded_direct_v1
 * sample_id: codenet_acbbcb8481aa2dbc_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
unsigned int matrix_block_gcd_accumulate(const unsigned int *src, int rows, int cols, int src_stride, unsigned int *dst, int dst_stride) {
    int br = 0;
    unsigned int sum = 0;

    while (br * 2 + 1 < rows) {
        int bc = 0;
        while (bc * 2 + 1 < cols) {
            int r = br * 2;
            int c = bc * 2;

            unsigned int g = src[r * src_stride + c];
            unsigned int candidates[3];
            candidates[0] = src[r * src_stride + (c + 1)];
            candidates[1] = src[(r + 1) * src_stride + c];
            candidates[2] = src[(r + 1) * src_stride + (c + 1)];

            int k = 0;
            while (k < 3) {
                unsigned int x = candidates[k];
                while (x != 0) {
                    unsigned int rem = g % x;
                    g = x;
                    x = rem;
                }
                k++;
            }

            dst[br * dst_stride + bc] = g;
            sum += g;
            bc++;
        }
        br++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int matrix_block_gcd_accumulate(const unsigned int *src, int rows, int cols, int src_stride, unsigned int *dst,
                                         int dst_stride) {
    if (rows <= 1 || cols <= 1) {
        return 0;
    }

    int block_rows = rows / 2;
    int block_cols = cols / 2;
    if (block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    const uint32_t *src_u = (const uint32_t *)src;
    uint32_t *dst_u = (uint32_t *)dst;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_cols);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vuint32m1_t vsum_acc = vzero;
    ptrdiff_t pair_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(uint32_t);

    for (int br = 0; br < block_rows; ++br) {
        ptrdiff_t r0 = (ptrdiff_t)(br * 2);
        const uint32_t *row0 = src_u + r0 * (ptrdiff_t)src_stride;
        const uint32_t *row1 = src_u + (r0 + 1) * (ptrdiff_t)src_stride;
        uint32_t *dst_row = dst_u + (ptrdiff_t)br * (ptrdiff_t)dst_stride;

        for (int bc = 0; bc < block_cols; bc += (int)vlmax) {
            unsigned int remaining = (unsigned int)(block_cols - bc);
            vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            ptrdiff_t c0 = (ptrdiff_t)bc * 2;
            const uint32_t *p00 = row0 + c0;
            const uint32_t *p01 = row0 + c0 + 1;
            const uint32_t *p10 = row1 + c0;
            const uint32_t *p11 = row1 + c0 + 1;

            vuint32m1_t g = __riscv_vlse32_v_u32m1_m(m_valid, p00, pair_stride, vlmax);
            vuint32m1_t x0 = __riscv_vlse32_v_u32m1_m(m_valid, p01, pair_stride, vlmax);
            vuint32m1_t x1 = __riscv_vlse32_v_u32m1_m(m_valid, p10, pair_stride, vlmax);
            vuint32m1_t x2 = __riscv_vlse32_v_u32m1_m(m_valid, p11, pair_stride, vlmax);

            g = __riscv_vmerge_vvm_u32m1(vzero, g, m_valid, vlmax);
            x0 = __riscv_vmerge_vvm_u32m1(vzero, x0, m_valid, vlmax);
            x1 = __riscv_vmerge_vvm_u32m1(vzero, x1, m_valid, vlmax);
            x2 = __riscv_vmerge_vvm_u32m1(vzero, x2, m_valid, vlmax);

            {
                vuint32m1_t a = g;
                vuint32m1_t b = x0;
                for (int iter = 0; iter < 64; ++iter) {
                    vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0, vlmax);
                    vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(vone, b, mb, vlmax);
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b_safe, vlmax);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vlmax);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vlmax);
                }
                g = a;
            }
            {
                vuint32m1_t a = g;
                vuint32m1_t b = x1;
                for (int iter = 0; iter < 64; ++iter) {
                    vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0, vlmax);
                    vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(vone, b, mb, vlmax);
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b_safe, vlmax);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vlmax);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vlmax);
                }
                g = a;
            }
            {
                vuint32m1_t a = g;
                vuint32m1_t b = x2;
                for (int iter = 0; iter < 64; ++iter) {
                    vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0, vlmax);
                    vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(vone, b, mb, vlmax);
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b_safe, vlmax);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vlmax);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vlmax);
                }
                g = a;
            }

            __riscv_vse32_v_u32m1_m(m_valid, dst_row + bc, g, vlmax);
            vsum_acc = __riscv_vadd_vv_u32m1(vsum_acc, g, vlmax);
        }
    }

    vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(vsum_acc, vzero, vlmax);
    return __riscv_vmv_x_s_u32m1_u32(red);
}
