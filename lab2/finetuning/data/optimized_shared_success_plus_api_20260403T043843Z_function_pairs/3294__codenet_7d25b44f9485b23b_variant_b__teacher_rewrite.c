/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3294
 * Dataset record id: teacher::codenet_7d25b44f9485b23b_variant_b::grounded_direct_v1
 * sample_id: codenet_7d25b44f9485b23b_variant_b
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
int compute_balloon_density_map(const char *grid, int rows, int cols, int stride, int *density) {
    if (grid == 0 || density == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int cnt[5] = {0, 0, 0, 0, 0};

            for (int br = r - 1; br <= r + 1; ++br) {
                if (br < 0 || br >= rows) {
                    continue;
                }
                for (int bc = c - 1; bc <= c + 1; ++bc) {
                    if (bc < 0 || bc >= cols) {
                        continue;
                    }

                    char ch = *(grid + br * stride + bc);
                    if (ch == 'b') {
                        cnt[0]++;
                    } else if (ch == 'a') {
                        cnt[1]++;
                    } else if (ch == 'l') {
                        cnt[2]++;
                    } else if (ch == 'o') {
                        cnt[3]++;
                    } else if (ch == 'n') {
                        cnt[4]++;
                    }
                }
            }

            int formed = cnt[0];
            if (cnt[1] < formed) formed = cnt[1];
            if (cnt[2] / 2 < formed) formed = cnt[2] / 2;
            if (cnt[3] / 2 < formed) formed = cnt[3] / 2;
            if (cnt[4] < formed) formed = cnt[4];

            density[r * cols + c] = formed;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_balloon_density_map(const char *grid, int rows, int cols, int stride, int *density)
{
    if (grid == 0 || density == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int cntb = 0, cnta = 0, cntl = 0, cnto = 0, cntn = 0;
                for (int br = r - 1; br <= r + 1; ++br) {
                    if ((unsigned)br >= (unsigned)rows) continue;
                    const char *gr = grid + br * stride;
                    for (int bc = c - 1; bc <= c + 1; ++bc) {
                        if ((unsigned)bc >= (unsigned)cols) continue;
                        char ch = gr[bc];
                        if (ch == 'b') cntb++;
                        else if (ch == 'a') cnta++;
                        else if (ch == 'l') cntl++;
                        else if (ch == 'o') cnto++;
                        else if (ch == 'n') cntn++;
                    }
                }
                int formed = cntb;
                if (cnta < formed) formed = cnta;
                int t = cntl >> 1;
                if (t < formed) formed = t;
                t = cnto >> 1;
                if (t < formed) formed = t;
                if (cntn < formed) formed = cntn;
                density[r * cols + c] = formed;
            }
        }
        return 0;
    }

    // Top row (r=0) scalar.
    for (int c = 0; c < cols; ++c) {
        int cntb = 0, cnta = 0, cntl = 0, cnto = 0, cntn = 0;
        for (int br = -1; br <= 1; ++br) {
            int rr = br;
            if ((unsigned)rr >= (unsigned)rows) continue;
            const char *gr = grid + rr * stride;
            for (int bc = c - 1; bc <= c + 1; ++bc) {
                if ((unsigned)bc >= (unsigned)cols) continue;
                char ch = gr[bc];
                if (ch == 'b') cntb++;
                else if (ch == 'a') cnta++;
                else if (ch == 'l') cntl++;
                else if (ch == 'o') cnto++;
                else if (ch == 'n') cntn++;
            }
        }
        int formed = cntb;
        if (cnta < formed) formed = cnta;
        int t = cntl >> 1;
        if (t < formed) formed = t;
        t = cnto >> 1;
        if (t < formed) formed = t;
        if (cntn < formed) formed = cntn;
        density[c] = formed;
    }

    // Interior rows.
    for (int r = 1; r < rows - 1; ++r) {
        // Left border column (c=0) scalar.
        {
            int c = 0;
            int cntb = 0, cnta = 0, cntl = 0, cnto = 0, cntn = 0;
            for (int br = r - 1; br <= r + 1; ++br) {
                const char *gr = grid + br * stride;
                for (int bc = c - 1; bc <= c + 1; ++bc) {
                    if ((unsigned)bc >= (unsigned)cols) continue;
                    char ch = gr[bc];
                    if (ch == 'b') cntb++;
                    else if (ch == 'a') cnta++;
                    else if (ch == 'l') cntl++;
                    else if (ch == 'o') cnto++;
                    else if (ch == 'n') cntn++;
                }
            }
            int formed = cntb;
            if (cnta < formed) formed = cnta;
            int t = cntl >> 1;
            if (t < formed) formed = t;
            t = cnto >> 1;
            if (t < formed) formed = t;
            if (cntn < formed) formed = cntn;
            density[r * cols] = formed;
        }

        const uint8_t *row0 = (const uint8_t *)(grid + (size_t)(r - 1) * (size_t)stride);
        const uint8_t *row1 = (const uint8_t *)(grid + (size_t)r * (size_t)stride);
        const uint8_t *row2 = (const uint8_t *)(grid + (size_t)(r + 1) * (size_t)stride);

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - 1 - c));
            const vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);

            vuint8m1_t cntb = vzero;
            vuint8m1_t cnta = vzero;
            vuint8m1_t cntl = vzero;
            vuint8m1_t cnto = vzero;
            vuint8m1_t cntn = vzero;

            const uint8_t *p0 = row0 + (size_t)c - 1;
            const uint8_t *p1 = row1 + (size_t)c - 1;
            const uint8_t *p2 = row2 + (size_t)c - 1;

            vuint8m1_t v00 = __riscv_vle8_v_u8m1(p0, vl);
            vuint8m1_t v01 = __riscv_vle8_v_u8m1(p0 + 1, vl);
            vuint8m1_t v02 = __riscv_vle8_v_u8m1(p0 + 2, vl);
            vuint8m1_t v10 = __riscv_vle8_v_u8m1(p1, vl);
            vuint8m1_t v11 = __riscv_vle8_v_u8m1(p1 + 1, vl);
            vuint8m1_t v12 = __riscv_vle8_v_u8m1(p1 + 2, vl);
            vuint8m1_t v20 = __riscv_vle8_v_u8m1(p2, vl);
            vuint8m1_t v21 = __riscv_vle8_v_u8m1(p2 + 1, vl);
            vuint8m1_t v22 = __riscv_vle8_v_u8m1(p2 + 2, vl);

            vbool8_t m;
#define ACCUM(VV)                                                                          \
            do {                                                                            \
                m = __riscv_vmseq_vx_u8m1_b8((VV), (uint8_t)'b', vl);                        \
                cntb = __riscv_vadd_vv_u8m1(cntb, __riscv_vmerge_vxm_u8m1(vzero, 1, m, vl),  \
                                            vl);                                           \
                m = __riscv_vmseq_vx_u8m1_b8((VV), (uint8_t)'a', vl);                        \
                cnta = __riscv_vadd_vv_u8m1(cnta, __riscv_vmerge_vxm_u8m1(vzero, 1, m, vl),  \
                                            vl);                                           \
                m = __riscv_vmseq_vx_u8m1_b8((VV), (uint8_t)'l', vl);                        \
                cntl = __riscv_vadd_vv_u8m1(cntl, __riscv_vmerge_vxm_u8m1(vzero, 1, m, vl),  \
                                            vl);                                           \
                m = __riscv_vmseq_vx_u8m1_b8((VV), (uint8_t)'o', vl);                        \
                cnto = __riscv_vadd_vv_u8m1(cnto, __riscv_vmerge_vxm_u8m1(vzero, 1, m, vl),  \
                                            vl);                                           \
                m = __riscv_vmseq_vx_u8m1_b8((VV), (uint8_t)'n', vl);                        \
                cntn = __riscv_vadd_vv_u8m1(cntn, __riscv_vmerge_vxm_u8m1(vzero, 1, m, vl),  \
                                            vl);                                           \
            } while (0)

            ACCUM(v00);
            ACCUM(v01);
            ACCUM(v02);
            ACCUM(v10);
            ACCUM(v11);
            ACCUM(v12);
            ACCUM(v20);
            ACCUM(v21);
            ACCUM(v22);
#undef ACCUM

            vuint8m1_t formed = __riscv_vminu_vv_u8m1(cntb, cnta, vl);
            formed = __riscv_vminu_vv_u8m1(formed, __riscv_vsrl_vx_u8m1(cntl, 1, vl), vl);
            formed = __riscv_vminu_vv_u8m1(formed, __riscv_vsrl_vx_u8m1(cnto, 1, vl), vl);
            formed = __riscv_vminu_vv_u8m1(formed, cntn, vl);

            vuint32m4_t formed32 = __riscv_vzext_vf4_u32m4(formed, vl);
            __riscv_vse32_v_u32m4((uint32_t *)(density + r * cols + c), formed32, vl);
            c += (int)vl;
        }

        // Right border column (c=cols-1) scalar.
        {
            int c2 = cols - 1;
            int cntb = 0, cnta = 0, cntl = 0, cnto = 0, cntn = 0;
            for (int br = r - 1; br <= r + 1; ++br) {
                const char *gr = grid + br * stride;
                for (int bc = c2 - 1; bc <= c2 + 1; ++bc) {
                    if ((unsigned)bc >= (unsigned)cols) continue;
                    char ch = gr[bc];
                    if (ch == 'b') cntb++;
                    else if (ch == 'a') cnta++;
                    else if (ch == 'l') cntl++;
                    else if (ch == 'o') cnto++;
                    else if (ch == 'n') cntn++;
                }
            }
            int formed = cntb;
            if (cnta < formed) formed = cnta;
            int t = cntl >> 1;
            if (t < formed) formed = t;
            t = cnto >> 1;
            if (t < formed) formed = t;
            if (cntn < formed) formed = cntn;
            density[r * cols + c2] = formed;
        }
    }

    // Bottom row (r=rows-1) scalar.
    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int cntb = 0, cnta = 0, cntl = 0, cnto = 0, cntn = 0;
            for (int br = r - 1; br <= r + 1; ++br) {
                if ((unsigned)br >= (unsigned)rows) continue;
                const char *gr = grid + br * stride;
                for (int bc = c - 1; bc <= c + 1; ++bc) {
                    if ((unsigned)bc >= (unsigned)cols) continue;
                    char ch = gr[bc];
                    if (ch == 'b') cntb++;
                    else if (ch == 'a') cnta++;
                    else if (ch == 'l') cntl++;
                    else if (ch == 'o') cnto++;
                    else if (ch == 'n') cntn++;
                }
            }
            int formed = cntb;
            if (cnta < formed) formed = cnta;
            int t = cntl >> 1;
            if (t < formed) formed = t;
            t = cnto >> 1;
            if (t < formed) formed = t;
            if (cntn < formed) formed = cntn;
            density[r * cols + c] = formed;
        }
    }

    return 0;
}
