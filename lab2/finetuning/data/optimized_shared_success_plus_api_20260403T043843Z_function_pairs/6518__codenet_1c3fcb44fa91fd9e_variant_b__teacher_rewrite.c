/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6518
 * Dataset record id: teacher::codenet_1c3fcb44fa91fd9e_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1c3fcb44fa91fd9e_variant_b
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
void median3x3_u8(const unsigned char *src, unsigned char *dst, int rows, int cols, int stride) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int window[9];
            int k = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0) rr = 0;
                else if (rr >= rows) rr = rows - 1;

                const unsigned char *row_ptr = src + rr * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0) cc = 0;
                    else if (cc >= cols) cc = cols - 1;
                    window[k++] = (int)row_ptr[cc];
                }
            }

            for (int i = 1; i < 9; ++i) {
                int x = window[i];
                int j = i - 1;
                while (j >= 0 && window[j] > x) {
                    window[j + 1] = window[j];
                    --j;
                }
                window[j + 1] = x;
            }

            dst[r * stride + c] = (unsigned char)window[4];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void median3x3_u8(const unsigned char *src, unsigned char *dst, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int rr0 = r - 1;
        int rr1 = r;
        int rr2 = r + 1;
        if (rr0 < 0) rr0 = 0;
        if (rr2 >= rows) rr2 = rows - 1;

        const unsigned char *p0 = src + rr0 * stride;
        const unsigned char *p1 = src + rr1 * stride;
        const unsigned char *p2 = src + rr2 * stride;
        unsigned char *out = dst + rr1 * stride;

        unsigned char row0[cols + 2];
        unsigned char row1[cols + 2];
        unsigned char row2[cols + 2];

        row0[0] = p0[0];
        row1[0] = p1[0];
        row2[0] = p2[0];
        for (int c = 0; c < cols; ++c) {
            row0[c + 1] = p0[c];
            row1[c + 1] = p1[c];
            row2[c + 1] = p2[c];
        }
        row0[cols + 1] = p0[cols - 1];
        row1[cols + 1] = p1[cols - 1];
        row2[cols + 1] = p2[cols - 1];

        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));

            vuint8m1_t v0 = __riscv_vle8_v_u8m1((const uint8_t *)(row0 + c), vl);
            vuint8m1_t v1 = __riscv_vle8_v_u8m1((const uint8_t *)(row0 + c + 1), vl);
            vuint8m1_t v2 = __riscv_vle8_v_u8m1((const uint8_t *)(row0 + c + 2), vl);
            vuint8m1_t v3 = __riscv_vle8_v_u8m1((const uint8_t *)(row1 + c), vl);
            vuint8m1_t v4 = __riscv_vle8_v_u8m1((const uint8_t *)(row1 + c + 1), vl);
            vuint8m1_t v5 = __riscv_vle8_v_u8m1((const uint8_t *)(row1 + c + 2), vl);
            vuint8m1_t v6 = __riscv_vle8_v_u8m1((const uint8_t *)(row2 + c), vl);
            vuint8m1_t v7 = __riscv_vle8_v_u8m1((const uint8_t *)(row2 + c + 1), vl);
            vuint8m1_t v8 = __riscv_vle8_v_u8m1((const uint8_t *)(row2 + c + 2), vl);

            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v1, v2, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v1, v2, vl);
                v1 = tmin;
                v2 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v4, v5, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v4, v5, vl);
                v4 = tmin;
                v5 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v7, v8, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v7, v8, vl);
                v7 = tmin;
                v8 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v0, v1, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v0, v1, vl);
                v0 = tmin;
                v1 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v3, v4, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v3, v4, vl);
                v3 = tmin;
                v4 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v6, v7, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v6, v7, vl);
                v6 = tmin;
                v7 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v1, v2, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v1, v2, vl);
                v1 = tmin;
                v2 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v4, v5, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v4, v5, vl);
                v4 = tmin;
                v5 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v7, v8, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v7, v8, vl);
                v7 = tmin;
                v8 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v0, v3, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v0, v3, vl);
                v0 = tmin;
                v3 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v5, v8, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v5, v8, vl);
                v5 = tmin;
                v8 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v4, v7, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v4, v7, vl);
                v4 = tmin;
                v7 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v3, v6, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v3, v6, vl);
                v3 = tmin;
                v6 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v1, v4, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v1, v4, vl);
                v1 = tmin;
                v4 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v2, v5, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v2, v5, vl);
                v2 = tmin;
                v5 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v4, v7, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v4, v7, vl);
                v4 = tmin;
                v7 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v4, v2, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v4, v2, vl);
                v4 = tmin;
                v2 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v6, v4, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v6, v4, vl);
                v6 = tmin;
                v4 = tmax;
            }
            {
                vuint8m1_t tmin = __riscv_vminu_vv_u8m1(v4, v2, vl);
                vuint8m1_t tmax = __riscv_vmaxu_vv_u8m1(v4, v2, vl);
                v4 = tmin;
                v2 = tmax;
            }

            __riscv_vse8_v_u8m1((uint8_t *)(out + c), v4, vl);
            c += (int)vl;
        }
    }
}
