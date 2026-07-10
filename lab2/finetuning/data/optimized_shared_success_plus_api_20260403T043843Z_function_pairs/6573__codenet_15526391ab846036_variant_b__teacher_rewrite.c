/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6573
 * Dataset record id: teacher::codenet_15526391ab846036_variant_b::typed_lane_retry_v1
 * sample_id: codenet_15526391ab846036_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int smooth3x3_u8(const unsigned char *src, unsigned char *dst, int rows, int cols) {
    int r;
    int c;
    int dr;
    int dc;
    int written = 0;
    if (rows < 3 || cols < 3) {
        return 0;
    }
    for (r = 1; r < rows - 1; r++) {
        for (c = 1; c < cols - 1; c++) {
            int sum = 0;
            for (dr = -1; dr <= 1; dr++) {
                int base = (r + dr) * cols + (c - 1);
                for (dc = 0; dc < 3; dc++) {
                    sum += src[base + dc];
                }
            }
            dst[r * cols + c] = (unsigned char)(sum / 9);
            written++;
        }
    }
    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth3x3_u8(const unsigned char *src, unsigned char *dst, int rows, int cols)
{
    if (rows < 3 || cols < 3) {
        return 0;
    }

    int written = 0;
    const int last_col = cols - 1;
    const int stride = cols;

    for (int r = 1; r < rows - 1; ++r) {
        const unsigned char *rowm1 = src + (r - 1) * stride;
        const unsigned char *row0 = src + r * stride;
        const unsigned char *rowp1 = src + (r + 1) * stride;
        unsigned char *out = dst + r * stride;

        int c = 1;
        while (c < last_col) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(last_col - c));

            vuint8m1_t tL = __riscv_vle8_v_u8m1(rowm1 + c - 1, vl);
            vuint8m1_t tM = __riscv_vle8_v_u8m1(rowm1 + c, vl);
            vuint8m1_t tR = __riscv_vle8_v_u8m1(rowm1 + c + 1, vl);

            vuint16m2_t top = __riscv_vwaddu_vv_u16m2(tL, tM, vl);
            top = __riscv_vwaddu_wv_u16m2(top, tR, vl);

            vuint8m1_t mL = __riscv_vle8_v_u8m1(row0 + c - 1, vl);
            vuint8m1_t mM = __riscv_vle8_v_u8m1(row0 + c, vl);
            vuint8m1_t mR = __riscv_vle8_v_u8m1(row0 + c + 1, vl);

            vuint16m2_t mid = __riscv_vwaddu_vv_u16m2(mL, mM, vl);
            mid = __riscv_vwaddu_wv_u16m2(mid, mR, vl);

            vuint8m1_t bL = __riscv_vle8_v_u8m1(rowp1 + c - 1, vl);
            vuint8m1_t bM = __riscv_vle8_v_u8m1(rowp1 + c, vl);
            vuint8m1_t bR = __riscv_vle8_v_u8m1(rowp1 + c + 1, vl);

            vuint16m2_t bot = __riscv_vwaddu_vv_u16m2(bL, bM, vl);
            bot = __riscv_vwaddu_wv_u16m2(bot, bR, vl);

            vuint16m2_t sum = __riscv_vadd_vv_u16m2(top, mid, vl);
            sum = __riscv_vadd_vv_u16m2(sum, bot, vl);

            vuint16m2_t q = __riscv_vdivu_vx_u16m2(sum, 9, vl);
            vuint8m1_t outv = __riscv_vnclipu_wx_u8m1(q, 0, 0, vl);
            __riscv_vse8_v_u8m1(out + c, outv, vl);

            written += (int)vl;
            c += (int)vl;
        }
    }

    return written;
}
