/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2804
 * Dataset record id: teacher::codenet_67348f452744a0dd_variant_b::grounded_direct_v1
 * sample_id: codenet_67348f452744a0dd_variant_b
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
int mirror_neighborhood_sum_u8(const unsigned char *src, unsigned char *dst, int rows, int cols)
{
    int r, c;
    int total = 0;
    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int mr = rows - 1 - r;
            int mc = cols - 1 - c;
            int sum = src[mr * cols + mc];
            int cnt = 1;
            if (mr > 0) {
                sum += src[(mr - 1) * cols + mc];
                cnt++;
            }
            if (mr + 1 < rows) {
                sum += src[(mr + 1) * cols + mc];
                cnt++;
            }
            if (mc > 0) {
                sum += src[mr * cols + (mc - 1)];
                cnt++;
            }
            if (mc + 1 < cols) {
                sum += src[mr * cols + (mc + 1)];
                cnt++;
            }
            dst[r * cols + c] = (unsigned char)(sum / cnt);
            total += dst[r * cols + c];
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mirror_neighborhood_sum_u8(const unsigned char *src, unsigned char *dst, int rows, int cols)
{
    int total_scalar = 0;

    size_t vlmax32 = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t vtotal = __riscv_vmv_v_x_u32m4(0, vlmax32);

    for (int r = 0; r < rows; ++r) {
        int mr = rows - 1 - r;
        const unsigned char *rowc = src + (size_t)mr * (size_t)cols;
        const unsigned char *rowu = (mr > 0) ? (rowc - (size_t)cols) : (const unsigned char *)0;
        const unsigned char *rowd = (mr + 1 < rows) ? (rowc + (size_t)cols) : (const unsigned char *)0;

        unsigned char *drow = dst + (size_t)r * (size_t)cols;

        if (cols <= 0) {
            continue;
        }

        {
            int c = 0;
            int mc = cols - 1;
            int sum = rowc[mc];
            int cnt = 1;
            if (rowu) {
                sum += rowu[mc];
                cnt++;
            }
            if (rowd) {
                sum += rowd[mc];
                cnt++;
            }
            if (mc > 0) {
                sum += rowc[mc - 1];
                cnt++;
            }
            if (mc + 1 < cols) {
                sum += rowc[mc + 1];
                cnt++;
            }
            unsigned char out = (unsigned char)(sum / cnt);
            drow[c] = out;
            total_scalar += (int)out;
        }

        if (cols > 1) {
            int c = cols - 1;
            int mc = 0;
            int sum = rowc[mc];
            int cnt = 1;
            if (rowu) {
                sum += rowu[mc];
                cnt++;
            }
            if (rowd) {
                sum += rowd[mc];
                cnt++;
            }
            if (mc > 0) {
                sum += rowc[mc - 1];
                cnt++;
            }
            if (mc + 1 < cols) {
                sum += rowc[mc + 1];
                cnt++;
            }
            unsigned char out = (unsigned char)(sum / cnt);
            drow[c] = out;
            total_scalar += (int)out;
        }

        if (cols <= 2) {
            continue;
        }

        const unsigned char *rowc_end = rowc + (size_t)cols - 1;
        const unsigned char *rowu_end = rowu ? (rowu + (size_t)cols - 1) : (const unsigned char *)0;
        const unsigned char *rowd_end = rowd ? (rowd + (size_t)cols - 1) : (const unsigned char *)0;

        const int cnt_total = 1 + (rowu ? 1 : 0) + (rowd ? 1 : 0) + 2;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)((cols - 1) - c));

            vuint8m1_t vc = __riscv_vlse8_v_u8m1(rowc_end - c, (ptrdiff_t)-1, vl);
            vuint8m1_t vlft = __riscv_vlse8_v_u8m1(rowc_end - c - 1, (ptrdiff_t)-1, vl);
            vuint8m1_t vrgt = __riscv_vlse8_v_u8m1(rowc_end - c + 1, (ptrdiff_t)-1, vl);

            vuint16m2_t sum16 = __riscv_vwmulu_vx_u16m2(vc, 1, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(vlft, 1, vl), vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(vrgt, 1, vl), vl);

            if (rowu_end) {
                vuint8m1_t vup = __riscv_vlse8_v_u8m1(rowu_end - c, (ptrdiff_t)-1, vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(vup, 1, vl), vl);
            }
            if (rowd_end) {
                vuint8m1_t vdn = __riscv_vlse8_v_u8m1(rowd_end - c, (ptrdiff_t)-1, vl);
                sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(vdn, 1, vl), vl);
            }

            vuint16m2_t avg16;
            if (cnt_total == 5) {
                vuint32m4_t prod = __riscv_vwmulu_vx_u32m4(sum16, 0xCCCDu, vl);
                vuint32m4_t q32 = __riscv_vsrl_vx_u32m4(prod, 18, vl);
                avg16 = __riscv_vnsrl_wx_u16m2(q32, 0, vl);
            } else if (cnt_total == 4) {
                avg16 = __riscv_vsrl_vx_u16m2(sum16, 2, vl);
            } else {
                vuint32m4_t prod = __riscv_vwmulu_vx_u32m4(sum16, 0xAAABu, vl);
                vuint32m4_t q32 = __riscv_vsrl_vx_u32m4(prod, 17, vl);
                avg16 = __riscv_vnsrl_wx_u16m2(q32, 0, vl);
            }

            vuint8m1_t out8 = __riscv_vnsrl_wx_u8m1(avg16, 0, vl);
            __riscv_vse8_v_u8m1(drow + c, out8, vl);

            vuint16m2_t out16 = __riscv_vwmulu_vx_u16m2(out8, 1, vl);
            vuint32m4_t out32 = __riscv_vwmulu_vx_u32m4(out16, 1, vl);
            vtotal = __riscv_vadd_vv_u32m4(vtotal, out32, vl);

            c += (int)vl;
        }
    }

    uint32_t sum_buf[vlmax32];
    __riscv_vse32_v_u32m4(sum_buf, vtotal, vlmax32);

    unsigned long long total = (unsigned long long)(unsigned int)total_scalar;
    for (size_t i = 0; i < vlmax32; ++i) {
        total += (unsigned long long)sum_buf[i];
    }

    return (int)total;
}
