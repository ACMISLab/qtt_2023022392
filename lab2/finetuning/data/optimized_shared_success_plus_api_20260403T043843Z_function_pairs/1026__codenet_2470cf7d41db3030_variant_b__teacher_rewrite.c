/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1026
 * Dataset record id: teacher::codenet_2470cf7d41db3030_variant_b::grounded_direct_v1
 * sample_id: codenet_2470cf7d41db3030_variant_b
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
int block_digit_kernel_score(const unsigned char *grid, int rows, int cols, int stride,
                             int block_h, int block_w, int *out, int out_stride)
{
    if (grid == 0 || out == 0 || rows <= 0 || cols <= 0 || stride < cols ||
        block_h <= 0 || block_w <= 0 || out_stride <= 0) {
        return -1;
    }

    int scanned = 0;
    int out_r = 0;

    for (int br = 0; br + block_h <= rows; br += block_h, out_r++) {
        int out_c = 0;
        for (int bc = 0; bc + block_w <= cols; bc += block_w, out_c++) {
            long long prod = 1;
            int sum = 0;
            int valid = 0;
            int zero_hit = 0;

            for (int r = 0; r < block_h; r++) {
                const unsigned char *row_ptr = grid + (br + r) * stride + bc;
                for (int c = 0; c < block_w; c++, scanned++) {
                    unsigned char ch = row_ptr[c];
                    if (ch < (unsigned char)'0' || ch > (unsigned char)'9') {
                        continue;
                    }

                    int num = (int)(ch - (unsigned char)'0');
                    if (num == 0) {
                        zero_hit = 1;
                        break;
                    }

                    prod = (prod * (long long)num) % 2147483629LL;
                    sum += num;
                    valid++;
                }
                if (zero_hit) {
                    break;
                }
            }

            if (zero_hit || valid == 0) {
                out[out_r * out_stride + out_c] = 0;
                continue;
            }

            int ring_sum = 0;
            int top = br - 1;
            int bottom = br + block_h;
            int left = bc - 1;
            int right = bc + block_w;

            if (top >= 0) {
                const unsigned char *row_ptr = grid + top * stride;
                for (int c = bc; c < bc + block_w; c++) {
                    unsigned char ch = row_ptr[c];
                    if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
                        ring_sum += (int)(ch - (unsigned char)'0');
                    }
                }
            }

            if (bottom < rows) {
                const unsigned char *row_ptr = grid + bottom * stride;
                for (int c = bc; c < bc + block_w; c++) {
                    unsigned char ch = row_ptr[c];
                    if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
                        ring_sum += (int)(ch - (unsigned char)'0');
                    }
                }
            }

            if (left >= 0) {
                for (int r = br; r < br + block_h; r++) {
                    unsigned char ch = grid[r * stride + left];
                    if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
                        ring_sum += (int)(ch - (unsigned char)'0');
                    }
                }
            }

            if (right < cols) {
                for (int r = br; r < br + block_h; r++) {
                    unsigned char ch = grid[r * stride + right];
                    if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
                        ring_sum += (int)(ch - (unsigned char)'0');
                    }
                }
            }

            long long score = (prod
                               + (long long)sum * (long long)valid
                               + (long long)ring_sum * (long long)(block_h + block_w))
                              % 2147483629LL;
            out[out_r * out_stride + out_c] = (int)score;
        }
    }

    return scanned;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_digit_kernel_score(const unsigned char *grid, int rows, int cols, int stride, int block_h, int block_w,
                             int *out, int out_stride)
{
    if (grid == 0 || out == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0 ||
        out_stride <= 0) {
        return -1;
    }

    const long long mod = 2147483629LL;
    int scanned = 0;
    int out_r = 0;

    const size_t vlmax = __riscv_vsetvlmax_e8m1();
    const vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vlmax);
    const vuint16m2_t vzero16 = __riscv_vmv_v_x_u16m2(0, vlmax);
    const vuint32m4_t vzero32 = __riscv_vmv_v_x_u32m4(0, vlmax);
    const vuint16m2_t vid = __riscv_vid_v_u16m2(vlmax);
    const vbool8_t mall = __riscv_vmseq_vv_u16m2_b8(vid, vid, vlmax);

    for (int br = 0; br + block_h <= rows; br += block_h, out_r++) {
        int out_c = 0;
        for (int bc = 0; bc + block_w <= cols; bc += block_w, out_c++) {
            vuint32m4_t vsum = vzero32;
            vuint16m2_t vcount = vzero16;
            vuint16m2_t ve2 = vzero16;
            vuint16m2_t ve3 = vzero16;
            vuint16m2_t ve5 = vzero16;
            vuint16m2_t ve7 = vzero16;

            int zero_hit = 0;
            int zero_pos = 0;

            for (int r = 0; r < block_h; r++) {
                const unsigned char *row_ptr = grid + (br + r) * stride + bc;
                for (int c = 0; c < block_w; c += (int)vlmax) {
                    const size_t remaining = (size_t)(block_w - c);

                    vbool8_t m_active = mall;
                    vuint8m1_t vch;
                    if (remaining >= vlmax) {
                        vch = __riscv_vle8_v_u8m1((const uint8_t *)(row_ptr + c), vlmax);
                    } else {
                        m_active = __riscv_vmsltu_vx_u16m2_b8(vid, (uint16_t)remaining, vlmax);
                        vch = __riscv_vle8_v_u8m1_m(m_active, (const uint8_t *)(row_ptr + c), vlmax);
                    }

                    vbool8_t m_zero = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'0', vlmax);
                    m_zero = __riscv_vmand_mm_b8(m_zero, m_active, vlmax);
                    const long idx0 = __riscv_vfirst_m_b8(m_zero, vlmax);
                    if (idx0 >= 0) {
                        zero_hit = 1;
                        zero_pos = r * block_w + c + (int)idx0;
                        break;
                    }

                    const vuint8m1_t vnum = __riscv_vsub_vx_u8m1(vch, (uint8_t)'0', vlmax);
                    const vbool8_t m_le9 = __riscv_vmsleu_vx_u8m1_b8(vnum, (uint8_t)9, vlmax);
                    const vbool8_t m_gt0 = __riscv_vmsgtu_vx_u8m1_b8(vnum, (uint8_t)0, vlmax);
                    vbool8_t m_valid = __riscv_vmand_mm_b8(m_le9, m_gt0, vlmax);
                    m_valid = __riscv_vmand_mm_b8(m_valid, m_active, vlmax);

                    const vuint16m2_t vcnt_inc = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)1, m_valid, vlmax);
                    vcount = __riscv_vadd_vv_u16m2(vcount, vcnt_inc, vlmax);

                    const vbool8_t m_eq0 = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)0, vlmax);
                    const vbool8_t m_gt9 = __riscv_vmsgtu_vx_u8m1_b8(vnum, (uint8_t)9, vlmax);
                    const vbool8_t m_inactive = __riscv_vmnot_m_b8(m_active, vlmax);
                    vbool8_t m_invalid = __riscv_vmor_mm_b8(m_eq0, m_gt9, vlmax);
                    m_invalid = __riscv_vmor_mm_b8(m_invalid, m_inactive, vlmax);
                    const vuint8m1_t vdig = __riscv_vmerge_vxm_u8m1(vnum, (uint8_t)0, m_invalid, vlmax);
                    const vuint16m2_t vdig16 = __riscv_vwcvtu_x_x_v_u16m2(vdig, vlmax);
                    vsum = __riscv_vwmaccu_vx_u32m4(vsum, (uint16_t)1, vdig16, vlmax);

                    vbool8_t m_eq;
                    vuint16m2_t wadd;

                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)2, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)1, m_eq, vlmax);
                    ve2 = __riscv_vadd_vv_u16m2(ve2, wadd, vlmax);
                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)4, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)2, m_eq, vlmax);
                    ve2 = __riscv_vadd_vv_u16m2(ve2, wadd, vlmax);
                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)6, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)1, m_eq, vlmax);
                    ve2 = __riscv_vadd_vv_u16m2(ve2, wadd, vlmax);
                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)8, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)3, m_eq, vlmax);
                    ve2 = __riscv_vadd_vv_u16m2(ve2, wadd, vlmax);

                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)3, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)1, m_eq, vlmax);
                    ve3 = __riscv_vadd_vv_u16m2(ve3, wadd, vlmax);
                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)6, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)1, m_eq, vlmax);
                    ve3 = __riscv_vadd_vv_u16m2(ve3, wadd, vlmax);
                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)9, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)2, m_eq, vlmax);
                    ve3 = __riscv_vadd_vv_u16m2(ve3, wadd, vlmax);

                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)5, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)1, m_eq, vlmax);
                    ve5 = __riscv_vadd_vv_u16m2(ve5, wadd, vlmax);

                    m_eq = __riscv_vmseq_vx_u8m1_b8(vnum, (uint8_t)7, vlmax);
                    m_eq = __riscv_vmand_mm_b8(m_eq, m_active, vlmax);
                    wadd = __riscv_vmerge_vxm_u16m2(vzero16, (uint16_t)1, m_eq, vlmax);
                    ve7 = __riscv_vadd_vv_u16m2(ve7, wadd, vlmax);
                }

                if (zero_hit) {
                    break;
                }
            }

            if (zero_hit) {
                scanned += zero_pos;
                out[out_r * out_stride + out_c] = 0;
                continue;
            }

            scanned += block_h * block_w;

            const vuint32m1_t vinit32 = __riscv_vmv_v_x_u32m1(0, 1);
            const vuint32m1_t v_sum = __riscv_vredsum_vs_u32m4_u32m1(vsum, vinit32, vlmax);
            const uint32_t sum = __riscv_vmv_x_s_u32m1_u32(v_sum);

            const vuint32m1_t v_valid = __riscv_vwredsumu_vs_u16m2_u32m1(vcount, vinit32, vlmax);
            const uint32_t valid = __riscv_vmv_x_s_u32m1_u32(v_valid);

            if (valid == 0) {
                out[out_r * out_stride + out_c] = 0;
                continue;
            }

            const vuint32m1_t v_e2 = __riscv_vwredsumu_vs_u16m2_u32m1(ve2, vinit32, vlmax);
            const vuint32m1_t v_e3 = __riscv_vwredsumu_vs_u16m2_u32m1(ve3, vinit32, vlmax);
            const vuint32m1_t v_e5 = __riscv_vwredsumu_vs_u16m2_u32m1(ve5, vinit32, vlmax);
            const vuint32m1_t v_e7 = __riscv_vwredsumu_vs_u16m2_u32m1(ve7, vinit32, vlmax);

            const uint64_t e2 = (uint64_t)__riscv_vmv_x_s_u32m1_u32(v_e2);
            const uint64_t e3 = (uint64_t)__riscv_vmv_x_s_u32m1_u32(v_e3);
            const uint64_t e5 = (uint64_t)__riscv_vmv_x_s_u32m1_u32(v_e5);
            const uint64_t e7 = (uint64_t)__riscv_vmv_x_s_u32m1_u32(v_e7);

            long long prod = 1;
            {
                long long base = 2;
                uint64_t exp = e2;
                long long powv = 1;
                while (exp) {
                    if (exp & 1ULL) powv = (powv * base) % mod;
                    base = (base * base) % mod;
                    exp >>= 1;
                }
                prod = (prod * powv) % mod;
            }
            {
                long long base = 3;
                uint64_t exp = e3;
                long long powv = 1;
                while (exp) {
                    if (exp & 1ULL) powv = (powv * base) % mod;
                    base = (base * base) % mod;
                    exp >>= 1;
                }
                prod = (prod * powv) % mod;
            }
            {
                long long base = 5;
                uint64_t exp = e5;
                long long powv = 1;
                while (exp) {
                    if (exp & 1ULL) powv = (powv * base) % mod;
                    base = (base * base) % mod;
                    exp >>= 1;
                }
                prod = (prod * powv) % mod;
            }
            {
                long long base = 7;
                uint64_t exp = e7;
                long long powv = 1;
                while (exp) {
                    if (exp & 1ULL) powv = (powv * base) % mod;
                    base = (base * base) % mod;
                    exp >>= 1;
                }
                prod = (prod * powv) % mod;
            }

            int ring_sum = 0;
            const int top = br - 1;
            const int bottom = br + block_h;
            const int left = bc - 1;
            const int right = bc + block_w;

            if (top >= 0) {
                const unsigned char *row_ptr = grid + top * stride;
                for (int c = bc; c < bc + block_w; c++) {
                    const unsigned char ch = row_ptr[c];
                    if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9')
                        ring_sum += (int)(ch - (unsigned char)'0');
                }
            }
            if (bottom < rows) {
                const unsigned char *row_ptr = grid + bottom * stride;
                for (int c = bc; c < bc + block_w; c++) {
                    const unsigned char ch = row_ptr[c];
                    if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9')
                        ring_sum += (int)(ch - (unsigned char)'0');
                }
            }
            if (left >= 0) {
                for (int r = br; r < br + block_h; r++) {
                    const unsigned char ch = grid[r * stride + left];
                    if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9')
                        ring_sum += (int)(ch - (unsigned char)'0');
                }
            }
            if (right < cols) {
                for (int r = br; r < br + block_h; r++) {
                    const unsigned char ch = grid[r * stride + right];
                    if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9')
                        ring_sum += (int)(ch - (unsigned char)'0');
                }
            }

            const long long score =
                (prod + (long long)(int)sum * (long long)(int)valid + (long long)ring_sum * (long long)(block_h + block_w)) %
                mod;
            out[out_r * out_stride + out_c] = (int)score;
        }
    }

    return scanned;
}
