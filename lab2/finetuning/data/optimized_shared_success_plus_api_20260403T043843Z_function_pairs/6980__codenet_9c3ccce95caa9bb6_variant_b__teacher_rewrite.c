/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6980
 * Dataset record id: teacher::codenet_9c3ccce95caa9bb6_variant_b::grounded_direct_v1
 * sample_id: codenet_9c3ccce95caa9bb6_variant_b
 * split: val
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
int lowercase_and_row_checksum(const char *src, char *dst, int rows, int cols, int src_stride, int dst_stride, int *checksums) {
    int converted = 0;
    for (int r = 0; r < rows; ++r) {
        int sum = 0;
        for (int c = 0; c < cols; ++c) {
            int sidx = r * src_stride + c;
            int didx = r * dst_stride + c;
            unsigned char ch = (unsigned char)src[sidx];
            if (ch >= 'A' && ch <= 'Z') {
                ch = (unsigned char)(ch + ('a' - 'A'));
                converted++;
            }
            dst[didx] = (char)ch;
            sum += (int)ch;
        }
        checksums[r] = sum;
    }
    return converted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lowercase_and_row_checksum(const char *src, char *dst, int rows, int cols, int src_stride, int dst_stride, int *checksums)
{
    int converted = 0;
    if (rows <= 0)
        return 0;

    if (cols <= 0) {
        for (int r = 0; r < rows; ++r)
            checksums[r] = 0;
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const unsigned char *srow = (const unsigned char *)src + (ptrdiff_t)r * (ptrdiff_t)src_stride;
        unsigned char *drow = (unsigned char *)dst + (ptrdiff_t)r * (ptrdiff_t)dst_stride;

        size_t vlmax = __riscv_vsetvl_e8m1((size_t)cols);
        vuint16m2_t vsum = __riscv_vmv_v_x_u16m2(0, vlmax);
        vuint16m2_t vcnt = __riscv_vmv_v_x_u16m2(0, vlmax);

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));

            vuint8m1_t v = __riscv_vle8_v_u8m1(srow + c, vl);
            vbool8_t m_ge_a = __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'A', vl);
            vbool8_t m_le_z = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'Z', vl);
            vbool8_t m_up = __riscv_vmand_mm_b8(m_ge_a, m_le_z, vl);

            vuint8m1_t vplus = __riscv_vadd_vx_u8m1(v, (uint8_t)('a' - 'A'), vl);
            vuint8m1_t vconv = __riscv_vmerge_vvm_u8m1(v, vplus, m_up, vl);
            __riscv_vse8_v_u8m1(drow + c, vconv, vl);

            vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
            vuint8m1_t vup1 = __riscv_vmerge_vxm_u8m1(vz, 1, m_up, vl);
            vsum = __riscv_vwaddu_wv_u16m2(vsum, vconv, vl);
            vcnt = __riscv_vwaddu_wv_u16m2(vcnt, vup1, vl);

            c += (int)vl;
        }

        (void)__riscv_vsetvl_e16m2(vlmax);
        vuint32m1_t zero32 = __riscv_vmv_v_x_u32m1(0, 1);
        vuint32m1_t sumv = __riscv_vwredsumu_vs_u16m2_u32m1(vsum, zero32, vlmax);
        vuint32m1_t cntv = __riscv_vwredsumu_vs_u16m2_u32m1(vcnt, zero32, vlmax);

        int sum = (int)__riscv_vmv_x_s_u32m1_u32(sumv);
        converted += (int)__riscv_vmv_x_s_u32m1_u32(cntv);
        checksums[r] = sum;
    }
    return converted;
}
