/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2644
 * Dataset record id: teacher::codenet_60be307787a5de10_variant_b::grounded_direct_v1
 * sample_id: codenet_60be307787a5de10_variant_b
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
int mark_palindromic_neighborhoods(const int *matrix, int rows, int cols, unsigned char *out_mask)
{
    if (matrix == 0 || out_mask == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int idx = 0;
    while (idx < total) {
        out_mask[idx] = 0;
        idx++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int count = 0;
    int i = 1;
    while (i < rows - 1) {
        int j = 1;
        while (j < cols - 1) {
            long long sum = 0;
            int di = -1;
            while (di <= 1) {
                int dj = -1;
                while (dj <= 1) {
                    sum += (long long)matrix[(i + di) * cols + (j + dj)];
                    dj++;
                }
                di++;
            }

            unsigned long long t = (sum < 0) ? (unsigned long long)(-sum) : (unsigned long long)sum;
            unsigned long long reversed = 0;
            unsigned long long x = t;

            while (x > 0) {
                reversed = reversed * 10ULL + (x % 10ULL);
                x /= 10ULL;
            }

            if (reversed == t) {
                out_mask[i * cols + j] = 1;
                count++;
            }

            j++;
        }
        i++;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_palindromic_neighborhoods(const int *matrix, int rows, int cols, unsigned char *out_mask)
{
    if (matrix == 0 || out_mask == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int idx = 0;
    while (idx < total) {
        out_mask[idx] = 0;
        idx++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t vone32 = __riscv_vmv_v_x_u32m1(1, vl);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vl);
    vuint8mf4_t vone8 = __riscv_vmv_v_x_u8mf4(1, vl);

    for (int i = 1; i < rows - 1; ++i) {
        const int32_t *row0 = (const int32_t *)(matrix + (i - 1) * cols);
        const int32_t *row1 = (const int32_t *)(matrix + i * cols);
        const int32_t *row2 = (const int32_t *)(matrix + (i + 1) * cols);
        uint8_t *outp = (uint8_t *)(out_mask + i * cols);

        for (int j = 1; j < cols - 1; j += (int)vl) {
            size_t rem = (size_t)(cols - 1 - j);
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

            vint32m1_t r00 = __riscv_vle32_v_i32m1_m(m_active, row0 + (j - 1), vl);
            vint32m1_t r01 = __riscv_vle32_v_i32m1_m(m_active, row0 + j, vl);
            vint32m1_t r02 = __riscv_vle32_v_i32m1_m(m_active, row0 + (j + 1), vl);

            vint32m1_t r10 = __riscv_vle32_v_i32m1_m(m_active, row1 + (j - 1), vl);
            vint32m1_t r11 = __riscv_vle32_v_i32m1_m(m_active, row1 + j, vl);
            vint32m1_t r12 = __riscv_vle32_v_i32m1_m(m_active, row1 + (j + 1), vl);

            vint32m1_t r20 = __riscv_vle32_v_i32m1_m(m_active, row2 + (j - 1), vl);
            vint32m1_t r21 = __riscv_vle32_v_i32m1_m(m_active, row2 + j, vl);
            vint32m1_t r22 = __riscv_vle32_v_i32m1_m(m_active, row2 + (j + 1), vl);

            vint64m2_t vsum = __riscv_vwadd_vx_i64m2(r00, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(r01, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(r02, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(r10, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(r11, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(r12, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(r20, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(r21, 0, vl), vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(r22, 0, vl), vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(vsum, 0, vl);
            vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
            vint64m2_t vneg = __riscv_vsub_vv_i64m2(vzero64, vsum, vl);
            vint64m2_t vt = __riscv_vmerge_vvm_i64m2(vsum, vneg, m_neg, vl);

            vint64m2_t vwork = vt;
            vint64m2_t vrev = __riscv_vmv_v_x_i64m2(0, vl);
            for (int iter = 0; iter < 20; ++iter) {
                vbool32_t m_t = __riscv_vmsne_vx_i64m2_b32(vwork, 0, vl);
                vint64m2_t digit = __riscv_vrem_vx_i64m2(vwork, 10, vl);
                vint64m2_t vrev_new = __riscv_vadd_vv_i64m2(__riscv_vmul_vx_i64m2(vrev, 10, vl), digit, vl);
                vrev = __riscv_vmerge_vvm_i64m2(vrev, vrev_new, m_t, vl);
                vwork = __riscv_vdiv_vx_i64m2(vwork, 10, vl);
            }

            vbool32_t m_pal = __riscv_vmseq_vv_i64m2_b32(vrev, vt, vl);
            vbool32_t m_hit = __riscv_vmand_mm_b32(m_active, m_pal, vl);

            __riscv_vse8_v_u8mf4_m(m_hit, outp + j, vone8, vl);

            vuint32m1_t vadd = __riscv_vmerge_vvm_u32m1(vzero32, vone32, m_hit, vl);
            vcount = __riscv_vadd_vv_u32m1(vcount, vadd, vl);
        }
    }

    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcount, vzero32, vl);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
