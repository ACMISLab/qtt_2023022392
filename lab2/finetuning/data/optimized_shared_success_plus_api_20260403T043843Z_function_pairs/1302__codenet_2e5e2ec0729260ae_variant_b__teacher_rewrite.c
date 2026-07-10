/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1302
 * Dataset record id: teacher::codenet_2e5e2ec0729260ae_variant_b::grounded_direct_v1
 * sample_id: codenet_2e5e2ec0729260ae_variant_b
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
int lowercase_matrix_blocks(char *matrix, int rows, int cols, int stride, int block_size) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    int changed = 0;

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                char *row = matrix + (long long)r * stride;
                for (int c = bc; c < c_end; ++c) {
                    unsigned char ch = (unsigned char)row[c];
                    if (ch >= 'A' && ch <= 'Z') {
                        row[c] = (char)(ch + ('a' - 'A'));
                        ++changed;
                    }
                }
            }
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lowercase_matrix_blocks(char *matrix, int rows, int cols, int stride, int block_size)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)cols);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                uint8_t *row = (uint8_t *)matrix + (long long)r * (long long)stride;
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(c_end - c));

                    uint8_t *p = row + c;
                    vuint8m1_t vc = __riscv_vle8_v_u8m1(p, vl);

                    vbool8_t ge_a = __riscv_vmsgeu_vx_u8m1_b8(vc, (uint8_t)'A', vl);
                    vbool8_t le_z = __riscv_vmsleu_vx_u8m1_b8(vc, (uint8_t)'Z', vl);
                    vbool8_t is_upper = __riscv_vmand_mm_b8(ge_a, le_z, vl);

                    vuint8m1_t vc_plus = __riscv_vadd_vx_u8m1(vc, (uint8_t)('a' - 'A'), vl);
                    vuint8m1_t vc_lower = __riscv_vmerge_vvm_u8m1(vc, vc_plus, is_upper, vl);
                    __riscv_vse8_v_u8m1(p, vc_lower, vl);

                    vuint8m1_t ones8 = __riscv_vmv_v_x_u8m1(1, vl);
                    vuint8m1_t zeros8 = __riscv_vmv_v_x_u8m1(0, vl);
                    vuint8m1_t inc8 = __riscv_vmerge_vvm_u8m1(zeros8, ones8, is_upper, vl);
                    vuint32m4_t inc32u = __riscv_vzext_vf4_u32m4(inc8, vl);
                    vint32m4_t inc32 = __riscv_vreinterpret_v_u32m4_i32m4(inc32u);
                    vacc = __riscv_vadd_vv_i32m4(vacc, inc32, vl);

                    c += (int)vl;
                }
            }
        }
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
