/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2388
 * Dataset record id: teacher::codenet_568fa5f5a8828050_variant_b::grounded_direct_v1
 * sample_id: codenet_568fa5f5a8828050_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int compute_block_char_match_matrix(const char *str1, int len1,
                                    const char *str2, int len2,
                                    int block_h, int block_w,
                                    int *matrix, int matrix_rows, int matrix_cols) {
    if (!str1 || !str2 || !matrix || len1 <= 0 || len2 <= 0 ||
        block_h <= 0 || block_w <= 0 || matrix_rows <= 0 || matrix_cols <= 0) {
        return 0;
    }

    int written = 0;
    int out_r = 0;

    for (int i0 = 0; i0 < len2 && out_r < matrix_rows; i0 += block_h, ++out_r) {
        int i1 = i0 + block_h;
        if (i1 > len2) {
            i1 = len2;
        }

        int out_c = 0;
        for (int j0 = 0; j0 < len1 && out_c < matrix_cols; j0 += block_w, ++out_c) {
            int j1 = j0 + block_w;
            if (j1 > len1) {
                j1 = len1;
            }

            int cnt = 0;
            for (int i = i0; i < i1; ++i) {
                char ch = str2[i];
                for (int j = j0; j < j1; ++j) {
                    if (ch == str1[j]) {
                        cnt++;
                    }
                }
            }

            matrix[out_r * matrix_cols + out_c] = cnt;
            written++;
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_char_match_matrix(const char *str1, int len1, const char *str2,
                                   int len2, int block_h, int block_w,
                                   int *matrix, int matrix_rows, int matrix_cols)
{
    if (!str1 || !str2 || !matrix || len1 <= 0 || len2 <= 0 || block_h <= 0 ||
        block_w <= 0 || matrix_rows <= 0 || matrix_cols <= 0) {
        return 0;
    }

    int written = 0;
    int out_r = 0;

    for (int i0 = 0; i0 < len2 && out_r < matrix_rows; i0 += block_h, ++out_r) {
        int i1 = i0 + block_h;
        if (i1 > len2) {
            i1 = len2;
        }

        int out_c = 0;
        for (int j0 = 0; j0 < len1 && out_c < matrix_cols; j0 += block_w, ++out_c) {
            int j1 = j0 + block_w;
            if (j1 > len1) {
                j1 = len1;
            }

            int hist[256];
            for (int k = 0; k < 256; ++k) {
                hist[k] = 0;
            }
            for (int j = j0; j < j1; ++j) {
                unsigned char c = (unsigned char)str1[j];
                hist[c]++;
            }

            int cnt = 0;
            int span = i1 - i0;
            if (span > 0) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)span);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                int i = i0;
                while (i < i1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(i1 - i));

                    vuint8mf4_t vch = __riscv_vle8_v_u8mf4((const uint8_t *)(str2 + i), vl);
                    vuint32m1_t idx = __riscv_vzext_vf4_u32m1(vch, vl);
                    vuint32m1_t off = __riscv_vsll_vx_u32m1(idx, 2, vl);
                    vint32m1_t vh = __riscv_vloxei32_v_i32m1((const int32_t *)hist, off, vl);

                    vacc = __riscv_vadd_vv_i32m1(vacc, vh, vl);
                    i += (int)vl;
                }

                vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
                cnt = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
            }

            matrix[out_r * matrix_cols + out_c] = cnt;
            written++;
        }
    }

    return written;
}
