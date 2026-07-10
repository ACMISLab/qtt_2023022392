/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3326
 * Dataset record id: teacher::codenet_7e66fbaba4e0c456_variant_b::grounded_direct_v1
 * sample_id: codenet_7e66fbaba4e0c456_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void parity_bucket_block_stencil(int rows, int cols, const float src[rows][cols], const float coeff[10], float dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int tile = 4;
    for (int bi = 0; bi < rows; bi += tile) {
        int i_end = bi + tile;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += tile) {
            int j_end = bj + tile;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    float odd_bucket[10];
                    float even_bucket[10];
                    int odd_n = 0;
                    int even_n = 0;

                    unsigned int mask = (unsigned int)(i * cols + j);
                    for (int t = 0; t < 10; ++t, mask >>= 1) {
                        if (mask & 1U) {
                            odd_bucket[odd_n++] = coeff[t];
                        } else {
                            even_bucket[even_n++] = coeff[t];
                        }
                    }

                    float odd_sum = 0.0f;
                    float even_sum = 0.0f;
                    for (int k = 0; k < odd_n; ++k) {
                        odd_sum += odd_bucket[k];
                    }
                    for (int k = 0; k < even_n; ++k) {
                        even_sum += even_bucket[k];
                    }

                    float axial = 0.0f;
                    float diag = 0.0f;
                    float ring2 = 0.0f;

                    if (i > 0) axial += src[i - 1][j];
                    if (i + 1 < rows) axial += src[i + 1][j];
                    if (j > 0) axial += src[i][j - 1];
                    if (j + 1 < cols) axial += src[i][j + 1];

                    if (i > 0 && j > 0) diag += src[i - 1][j - 1];
                    if (i > 0 && j + 1 < cols) diag += src[i - 1][j + 1];
                    if (i + 1 < rows && j > 0) diag += src[i + 1][j - 1];
                    if (i + 1 < rows && j + 1 < cols) diag += src[i + 1][j + 1];

                    if (i > 1) ring2 += src[i - 2][j];
                    if (i + 2 < rows) ring2 += src[i + 2][j];
                    if (j > 1) ring2 += src[i][j - 2];
                    if (j + 2 < cols) ring2 += src[i][j + 2];

                    float center = src[i][j];
                    float mixed = center * 8.0f
                                + odd_sum * (axial + 0.5f * ring2)
                                + even_sum * (diag + center);

                    dst[i][j] = mixed / (8.0f + (float)(odd_n + even_n));
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void parity_bucket_block_stencil(int rows, int cols, const float src[rows][cols], const float coeff[10], float dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    float odd_sum_table[1024];
    float even_sum_table[1024];
    for (unsigned int p = 0; p < 1024u; ++p) {
        float odd_sum = 0.0f;
        float even_sum = 0.0f;
        unsigned int m = p;
        for (int t = 0; t < 10; ++t, m >>= 1) {
            if (m & 1u) {
                odd_sum += coeff[t];
            } else {
                even_sum += coeff[t];
            }
        }
        odd_sum_table[p] = odd_sum;
        even_sum_table[p] = even_sum;
    }

    for (int i = 0; i < rows; ++i) {
        if (i < 2 || i + 2 >= rows || cols < 5) {
            for (int j = 0; j < cols; ++j) {
                unsigned int idx10 = (((unsigned int)i * (unsigned int)cols) + (unsigned int)j) & 1023u;
                float odd_sum = odd_sum_table[idx10];
                float even_sum = even_sum_table[idx10];

                float axial = 0.0f;
                float diag = 0.0f;
                float ring2 = 0.0f;

                if (i > 0) axial += src[i - 1][j];
                if (i + 1 < rows) axial += src[i + 1][j];
                if (j > 0) axial += src[i][j - 1];
                if (j + 1 < cols) axial += src[i][j + 1];

                if (i > 0 && j > 0) diag += src[i - 1][j - 1];
                if (i > 0 && j + 1 < cols) diag += src[i - 1][j + 1];
                if (i + 1 < rows && j > 0) diag += src[i + 1][j - 1];
                if (i + 1 < rows && j + 1 < cols) diag += src[i + 1][j + 1];

                if (i > 1) ring2 += src[i - 2][j];
                if (i + 2 < rows) ring2 += src[i + 2][j];
                if (j > 1) ring2 += src[i][j - 2];
                if (j + 2 < cols) ring2 += src[i][j + 2];

                float center = src[i][j];
                float mixed = center * 8.0f
                            + odd_sum * (axial + 0.5f * ring2)
                            + even_sum * (diag + center);

                dst[i][j] = mixed / 18.0f;
            }
            continue;
        }

        for (int j = 0; j < 2; ++j) {
            unsigned int idx10 = (((unsigned int)i * (unsigned int)cols) + (unsigned int)j) & 1023u;
            float odd_sum = odd_sum_table[idx10];
            float even_sum = even_sum_table[idx10];

            float axial = 0.0f;
            float diag = 0.0f;
            float ring2 = 0.0f;

            if (i > 0) axial += src[i - 1][j];
            if (i + 1 < rows) axial += src[i + 1][j];
            if (j > 0) axial += src[i][j - 1];
            if (j + 1 < cols) axial += src[i][j + 1];

            if (i > 0 && j > 0) diag += src[i - 1][j - 1];
            if (i > 0 && j + 1 < cols) diag += src[i - 1][j + 1];
            if (i + 1 < rows && j > 0) diag += src[i + 1][j - 1];
            if (i + 1 < rows && j + 1 < cols) diag += src[i + 1][j + 1];

            if (i > 1) ring2 += src[i - 2][j];
            if (i + 2 < rows) ring2 += src[i + 2][j];
            if (j > 1) ring2 += src[i][j - 2];
            if (j + 2 < cols) ring2 += src[i][j + 2];

            float center = src[i][j];
            float mixed = center * 8.0f
                        + odd_sum * (axial + 0.5f * ring2)
                        + even_sum * (diag + center);

            dst[i][j] = mixed / 18.0f;
        }

        int j = 2;
        int j_end = cols - 2;
        while (j < j_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

            vfloat32m1_t v_center = __riscv_vle32_v_f32m1(&src[i][j], vl);

            vfloat32m1_t v_axial = __riscv_vle32_v_f32m1(&src[i - 1][j], vl);
            v_axial = __riscv_vfadd_vv_f32m1(v_axial, __riscv_vle32_v_f32m1(&src[i + 1][j], vl), vl);
            v_axial = __riscv_vfadd_vv_f32m1(v_axial, __riscv_vle32_v_f32m1(&src[i][j - 1], vl), vl);
            v_axial = __riscv_vfadd_vv_f32m1(v_axial, __riscv_vle32_v_f32m1(&src[i][j + 1], vl), vl);

            vfloat32m1_t v_diag = __riscv_vle32_v_f32m1(&src[i - 1][j - 1], vl);
            v_diag = __riscv_vfadd_vv_f32m1(v_diag, __riscv_vle32_v_f32m1(&src[i - 1][j + 1], vl), vl);
            v_diag = __riscv_vfadd_vv_f32m1(v_diag, __riscv_vle32_v_f32m1(&src[i + 1][j - 1], vl), vl);
            v_diag = __riscv_vfadd_vv_f32m1(v_diag, __riscv_vle32_v_f32m1(&src[i + 1][j + 1], vl), vl);

            vfloat32m1_t v_ring2 = __riscv_vle32_v_f32m1(&src[i - 2][j], vl);
            v_ring2 = __riscv_vfadd_vv_f32m1(v_ring2, __riscv_vle32_v_f32m1(&src[i + 2][j], vl), vl);
            v_ring2 = __riscv_vfadd_vv_f32m1(v_ring2, __riscv_vle32_v_f32m1(&src[i][j - 2], vl), vl);
            v_ring2 = __riscv_vfadd_vv_f32m1(v_ring2, __riscv_vle32_v_f32m1(&src[i][j + 2], vl), vl);

            vfloat32m1_t v_term1 =
                __riscv_vfadd_vv_f32m1(v_axial, __riscv_vfmul_vf_f32m1(v_ring2, 0.5f, vl), vl);
            vfloat32m1_t v_term2 = __riscv_vfadd_vv_f32m1(v_diag, v_center, vl);

            unsigned int base = (((unsigned int)i * (unsigned int)cols) + (unsigned int)j) & 1023u;
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vand_vx_u32m1(__riscv_vadd_vx_u32m1(vid, base, vl), 1023u, vl);
            vuint32m1_t off = __riscv_vsll_vx_u32m1(idx, 2, vl);

            vfloat32m1_t v_odd = __riscv_vluxei32_v_f32m1(odd_sum_table, off, vl);
            vfloat32m1_t v_even = __riscv_vluxei32_v_f32m1(even_sum_table, off, vl);

            vfloat32m1_t v_mixed = __riscv_vfmul_vf_f32m1(v_center, 8.0f, vl);
            v_mixed = __riscv_vfadd_vv_f32m1(v_mixed, __riscv_vfmul_vv_f32m1(v_odd, v_term1, vl), vl);
            v_mixed = __riscv_vfadd_vv_f32m1(v_mixed, __riscv_vfmul_vv_f32m1(v_even, v_term2, vl), vl);

            __riscv_vse32_v_f32m1(&dst[i][j], __riscv_vfdiv_vf_f32m1(v_mixed, 18.0f, vl), vl);
            j += (int)vl;
        }

        for (; j < cols; ++j) {
            unsigned int idx10 = (((unsigned int)i * (unsigned int)cols) + (unsigned int)j) & 1023u;
            float odd_sum = odd_sum_table[idx10];
            float even_sum = even_sum_table[idx10];

            float axial = 0.0f;
            float diag = 0.0f;
            float ring2 = 0.0f;

            if (i > 0) axial += src[i - 1][j];
            if (i + 1 < rows) axial += src[i + 1][j];
            if (j > 0) axial += src[i][j - 1];
            if (j + 1 < cols) axial += src[i][j + 1];

            if (i > 0 && j > 0) diag += src[i - 1][j - 1];
            if (i > 0 && j + 1 < cols) diag += src[i - 1][j + 1];
            if (i + 1 < rows && j > 0) diag += src[i + 1][j - 1];
            if (i + 1 < rows && j + 1 < cols) diag += src[i + 1][j + 1];

            if (i > 1) ring2 += src[i - 2][j];
            if (i + 2 < rows) ring2 += src[i + 2][j];
            if (j > 1) ring2 += src[i][j - 2];
            if (j + 2 < cols) ring2 += src[i][j + 2];

            float center = src[i][j];
            float mixed = center * 8.0f
                        + odd_sum * (axial + 0.5f * ring2)
                        + even_sum * (diag + center);

            dst[i][j] = mixed / 18.0f;
        }
    }
}
