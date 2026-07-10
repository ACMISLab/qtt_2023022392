/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6595
 * Dataset record id: teacher::codenet_1fc9672ecfbdcf63_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1fc9672ecfbdcf63_variant_b
 * split: train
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
int neighborhood_overlap_score(const int *a, const int *b, int rows, int cols) {
    if (!a || !b || rows < 3 || cols < 3) {
        return 0;
    }

    int score = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int center = a[r * cols + c];
            int hits = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int row_base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    if (center == b[row_base + (c + dc)]) {
                        ++hits;
                    }
                }
            }

            score += hits;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_overlap_score(const int *a, const int *b, int rows, int cols)
{
    if (!a || !b || rows < 3 || cols < 3) {
        return 0;
    }

    int score = 0;
    const int inner_cols = cols - 2;

    for (int r = 1; r < rows - 1; ++r) {
        int c_off = 0;
        while (c_off < inner_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - c_off));

            const int32_t *center_ptr = (const int32_t *)(a + r * cols + 1 + c_off);
            vint32m1_t center_vec = __riscv_vle32_v_i32m1(center_ptr, vl);

            vint32m1_t hits_vec = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int row_base = (r + dr) * cols;

                const int32_t *nptr0 = (const int32_t *)(b + row_base + c_off);
                const int32_t *nptr1 = (const int32_t *)(b + row_base + 1 + c_off);
                const int32_t *nptr2 = (const int32_t *)(b + row_base + 2 + c_off);

                vint32m1_t n0 = __riscv_vle32_v_i32m1(nptr0, vl);
                vbool32_t m0 = __riscv_vmseq_vv_i32m1_b32(center_vec, n0, vl);
                hits_vec = __riscv_vadd_vx_i32m1_m(m0, hits_vec, 1, vl);

                vint32m1_t n1 = __riscv_vle32_v_i32m1(nptr1, vl);
                vbool32_t m1 = __riscv_vmseq_vv_i32m1_b32(center_vec, n1, vl);
                hits_vec = __riscv_vadd_vx_i32m1_m(m1, hits_vec, 1, vl);

                vint32m1_t n2 = __riscv_vle32_v_i32m1(nptr2, vl);
                vbool32_t m2 = __riscv_vmseq_vv_i32m1_b32(center_vec, n2, vl);
                hits_vec = __riscv_vadd_vx_i32m1_m(m2, hits_vec, 1, vl);
            }

            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t sum_vec = __riscv_vredsum_vs_i32m1_i32m1(hits_vec, zero, vl);
            score += (int)__riscv_vmv_x_s_i32m1_i32(sum_vec);

            c_off += (int)vl;
        }
    }

    return score;
}
