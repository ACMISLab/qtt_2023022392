/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1687
 * Dataset record id: teacher::codenet_3c071ce5e0c1fc9d_variant_b::grounded_direct_v1
 * sample_id: codenet_3c071ce5e0c1fc9d_variant_b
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
int detect_target_rich_block(const int *matrix, int rows, int cols, int target, int block_h, int block_w, int min_hits)
{
    int br, bc, r, c;

    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || min_hits <= 0)
        return 0;

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows)
            r_end = rows;

        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            int hits = 0;

            if (c_end > cols)
                c_end = cols;

            for (r = br; r < r_end; ++r) {
                int row_base = r * cols;
                for (c = bc; c < c_end; ++c) {
                    if (matrix[row_base + c] == target) {
                        ++hits;
                        if (hits >= min_hits)
                            return 1;
                    }
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_target_rich_block(const int *matrix, int rows, int cols, int target, int block_h, int block_w, int min_hits)
{
    int br, bc, r, c;

    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || min_hits <= 0)
        return 0;

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows)
            r_end = rows;

        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            int hits = 0;

            if (c_end > cols)
                c_end = cols;

            for (r = br; r < r_end; ++r) {
                int row_base = r * cols;
                c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + row_base + c), vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
                    hits += (int)__riscv_vcpop_m_b32(m, vl);
                    if (hits >= min_hits)
                        return 1;

                    c += (int)vl;
                }
            }
        }
    }

    return 0;
}
