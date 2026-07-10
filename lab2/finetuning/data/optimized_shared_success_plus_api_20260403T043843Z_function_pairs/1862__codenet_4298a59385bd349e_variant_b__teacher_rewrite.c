/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1862
 * Dataset record id: teacher::codenet_4298a59385bd349e_variant_b::grounded_direct_v1
 * sample_id: codenet_4298a59385bd349e_variant_b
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
int count_target_2x2_tiles(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int ret = 0;
    const int tile_h = 8;
    const int tile_w = 8;

    for (int rb = 0; rb < rows - 1; rb += tile_h) {
        int r_end = rb + tile_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int cb = 0; cb < cols - 1; cb += tile_w) {
            int c_end = cb + tile_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = rb; r < r_end; ++r) {
                const int *row0 = matrix + r * cols;
                const int *row1 = matrix + (r + 1) * cols;
                for (int c = cb; c < c_end; ++c) {
                    int sum = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
                    if (sum == target) {
                        ++ret;
                    }
                }
            }
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_tiles(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int ret = 0;
    const int tile_h = 8;
    const int tile_w = 8;

    for (int rb = 0; rb < rows - 1; rb += tile_h) {
        int r_end = rb + tile_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int cb = 0; cb < cols - 1; cb += tile_w) {
            int c_end = cb + tile_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = rb; r < r_end; ++r) {
                const int *row0 = matrix + r * cols;
                const int *row1 = matrix + (r + 1) * cols;

                int c = cb;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c, vl);
                    vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
                    vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c, vl);
                    vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);

                    vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    ret += (int)__riscv_vcpop_m_b32(m_eq, vl);

                    c += (int)vl;
                }
            }
        }
    }

    return ret;
}
