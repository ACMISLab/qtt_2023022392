/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6926
 * Dataset record id: teacher::codenet_83b478c9fbf2dab6_variant_b::grounded_direct_v1
 * sample_id: codenet_83b478c9fbf2dab6_variant_b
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
int count_neighborhood_patterns(const int *matrix, int rows, int cols, int pick, int target) {
    if (matrix == 0 || rows < 3 || cols < 3 || pick < 0 || pick > 9) {
        return 0;
    }

    int total = 0;
    int window[9];

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int k = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    window[k++] = matrix[base + dc];
                }
            }

            for (int mask = 0; mask < (1 << 9); ++mask) {
                int bits = 0;
                int sum = 0;
                for (int i = 0; i < 9; ++i) {
                    if (mask & (1 << i)) {
                        ++bits;
                        sum += window[i];
                    }
                }
                if (bits == pick && sum == target) {
                    ++total;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_patterns(const int *matrix, int rows, int cols, int pick, int target)
{
    if (matrix == 0 || rows < 3 || cols < 3 || pick < 0 || pick > 9) {
        return 0;
    }

    uint16_t masks_by_pick[512];
    int mask_count = 0;
    for (int mask = 0; mask < (1 << 9); ++mask) {
        int bits = 0;
        int m = mask;
        while (m) {
            m &= (m - 1);
            ++bits;
        }
        if (bits == pick) {
            masks_by_pick[mask_count++] = (uint16_t)mask;
        }
    }

    int total = 0;
    int window[9];

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int k = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols + (c - 1);
                window[k++] = matrix[base + 0];
                window[k++] = matrix[base + 1];
                window[k++] = matrix[base + 2];
            }

            int cell_hits = 0;
            int idx = 0;
            while (idx < mask_count) {
                size_t vl = __riscv_vsetvl_e16m1((size_t)(mask_count - idx));
                vuint16m1_t mv = __riscv_vle16_v_u16m1((const uint16_t *)(masks_by_pick + idx), vl);

                vint32m2_t sumv = __riscv_vmv_v_x_i32m2(0, vl);

                for (int j = 0; j < 9; ++j) {
                    vuint16m1_t bit = __riscv_vand_vx_u16m1(__riscv_vsrl_vx_u16m1(mv, (unsigned)j, vl), 1u, vl);
                    vbool16_t mb = __riscv_vmsne_vx_u16m1_b16(bit, 0, vl);
                    sumv = __riscv_vadd_vx_i32m2_m(mb, sumv, window[j], vl);
                }

                vbool16_t match = __riscv_vmseq_vx_i32m2_b16(sumv, target, vl);
                cell_hits += (int)__riscv_vcpop_m_b16(match, vl);

                idx += (int)vl;
            }

            total += cell_hits;
        }
    }

    return total;
}
