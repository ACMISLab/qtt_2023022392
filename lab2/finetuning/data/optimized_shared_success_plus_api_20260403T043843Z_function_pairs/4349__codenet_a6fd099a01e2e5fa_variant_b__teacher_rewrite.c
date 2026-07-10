/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4349
 * Dataset record id: teacher::codenet_a6fd099a01e2e5fa_variant_b::grounded_direct_v1
 * sample_id: codenet_a6fd099a01e2e5fa_variant_b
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
int count_repairable_blocks(const int *capacity,
                           const int *current,
                           int rows,
                           int cols,
                           int block_rows,
                           int block_cols,
                           int additional_units,
                           int *block_need) {
    if (!capacity || !current || !block_need ||
        rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0 ||
        additional_units < 0) {
        return 0;
    }

    int block_count = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int need = 0;
            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row_base + c;
                    int deficit = capacity[idx] - current[idx];
                    if (deficit > 0) {
                        need += deficit;
                    }
                }
            }

            block_need[block_count++] = need;
        }
    }

    for (int i = 1; i < block_count; ++i) {
        int key = block_need[i];
        int j = i - 1;
        while (j >= 0 && block_need[j] > key) {
            block_need[j + 1] = block_need[j];
            --j;
        }
        block_need[j + 1] = key;
    }

    int repaired_blocks = 0;
    for (int i = 0; i < block_count; ++i) {
        if (additional_units < block_need[i]) {
            break;
        }
        additional_units -= block_need[i];
        ++repaired_blocks;
    }

    return repaired_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_repairable_blocks(const int *capacity, const int *current, int rows, int cols, int block_rows, int block_cols, int additional_units, int *block_need)
{
    if (!capacity || !current || !block_need ||
        rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0 ||
        additional_units < 0) {
        return 0;
    }

    int block_count = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    const int32_t *cap_ptr = (const int32_t *)(capacity + row_base + c);
                    const int32_t *cur_ptr = (const int32_t *)(current + row_base + c);

                    vint32m1_t vcap = __riscv_vle32_v_i32m1(cap_ptr, vl);
                    vint32m1_t vcur = __riscv_vle32_v_i32m1(cur_ptr, vl);
                    vint32m1_t vdef = __riscv_vsub_vv_i32m1(vcap, vcur, vl);
                    vint32m1_t vpos = __riscv_vmax_vx_i32m1(vdef, 0, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vl);

                    c += (int)vl;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int need = __riscv_vmv_x_s_i32m1_i32(vsum);
            block_need[block_count++] = need;
        }
    }

    for (int i = 1; i < block_count; ++i) {
        int key = block_need[i];
        int j = i - 1;
        while (j >= 0 && block_need[j] > key) {
            block_need[j + 1] = block_need[j];
            --j;
        }
        block_need[j + 1] = key;
    }

    int repaired_blocks = 0;
    for (int i = 0; i < block_count; ++i) {
        if (additional_units < block_need[i]) {
            break;
        }
        additional_units -= block_need[i];
        ++repaired_blocks;
    }

    return repaired_blocks;
}
