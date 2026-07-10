/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4462
 * Dataset record id: teacher::codenet_ac156711eb96f5ee_variant_b::grounded_direct_v1
 * sample_id: codenet_ac156711eb96f5ee_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int find_best_2x2_block_index(const int *matrix, int rows, int cols, int target_sum) {
    if (matrix == 0 || rows < 2 || cols < 2) {
        return -1;
    }

    int best_index = -1;
    long best_diff = 0;
    int initialized = 0;

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = matrix + r * cols;
        const int *row1 = row0 + cols;

        for (int c = 0; c < cols - 1; ++c) {
            long block_sum = (long)row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
            long diff = block_sum - (long)target_sum;
            if (diff < 0) {
                diff = -diff;
            }

            if (!initialized || diff < best_diff) {
                best_diff = diff;
                best_index = r * cols + c;
                initialized = 1;

                if (best_diff == 0) {
                    return best_index;
                }
            }
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_best_2x2_block_index(const int *matrix, int rows, int cols, int target_sum)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return -1;
    }

    int max_c = cols - 1;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    __riscv_vsetvl_e64m2(vlmax);
    vint64m2_t best_diff_vec = __riscv_vmv_v_x_i64m2(0x7fffffffffffffffLL, vlmax);
    vuint64m2_t best_idx_vec = __riscv_vmv_v_x_u64m2(0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = matrix + (ptrdiff_t)r * cols;
        const int *row1 = row0 + cols;

        int c = 0;
        while (c < max_c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_c - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

            vint64m2_t sum0 = __riscv_vwadd_vv_i64m2(v00, v01, vl);
            vint64m2_t sum1 = __riscv_vwadd_vv_i64m2(v10, v11, vl);

            __riscv_vsetvl_e64m2(vl);
            vint64m2_t sum = __riscv_vadd_vv_i64m2(sum0, sum1, vl);
            vint64m2_t diff = __riscv_vsub_vx_i64m2(sum, (long long)target_sum, vl);
            vbool32_t neg_m = __riscv_vmslt_vx_i64m2_b32(diff, 0, vl);
            vint64m2_t diff_neg =
                __riscv_vsub_vv_i64m2(__riscv_vmv_v_x_i64m2(0, vl), diff, vl);
            vint64m2_t diff_abs = __riscv_vmerge_vvm_i64m2(diff, diff_neg, neg_m, vl);

            vbool32_t better = __riscv_vmslt_vv_i64m2_b32(diff_abs, best_diff_vec, vl);
            vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
            vuint64m2_t idx = __riscv_vadd_vx_u64m2(
                vid, (unsigned long long)((long long)r * cols + c), vl);

            best_diff_vec = __riscv_vmerge_vvm_i64m2(best_diff_vec, diff_abs, better, vl);
            best_idx_vec = __riscv_vmerge_vvm_u64m2(best_idx_vec, idx, better, vl);

            c += (int)vl;
        }
    }

    __riscv_vsetvl_e64m2(vlmax);
    long long diff_buf[vlmax];
    unsigned long long idx_buf[vlmax];
    __riscv_vse64_v_i64m2((int64_t *)diff_buf, best_diff_vec, vlmax);
    __riscv_vse64_v_u64m2((uint64_t *)idx_buf, best_idx_vec, vlmax);

    long long best_diff = diff_buf[0];
    unsigned long long best_idx = idx_buf[0];
    for (size_t i = 1; i < vlmax; ++i) {
        long long d = diff_buf[i];
        unsigned long long idx = idx_buf[i];
        if (d < best_diff || (d == best_diff && idx < best_idx)) {
            best_diff = d;
            best_idx = idx;
        }
    }

    return (int)best_idx;
}
