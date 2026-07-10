/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6278
 * Dataset record id: teacher::codenet_e5281593779fdb77_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e5281593779fdb77_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void update_memo_counts(int max_n, int max_j, const int *restrict plc_vals, int *restrict memo, int *restrict memo_odd) {
    for (int i = 1; i <= max_j; ++i) {
        int p = plc_vals[i];
        if (p >= 1 && p <= max_n) {
            memo_odd[p] = 1;
        }
    }

    for (int i = 1; i <= max_n; ++i) {
        for (int j = 1; j <= max_j && plc_vals[j] <= i; ++j) {
            int p = plc_vals[j];
            int cand = memo[i - p] + 1;
            memo[i] = (memo[i] < cand) ? memo[i] : cand;

            int cand_odd = memo_odd[i - p] + 1;
            memo_odd[i] = (p & 1) ? ((memo_odd[i] < cand_odd) ? memo_odd[i] : cand_odd) : memo_odd[i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_memo_counts(int max_n, int max_j, const int *restrict plc_vals, int *restrict memo, int *restrict memo_odd)
{
    for (int i = 1; i <= max_j; ++i) {
        int p = plc_vals[i];
        if (p >= 1 && p <= max_n) {
            memo_odd[p] = 1;
        }
    }

    for (int j = 1; j <= max_j; ++j) {
        int p = plc_vals[j];
        if (p < 1) {
            continue;
        }
        if (p > max_n) {
            break;
        }

        for (int i = p; i <= max_n; ) {
            int remaining = max_n - i + 1;
            size_t avl = (size_t)remaining;
            if ((size_t)p < avl) {
                avl = (size_t)p;
            }
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(memo + (i - p)), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(memo + i), vl);
            vint32m1_t vnew = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
            __riscv_vse32_v_i32m1((int32_t *)(memo + i), vnew, vl);

            if (p & 1) {
                vint32m1_t vprev_odd = __riscv_vle32_v_i32m1((const int32_t *)(memo_odd + (i - p)), vl);
                vint32m1_t vcand_odd = __riscv_vadd_vx_i32m1(vprev_odd, 1, vl);
                vint32m1_t vcur_odd = __riscv_vle32_v_i32m1((const int32_t *)(memo_odd + i), vl);
                vint32m1_t vnew_odd = __riscv_vmin_vv_i32m1(vcur_odd, vcand_odd, vl);
                __riscv_vse32_v_i32m1((int32_t *)(memo_odd + i), vnew_odd, vl);
            }

            i += (int)vl;
        }
    }
}
