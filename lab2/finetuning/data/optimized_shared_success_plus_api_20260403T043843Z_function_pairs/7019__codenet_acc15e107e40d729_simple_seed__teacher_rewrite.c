/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7019
 * Dataset record id: teacher::codenet_acc15e107e40d729_simple_seed::grounded_direct_v1
 * sample_id: codenet_acc15e107e40d729_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int clear_stage_row_runs3(int *row, int n, int emp) {
    int conti = 0;
    int now = -1;
    int samecount = 0;
    for (int i = 0; i < n; ++i) {
        int v = row[i];
        if (v == now && v != -1) {
            samecount += 1;
            if (samecount == 3) {
                row[i - 2] = emp;
                row[i - 1] = emp;
                row[i] = emp;
                conti = 1;
            } else if (samecount > 3) {
                row[i] = emp;
                conti = 1;
            }
        } else {
            now = v;
            samecount = 1;
        }
    }
    return conti;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_stage_row_runs3(int *row, int n, int emp)
{
    int conti = 0;
    int32_t *row32 = (int32_t *)row;
    int32_t emp32 = (int32_t)emp;
    int i = 0;

    while (i < n) {
        int v = row[i];
        if (v == -1) {
            ++i;
            continue;
        }

        int j = i + 1;
        while (j < n && row[j] == v) {
            ++j;
        }

        int len = j - i;
        if (len >= 3) {
            conti = 1;
            int k = i;
            while (k < j) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(j - k));
                vint32m1_t vemp = __riscv_vmv_v_x_i32m1(emp32, vl);
                __riscv_vse32_v_i32m1(row32 + k, vemp, vl);
                k += (int)vl;
            }
        }

        i = j;
    }

    return conti;
}
