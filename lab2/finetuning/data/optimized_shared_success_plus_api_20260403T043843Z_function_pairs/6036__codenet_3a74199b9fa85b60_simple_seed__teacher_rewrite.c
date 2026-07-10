/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6036
 * Dataset record id: teacher::codenet_3a74199b9fa85b60_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3a74199b9fa85b60_simple_seed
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
int collapse_row_runs(int *restrict row, int w) {
    int ret = 0;
    int cnt = 0;

    for (int x = 0; x < w; ++x) {
        cnt += 1;
        if (x == w - 1 || row[x] != row[x + 1]) {
            if (row[x] != -1 && cnt >= 3) {
                ret += row[x] * cnt;
                for (int i = 0; i < cnt; ++i) {
                    row[x - i] = -1;
                }
            }
            cnt = 0;
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collapse_row_runs(int *restrict row, int w)
{
    int ret = 0;
    int x = 0;
    int32_t *row32 = (int32_t *)row;

    while (x < w) {
        int v = row[x];
        int start = x;
        x += 1;
        while (x < w && row[x] == v) {
            x += 1;
        }

        int cnt = x - start;
        if (v != -1 && cnt >= 3) {
            ret += v * cnt;

            int i = 0;
            while (i < cnt) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - i));
                vint32m1_t vfill = __riscv_vmv_v_x_i32m1(-1, vl);
                __riscv_vse32_v_i32m1(row32 + start + i, vfill, vl);
                i += (int)vl;
            }
        }
    }

    return ret;
}
