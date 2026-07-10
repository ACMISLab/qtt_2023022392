/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4174
 * Dataset record id: teacher::codenet_a02c3e9e8198cd95_simple_seed::grounded_direct_v1
 * sample_id: codenet_a02c3e9e8198cd95_simple_seed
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
int clear_horizontal_run(int *restrict ts, int W, int y, int x) {
    int res = 0;
    int *restrict row = ts + y * W;
    if (x >= 0 && x + 2 < W &&
        row[x] == row[x + 1] &&
        row[x] == row[x + 2]) {
        int n = row[x];
        for (int x2 = x; x2 < W && row[x2] == n; ++x2) {
            row[x2] = 0;
        }
        res = 1;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_horizontal_run(int *restrict ts, int W, int y, int x)
{
    int res = 0;
    int *restrict row = ts + y * W;

    if (x >= 0 && x + 2 < W &&
        row[x] == row[x + 1] &&
        row[x] == row[x + 2]) {
        int n = row[x];

        int x2 = x;
        while (x2 < W) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - x2));
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + x2), vl);
            vbool32_t mneq = __riscv_vmsne_vx_i32m1_b32(vrow, (int32_t)n, vl);
            long first = __riscv_vfirst_m_b32(mneq, vl);
            if (first < 0) {
                x2 += (int)vl;
                continue;
            }
            x2 += (int)first;
            break;
        }
        int len = x2 - x;

        for (int i = 0; i < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1((int32_t)0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + x + i), vz, vl);
            i += (int)vl;
        }

        res = 1;
    }

    return res;
}
