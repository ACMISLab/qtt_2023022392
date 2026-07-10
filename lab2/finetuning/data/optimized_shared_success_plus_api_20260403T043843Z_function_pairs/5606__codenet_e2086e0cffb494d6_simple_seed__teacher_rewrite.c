/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5606
 * Dataset record id: teacher::codenet_e2086e0cffb494d6_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2086e0cffb494d6_simple_seed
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
int scan_row_matches(const int *restrict row, int cols, int p, int *restrict tmp, int cnt) {
    if (p == 0) {
        return cnt;
    }

    int active = 1;
    for (int w = 3; w < cols; ++w) {
        int match = active && (row[w] == p);
        cnt += match;
        tmp[w] = match ? 0 : tmp[w];
        active = match;
    }

    active = 1;
    for (int w = 1; w >= 0; --w) {
        int match = active && (row[w] == p);
        cnt += match;
        tmp[w] = match ? 0 : tmp[w];
        active = match;
    }

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_row_matches(const int *restrict row, int cols, int p, int *restrict tmp, int cnt)
{
    if (p == 0) {
        return cnt;
    }

    if (cols > 3 && row[3] == p) {
        int w = 3;
        int run_len = 0;

        while (w < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - w));
            vint32m1_t vrow = __riscv_vle32_v_i32m1(row + w, vl);
            vbool32_t neq = __riscv_vmsne_vx_i32m1_b32(vrow, (int32_t)p, vl);
            long idx = __riscv_vfirst_m_b32(neq, vl);
            if (idx >= 0) {
                run_len = (w + (int)idx) - 3;
                break;
            }
            w += (int)vl;
        }
        if (w >= cols) {
            run_len = cols - 3;
        }

        cnt += run_len;
        int t = 3;
        int remaining = run_len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(tmp + t, vzero, vl);
            t += (int)vl;
            remaining -= (int)vl;
        }
    }

    int active = 1;
    for (int w = 1; w >= 0; --w) {
        int match = active && (row[w] == p);
        cnt += match;
        tmp[w] = match ? 0 : tmp[w];
        active = match;
    }

    return cnt;
}
