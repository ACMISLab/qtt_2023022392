/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4235
 * Dataset record id: teacher::codenet_a2ae55dc7a69c62f_simple_seed::grounded_direct_v1
 * sample_id: codenet_a2ae55dc7a69c62f_simple_seed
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
int clear_run_simple(int *restrict col, int W, int j) {
    int cleared = 0;
    int f = col[j];
    if (f && j + 3 <= W) {
        int cnt = 0;
        for (int k = j; k < W && col[k] == f; ++k) {
            ++cnt;
        }
        if (cnt > 2) {
            for (int k = j; k < W && col[k] == f; ++k) {
                col[k] = 0;
                ++cleared;
            }
        }
    }
    return cleared;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_run_simple(int *restrict col, int W, int j)
{
    int cleared = 0;
    int f = col[j];

    if (f && j + 3 <= W) {
        int cnt = 0;
        int k = j;

        while (k < W) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - k));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(col + k), vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, f, vl);
            vbool32_t mneq = __riscv_vmnot_m_b32(meq, vl);
            long first_neq = __riscv_vfirst_m_b32(mneq, vl);

            if (first_neq < 0) {
                cnt += (int)vl;
                k += (int)vl;
            } else {
                cnt += (int)first_neq;
                break;
            }
        }

        if (cnt > 2) {
            int end = j + cnt;
            int idx = j;
            while (idx < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - idx));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(col + idx), vz, vl);
                idx += (int)vl;
                cleared += (int)vl;
            }
        }
    }

    return cleared;
}
