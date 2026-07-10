/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3605
 * Dataset record id: teacher::codenet_8a819e446eb1b17f_simple_seed::grounded_direct_v1
 * sample_id: codenet_8a819e446eb1b17f_simple_seed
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
int process_pazzle_run(int W, int *restrict row, int l, int *restrict ret) {
    int r = l;
    for (; r < W && row[l] == row[r]; ++r) {
    }
    if (r - l >= 3) {
        *ret += row[l] * (r - l);
        for (; l < r; ++l) {
            row[l] = 0;
        }
    }
    l = r;
    return l;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int process_pazzle_run(int W, int *restrict row, int l, int *restrict ret)
{
    int r = l;
    if (l >= W) {
        return l;
    }

    const int v = row[l];
    while (r < W) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(W - r));
        vint32m1_t vr = __riscv_vle32_v_i32m1((const int32_t *)(row + r), vl);
        vbool32_t mneq = __riscv_vmsne_vx_i32m1_b32(vr, v, vl);
        long first = __riscv_vfirst_m_b32(mneq, vl);
        if (first >= 0) {
            r += (int)first;
            break;
        }
        r += (int)vl;
    }

    int run = r - l;
    if (run >= 3) {
        *ret += v * run;
        for (int i = l; i < r; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + i), vz, vl);
            i += (int)vl;
        }
    }

    return r;
}
