/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1097
 * Dataset record id: teacher::codenet_270c0e51f2aa8805_simple_seed::grounded_direct_v1
 * sample_id: codenet_270c0e51f2aa8805_simple_seed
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
void Deleter(int *restrict row, int x) {
    int t = row[x];
    while (row[x] == t && x < 5) {
        row[x] = 0;
        ++x;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Deleter(int *restrict row, int x)
{
    if (x < 0 || x >= 5) {
        return;
    }

    int t = row[x];
    size_t remaining = (size_t)(5 - x);
    size_t vl = __riscv_vsetvl_e32m1(remaining);

    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + x), vl);
    vbool32_t mneq = __riscv_vmsne_vx_i32m1_b32(v, t, vl);
    long first_neq = __riscv_vfirst_m_b32(mneq, vl);

    size_t run = (first_neq < 0) ? vl : (size_t)first_neq;
    if (run == 0) {
        return;
    }

    size_t vlz = __riscv_vsetvl_e32m1(run);
    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlz);
    __riscv_vse32_v_i32m1((int32_t *)(row + x), vz, vlz);
}
