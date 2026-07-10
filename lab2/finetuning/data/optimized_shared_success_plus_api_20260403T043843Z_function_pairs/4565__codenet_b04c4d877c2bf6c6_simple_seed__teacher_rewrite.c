/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4565
 * Dataset record id: teacher::codenet_b04c4d877c2bf6c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_b04c4d877c2bf6c6_simple_seed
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
void compact_nonzero_column(int *restrict col, int H) {
    int write = 0;
    for (int h = 0; h < H; ++h) {
        int x = col[h];
        if (x != 0) {
            int t = col[write];
            col[write] = x;
            col[h] = t;
            ++write;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_nonzero_column(int *restrict col, int H)
{
    if (H <= 0) {
        return;
    }

    int write = 0;
    for (int h = 0; h < H; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(H - h));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(col + h), vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);
        size_t kept = (size_t)__riscv_vcpop_m_b32(m_nz, vl);
        if (kept) {
            vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(vx, m_nz, vl);
            __riscv_vse32_v_i32m1((int32_t *)(col + write), vcomp, kept);
            write += (int)kept;
        }
        h += (int)vl;
    }

    for (int i = write; i < H; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(H - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(col + i), vz, vl);
        i += (int)vl;
    }
}
