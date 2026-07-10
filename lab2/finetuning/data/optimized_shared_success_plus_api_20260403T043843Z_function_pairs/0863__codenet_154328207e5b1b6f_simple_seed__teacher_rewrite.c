/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0863
 * Dataset record id: teacher::codenet_154328207e5b1b6f_simple_seed::grounded_direct_v1
 * sample_id: codenet_154328207e5b1b6f_simple_seed
 * split: train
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
void apply_gravity_column(int *col, int h) {
    int write = h - 1;
    for (int read = h - 1; read >= 0; --read) {
        int v = col[read];
        if (v != -1) {
            col[write] = v;
            if (write != read) {
                col[read] = 0;
            }
            --write;
        }
    }
    for (int i = write; i >= 0; --i) {
        col[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_gravity_column(int *col, int h)
{
    if (h <= 0) return;

    int out = h;
    int read = h;
    while (read > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)read);
        read -= (int)vl;

        int32_t *base = (int32_t *)(col + read);
        vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
        vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(v, -1, vl);
        size_t cnt = __riscv_vcpop_m_b32(keep, vl);

        if (cnt) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, keep, vl);
            out -= (int)cnt;
            size_t vl_store = __riscv_vsetvl_e32m1(cnt);
            __riscv_vse32_v_i32m1((int32_t *)(col + out), packed, vl_store);
        }
    }

    for (int i = 0; i < out; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(out - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(col + i), vz, vl);
        i += (int)vl;
    }
}
