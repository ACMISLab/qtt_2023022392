/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0792
 * Dataset record id: teacher::codenet_105573e64ccd8bb5_simple_seed::grounded_direct_v1
 * sample_id: codenet_105573e64ccd8bb5_simple_seed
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
void fall_column_simple(int *col, int h) {
    int write = h - 1;
    for (int i = h - 1; i >= 0; --i) {
        int v = col[i];
        if (v == -10) {
            break;
        }
        if (v == -1) {
            col[i] = -10;
        } else {
            col[write] = v;
            if (write != i) {
                col[i] = -10;
            }
            --write;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall_column_simple(int *col, int h)
{
    if (h <= 0) return;

    int barrier = -1;
    for (int i = h - 1; i >= 0; --i) {
        if (col[i] == -10) {
            barrier = i;
            break;
        }
    }

    int start = barrier + 1;
    if (start >= h) return;

    int write = h - 1;
    int i = h - 1;
    while (i >= start) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(i - start + 1));
        int base = i - (int)vl + 1;

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(col + base), vl);
        vbool32_t m_keep = __riscv_vmsne_vx_i32m1_b32(v, -1, vl);
        vint32m1_t vkept = __riscv_vcompress_vm_i32m1(v, m_keep, vl);
        size_t kept = __riscv_vcpop_m_b32(m_keep, vl);

        vint32m1_t vfill = __riscv_vmv_v_x_i32m1(-10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(col + base), vfill, vl);

        if (kept) {
            int dest = write - (int)kept + 1;
            size_t vl2 = __riscv_vsetvl_e32m1(kept);
            __riscv_vse32_v_i32m1((int32_t *)(col + dest), vkept, vl2);
            write = dest - 1;
        }

        i = base - 1;
    }
}
