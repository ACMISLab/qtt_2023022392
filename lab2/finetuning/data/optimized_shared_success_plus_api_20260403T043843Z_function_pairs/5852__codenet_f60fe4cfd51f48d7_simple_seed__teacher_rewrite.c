/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5852
 * Dataset record id: teacher::codenet_f60fe4cfd51f48d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_f60fe4cfd51f48d7_simple_seed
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
void compact_row_nonneg(int *data, int n)
{
    for (int j = 0; j < 5; ++j) {
        int base = j * n;
        int t = n - 1;
        for (int i = n - 1; i >= 0; --i) {
            int v = data[base + i];
            if (v != -1) {
                data[base + t] = v;
                if (t != i) {
                    data[base + i] = 0;
                }
                --t;
            } else {
                data[base + i] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_row_nonneg(int *data, int n)
{
    if (n <= 0) {
        return;
    }

    for (int j = 0; j < 5; ++j) {
        int *row = data + j * n;
        int t = n - 1;
        size_t i = (size_t)n;

        while (i > 0) {
            size_t vl = __riscv_vsetvl_e32m1(i);
            i -= vl;

            int32_t *ptr = (int32_t *)(row + (int)i);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)ptr, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, (int32_t)-1, vl);
            size_t cnt = __riscv_vcpop_m_b32(m, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(ptr, vzero, vl);

            if (cnt) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m, vl);
                int out = t - (int)cnt + 1;
                size_t vl_out = __riscv_vsetvl_e32m1(cnt);
                __riscv_vse32_v_i32m1((int32_t *)(row + out), packed, vl_out);
                t = out - 1;
            }
        }
    }
}
