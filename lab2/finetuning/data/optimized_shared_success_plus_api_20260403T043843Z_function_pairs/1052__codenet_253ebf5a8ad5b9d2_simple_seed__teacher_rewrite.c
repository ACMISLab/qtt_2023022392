/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1052
 * Dataset record id: teacher::codenet_253ebf5a8ad5b9d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_253ebf5a8ad5b9d2_simple_seed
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
int simple_seed(int s, int n, int o, int lb, int *restrict y_values, int max_values) {
    int ub = (1 + (s + 200) / (100 + o)) * 100;
    int y_count = 0;

    for (int c = lb; c <= ub; c += 100) {
        for (int a = 100; a <= c - 100; a += 100) {
            int b = c - a;
            int x0 = a * (100 + o) / 10000 * 100;
            int x1 = b * (100 + o) / 10000 * 100;
            int x = x0 + x1;

            if (x == s) {
                int y0 = a * (100 + n) / 10000 * 100;
                int y1 = b * (100 + n) / 10000 * 100;
                int y = y0 + y1;
                int exists = 0;

                for (int i = 0; i < y_count; ++i) {
                    exists |= (y_values[i] == y);
                }

                if (!exists && y_count < max_values) {
                    y_values[y_count] = y;
                    y_count += 1;
                }
            }
        }
    }

    return y_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int s, int n, int o, int lb, int *restrict y_values, int max_values)
{
    int ko = 100 + o;
    int kn = 100 + n;
    int ub = (1 + (s + 200) / ko) * 100;
    int y_count = 0;

    for (int c = lb; c <= ub; c += 100) {
        for (int a = 100; a <= c - 100; a += 100) {
            int b = c - a;
            int x0 = (a * ko) / 10000;
            int x1 = (b * ko) / 10000;
            int x = (x0 + x1) * 100;

            if (x == s) {
                int y0 = (a * kn) / 10000;
                int y1 = (b * kn) / 10000;
                int y = (y0 + y1) * 100;

                int exists = 0;
                if (y_count > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)y_count);
                    vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0, vl);
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);

                    for (int i = 0; i < y_count; i += (int)vl) {
                        int remaining = y_count - i;
                        vbool32_t m =
                            __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);
                        vint32m1_t vy =
                            __riscv_vle32_v_i32m1_m(m, (const int32_t *)(y_values + i), vl);
                        vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vy, y, vl);
                        vbool32_t eq_m = __riscv_vmand_mm_b32(eq, m, vl);
                        vuint32m1_t match = __riscv_vmerge_vxm_u32m1(vzero, 1u, eq_m, vl);
                        acc = __riscv_vor_vv_u32m1(acc, match, vl);
                    }

                    vbool32_t any = __riscv_vmsne_vx_u32m1_b32(acc, 0, vl);
                    exists = __riscv_vcpop_m_b32(any, vl) != 0;
                }

                if (!exists && y_count < max_values) {
                    y_values[y_count] = y;
                    y_count += 1;
                }
            }
        }
    }

    return y_count;
}
