/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1371
 * Dataset record id: teacher::codenet_311cb4be7426fbbf_simple_seed::grounded_direct_v1
 * sample_id: codenet_311cb4be7426fbbf_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void dfs(int a, int b, int w, int h, int *restrict c) {
    for (int k = 0; k < 9; ++k) {
        int A = a + k / 3 - 1;
        int B = b + k % 3 - 1;
        if ((unsigned)A < (unsigned)w && (unsigned)B < (unsigned)h) {
            int idx = A * h + B;
            int v = c[idx];
            c[idx] = (v != 0) ? 0 : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int a, int b, int w, int h, int *restrict c)
{
    if (w > 0 && h > 0) {
        int firstB = b - 1;
        if (firstB < 0) firstB = 0;
        int lastB = b + 1;
        if (lastB >= h) lastB = h - 1;

        int col_count = lastB - firstB + 1;
        if (col_count <= 0) return;

        size_t vl = __riscv_vsetvl_e32m1((size_t)col_count);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);

        int A0 = a - 1;
        if ((unsigned)A0 < (unsigned)w) {
            __riscv_vse32_v_i32m1((int32_t *)(c + (A0 * h + firstB)), vz, vl);
        }
        int A1 = a;
        if ((unsigned)A1 < (unsigned)w) {
            __riscv_vse32_v_i32m1((int32_t *)(c + (A1 * h + firstB)), vz, vl);
        }
        int A2 = a + 1;
        if ((unsigned)A2 < (unsigned)w) {
            __riscv_vse32_v_i32m1((int32_t *)(c + (A2 * h + firstB)), vz, vl);
        }
        return;
    }

    for (int k = 0; k < 9; ++k) {
        int A = a + k / 3 - 1;
        int B = b + k % 3 - 1;
        if ((unsigned)A < (unsigned)w && (unsigned)B < (unsigned)h) {
            c[A * h + B] = 0;
        }
    }
}
