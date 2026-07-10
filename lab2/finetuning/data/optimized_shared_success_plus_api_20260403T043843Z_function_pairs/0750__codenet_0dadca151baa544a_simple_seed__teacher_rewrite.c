/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0750
 * Dataset record id: teacher::codenet_0dadca151baa544a_simple_seed::grounded_direct_v1
 * sample_id: codenet_0dadca151baa544a_simple_seed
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
void simple_seed(int H, int W, int *restrict field) {
    if (H <= 0 || W <= 0 || !field) {
        return;
    }

    for (int i = 0; i < H; ++i) {
        int target = 0;
        int right = 0;
        int count = 0;
        int base = i * W;

        for (int j = 1; j < W; ++j) {
            int cur = field[base + j];
            int prev = field[base + j - 1];
            count = (cur == prev) ? (count + 1) : 0;
            if (count > 1) {
                target = cur;
                right = j;
            }
        }

        for (int j = right; j >= 0; --j) {
            int idx = base + j;
            int v = field[idx];
            field[idx] = (v == target) ? 0 : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int H, int W, int *restrict field)
{
    if (H <= 0 || W <= 0 || !field) {
        return;
    }

    for (int i = 0; i < H; ++i) {
        int target = 0;
        int right = 0;
        int count = 0;
        int base = i * W;

        for (int j = 1; j < W; ++j) {
            int cur = field[base + j];
            int prev = field[base + j - 1];
            count = (cur == prev) ? (count + 1) : 0;
            if (count > 1) {
                target = cur;
                right = j;
            }
        }

        size_t prefix_len = (size_t)right + 1;
        size_t pos = 0;
        while (pos < prefix_len) {
            size_t vl = __riscv_vsetvl_e32m1(prefix_len - pos);

            int32_t *p = (int32_t *)(field + base + (int)pos);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)target, vl);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1_m(m, p, z, vl);

            pos += vl;
        }
    }
}
