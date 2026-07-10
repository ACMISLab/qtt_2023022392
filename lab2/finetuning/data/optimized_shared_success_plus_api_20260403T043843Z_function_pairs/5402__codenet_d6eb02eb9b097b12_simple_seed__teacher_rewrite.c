/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5402
 * Dataset record id: teacher::codenet_d6eb02eb9b097b12_simple_seed::grounded_direct_v1
 * sample_id: codenet_d6eb02eb9b097b12_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int solve(int r, int c, const int *keel, const int *senbei) {
    int ma = 0;
    for (int col = 0; col < c; ++col) {
        int ones = 0;
        for (int row = 0; row < r; ++row) {
            int v = senbei[row * c + col];
            ones += keel[row] ? (1 - v) : v;
        }
        ma += (ones > r - ones) ? ones : (r - ones);
    }
    return ma;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int r, int c, const int *keel, const int *senbei)
{
    if (r <= 0 || c <= 0) return 0;

    size_t c_size = (size_t)c;
    int32_t *ones_buf = (int32_t *)__builtin_alloca(c_size * sizeof(int32_t));

    {
        size_t idx = 0;
        while (idx < c_size) {
            size_t vl = __riscv_vsetvl_e32m1(c_size - idx);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(ones_buf + idx), vz, vl);
            idx += vl;
        }
    }

    for (int row = 0; row < r; ++row) {
        int flip = keel[row] ? 1 : 0;
        const int32_t *row_ptr = (const int32_t *)(senbei + (size_t)row * c_size);

        size_t idx = 0;
        if (flip) {
            while (idx < c_size) {
                size_t vl = __riscv_vsetvl_e32m1(c_size - idx);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + idx), vl);
                vint32m1_t negv = __riscv_vmul_vx_i32m1(v, -1, vl);
                vint32m1_t t = __riscv_vadd_vx_i32m1(negv, 1, vl);

                vint32m1_t acc = __riscv_vle32_v_i32m1((const int32_t *)(ones_buf + idx), vl);
                vint32m1_t sum = __riscv_vadd_vv_i32m1(acc, t, vl);
                __riscv_vse32_v_i32m1((int32_t *)(ones_buf + idx), sum, vl);
                idx += vl;
            }
        } else {
            while (idx < c_size) {
                size_t vl = __riscv_vsetvl_e32m1(c_size - idx);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + idx), vl);

                vint32m1_t acc = __riscv_vle32_v_i32m1((const int32_t *)(ones_buf + idx), vl);
                vint32m1_t sum = __riscv_vadd_vv_i32m1(acc, v, vl);
                __riscv_vse32_v_i32m1((int32_t *)(ones_buf + idx), sum, vl);
                idx += vl;
            }
        }
    }

    int ma = 0;
    for (int col = 0; col < c; ++col) {
        int ones = (int)ones_buf[col];
        int other = r - ones;
        ma += (ones > other) ? ones : other;
    }
    return ma;
}
