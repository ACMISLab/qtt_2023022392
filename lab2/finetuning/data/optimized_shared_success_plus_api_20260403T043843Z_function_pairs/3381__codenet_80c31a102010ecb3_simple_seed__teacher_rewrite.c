/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3381
 * Dataset record id: teacher::codenet_80c31a102010ecb3_simple_seed::grounded_direct_v1
 * sample_id: codenet_80c31a102010ecb3_simple_seed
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
int accumulate_and_mark(int *restrict g, int cols, int i, int k, int j, int res) {
    int d = k - i;
    if (d >= 3) {
        for (int l = i; l < k; ++l) {
            res += g[l * cols + j];
            g[l * cols + j] = -1;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_and_mark(int *restrict g, int cols, int i, int k, int j, int res)
{
    int d = k - i;
    if (d >= 3) {
        if (cols != 0) {
            const int n = d;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
            const int step = (int)vlmax;
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            const vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);

            int tail_sum = 0;
            int offset = 0;

            if (cols == 1) {
                int32_t *base = (int32_t *)(g + (i + j));
                while (offset + step <= n) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(base + offset, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                    __riscv_vse32_v_i32m1(base + offset, vneg1, vlmax);
                    offset += step;
                }
                while (offset < n) {
                    tail_sum += base[offset];
                    base[offset] = -1;
                    ++offset;
                }
            } else {
                int32_t *base = (int32_t *)(g + (ptrdiff_t)i * cols + j);
                const ptrdiff_t byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
                while (offset + step <= n) {
                    int32_t *p = base + (ptrdiff_t)offset * cols;
                    vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                    __riscv_vsse32_v_i32m1(p, byte_stride, vneg1, vlmax);
                    offset += step;
                }
                while (offset < n) {
                    int idx = (i + offset) * cols + j;
                    tail_sum += g[idx];
                    g[idx] = -1;
                    ++offset;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t sum = 0;
            __riscv_vse32_v_i32m1(&sum, vred, (size_t)1);
            res += (int)sum + tail_sum;
        } else {
            for (int l = i; l < k; ++l) {
                int idx = l * cols + j;
                res += g[idx];
                g[idx] = -1;
            }
        }
    }
    return res;
}
