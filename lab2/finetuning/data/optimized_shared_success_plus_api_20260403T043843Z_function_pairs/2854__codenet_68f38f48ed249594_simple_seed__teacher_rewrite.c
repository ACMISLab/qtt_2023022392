/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2854
 * Dataset record id: teacher::codenet_68f38f48ed249594_simple_seed::grounded_direct_v1
 * sample_id: codenet_68f38f48ed249594_simple_seed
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
int ready(int x, int r, int c, const int *field, int *_field){
    for (int k = 0; k < r * c; ++k) {
        int row = r - 1 - k / c;
        int idx = row * c + (k % c);
        int bit = (x >> (k / c)) & 1;
        int v = field[idx];
        _field[idx] = bit ? (v == 0) : v;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ready(int x, int r, int c, const int *field, int *_field)
{
    if (r <= 0 || c <= 0) return 0;

    const int32_t *src = (const int32_t *)field;
    int32_t *dst = (int32_t *)_field;
    size_t ncols = (size_t)c;

    for (int row = r - 1, g = 0; row >= 0; --row, ++g) {
        int bit = (x >> g) & 1;
        size_t base = (size_t)row * (size_t)c;

        const int32_t *p = src + base;
        int32_t *q = dst + base;
        size_t rem = ncols;

        if (!bit) {
            while (rem) {
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                __riscv_vse32_v_i32m1(q, v, vl);
                p += vl;
                q += vl;
                rem -= vl;
            }
        } else {
            while (rem) {
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t out = __riscv_vmerge_vxm_i32m1(zeros, 1, m, vl);
                __riscv_vse32_v_i32m1(q, out, vl);
                p += vl;
                q += vl;
                rem -= vl;
            }
        }
    }

    return 0;
}
