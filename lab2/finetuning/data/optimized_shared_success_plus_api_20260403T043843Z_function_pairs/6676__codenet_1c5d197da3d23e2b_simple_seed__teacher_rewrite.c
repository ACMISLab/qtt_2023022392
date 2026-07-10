/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6676
 * Dataset record id: teacher::codenet_1c5d197da3d23e2b_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c5d197da3d23e2b_simple_seed
 * split: val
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
int simple_seed(const int *data, int r, int c) {
    int res = 0;
    for (int i = 0; i < c; i++) {
        int x = 0;
        for (int j = 0; j < r; j++) {
            x += data[j * c + i];
        }
        res += (x < (r - x)) ? x : (r - x);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *data, int r, int c)
{
    if (c <= 0) {
        return 0;
    }

    if (r <= 0) {
        int res = 0;
        for (int i = 0; i < c; ++i) {
            res += r;
        }
        return res;
    }

    const size_t cs = (size_t)c;
    size_t i = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1(cs);
    vint32m1_t vres = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (; i + vlmax <= cs; i += vlmax) {
        vint32m1_t x_vec = __riscv_vmv_v_x_i32m1(0, vlmax);

        const int32_t *base = (const int32_t *)(data + i);
        for (int j = 0; j < r; ++j) {
            const int32_t *ptr = base + (size_t)j * cs;
            vint32m1_t v = __riscv_vle32_v_i32m1(ptr, vlmax);
            x_vec = __riscv_vadd_vv_i32m1(x_vec, v, vlmax);
        }

        vint32m1_t y_vec = __riscv_vrsub_vx_i32m1(x_vec, r, vlmax);
        vint32m1_t m_vec = __riscv_vmin_vv_i32m1(x_vec, y_vec, vlmax);
        vres = __riscv_vadd_vv_i32m1(vres, m_vec, vlmax);
    }

    const size_t rem = cs - i;
    if (rem) {
        const size_t vl = __riscv_vsetvl_e32m1(rem);
        vint32m1_t x_vec = __riscv_vmv_v_x_i32m1(0, vl);

        const int32_t *base = (const int32_t *)(data + i);
        for (int j = 0; j < r; ++j) {
            const int32_t *ptr = base + (size_t)j * cs;
            vint32m1_t v = __riscv_vle32_v_i32m1(ptr, vl);
            x_vec = __riscv_vadd_vv_i32m1(x_vec, v, vl);
        }

        vint32m1_t y_vec = __riscv_vrsub_vx_i32m1(x_vec, r, vl);
        vint32m1_t m_vec = __riscv_vmin_vv_i32m1(x_vec, y_vec, vl);
        vres = __riscv_vadd_vv_i32m1(vres, m_vec, vl);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vres, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
