/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5031
 * Dataset record id: teacher::codenet_c4f542f5cf2764d1_simple_seed::grounded_direct_v1
 * sample_id: codenet_c4f542f5cf2764d1_simple_seed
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
int simple_seed(int sum, const int *up, int R, int (*calc)(int, int)) {
    int ret = sum;
    for (int i = 1; i < (1 << R); ++i) {
        int ts = sum;
        for (int j = 0; j < R; ++j) {
            if (i & (1 << j)) {
                ts += up[j];
            }
        }
        int v = calc(i, ts);
        ret = (ret > v) ? ret : v;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int sum, const int *up, int R, int (*calc)(int, int))
{
    int limit = (1 << R);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(sum, vlmax);

    for (int i = 1; i < limit; i += (int)vlmax) {
        size_t vl = (size_t)(limit - i);
        if (vl > vlmax)
            vl = vlmax;

        int32_t vbuf[vlmax];
        for (size_t k = 0; k < vl; ++k) {
            const int idx = i + (int)k;
            int ts = sum;
            for (int j = 0; j < R; ++j) {
                if (idx & (1 << j))
                    ts += up[j];
            }
            vbuf[k] = (int32_t)calc(idx, ts);
        }
        for (size_t k = vl; k < vlmax; ++k)
            vbuf[k] = (int32_t)sum;

        vint32m1_t vvals = __riscv_vle32_v_i32m1(vbuf, vlmax);
        vmax = __riscv_vmax_vv_i32m1(vmax, vvals, vlmax);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(sum, vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
