/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5101
 * Dataset record id: teacher::codenet_c811d3107439b588_simple_seed::grounded_direct_v1
 * sample_id: codenet_c811d3107439b588_simple_seed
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
int simple_seed(const int (*restrict a)[5], int i) {
    int ret = 0;
    int l = 0;
    while (l < 5) {
        int r = l;
        while (r < 5 && a[i][l] == a[i][r]) {
            ++r;
        }
        int len = r - l;
        ret += (len >= 3) ? a[i][l] * len : 0;
        l = r;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int (*restrict a)[5], int i)
{
    const int32_t *row = (const int32_t *)a[i];

    int32_t contrib[5];
    contrib[0] = 0;
    contrib[1] = 0;
    contrib[2] = 0;
    contrib[3] = 0;
    contrib[4] = 0;

    int l = 0;
    while (l < 5) {
        int r = l + 1;
        int32_t v = row[l];
        while (r < 5 && row[r] == v) {
            ++r;
        }
        int len = r - l;
        if (len >= 3) {
            for (int k = l; k < r; ++k) {
                contrib[k] = v;
            }
        }
        l = r;
    }

    size_t vl = __riscv_vsetvl_e32m4(5);
    vint32m4_t x = __riscv_vle32_v_i32m4(contrib, vl);
    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t s = __riscv_vredsum_vs_i32m4_i32m1(x, acc0, vl);
    return __riscv_vmv_x_s_i32m1_i32(s);
}
