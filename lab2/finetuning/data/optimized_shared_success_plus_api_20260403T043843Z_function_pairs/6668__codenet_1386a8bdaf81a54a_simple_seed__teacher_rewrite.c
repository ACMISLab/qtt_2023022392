/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6668
 * Dataset record id: teacher::codenet_1386a8bdaf81a54a_simple_seed::grounded_direct_v1
 * sample_id: codenet_1386a8bdaf81a54a_simple_seed
 * split: val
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
int maximize_column_score(const int *senbei, const int *status, int r, int c) {
    int ret = 0;
    for (int i = 0; i < c; ++i) {
        int w = 0;
        for (int j = 0; j < r; ++j) {
            if ((*(senbei + j * c + i) ^ status[j]) != 0) {
                ++w;
            }
        }
        if (w > r - w) {
            ret += w;
        } else {
            ret += r - w;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maximize_column_score(const int *senbei, const int *status, int r, int c)
{
    if (r <= 0 || c <= 0) return 0;

    int ret = 0;
    const size_t cc = (size_t)c;

    for (size_t i = 0; i < cc; ) {
        size_t vl = __riscv_vsetvl_e32m1(cc - i);
        vint32m1_t wv = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t s = (int32_t)status[j];
            const int32_t *row = (const int32_t *)(senbei + (ptrdiff_t)j * c + (ptrdiff_t)i);
            vint32m1_t a = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(a, s, vl);
            wv = __riscv_vadd_vx_i32m1_m(m, wv, 1, vl);
        }

        vint32m1_t rwv = __riscv_vrsub_vx_i32m1(wv, (int32_t)r, vl);
        vint32m1_t best = __riscv_vmax_vv_i32m1(wv, rwv, vl);

        vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(best, __riscv_vmv_v_x_i32m1(0, vl), vl);
        ret += __riscv_vmv_x_s_i32m1_i32(sumv);

        i += vl;
    }

    return ret;
}
