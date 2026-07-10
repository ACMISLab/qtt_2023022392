/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6300
 * Dataset record id: teacher::codenet_1768bf594e4f1b53_simple_seed::skeleton_first_v1
 * sample_id: codenet_1768bf594e4f1b53_simple_seed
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
int update_min_mismatch(const int *maps, const int *row, int r, int c, int ans) {
    int sun = 0;
    for (int j = 0; j < c; ++j) {
        int s = 0;
        for (int k = 0; k < r; ++k) {
            s += (maps[k * c + j] ^ row[k]);
        }
        sun += (s < (r - s)) ? s : (r - s);
        if (sun > ans) {
            break;
        }
    }
    return (sun < ans) ? sun : ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_min_mismatch(const int *maps, const int *row, int r, int c, int ans)
{
    int64_t sun = 0;

    const int32_t *maps32 = (const int32_t *)maps;
    const int32_t *row32 = (const int32_t *)row;

    int j = 0;
    while (j < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int k = 0; k < r; ++k) {
            const int32_t *base = maps32 + (size_t)k * (size_t)c + (size_t)j;
            vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vxor_vx_i32m1(v, row32[k], vl), vl);
        }

        vint32m1_t vrs = __riscv_vrsub_vx_i32m1(vsum, r, vl);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(vsum, vrs, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmin, vzero, vl);
        sun += (int64_t)__riscv_vmv_x_s_i32m1_i32(vred);
        if (sun > (int64_t)ans) {
            return ans;
        }

        j += (int)vl;
    }

    return (sun < (int64_t)ans) ? (int)sun : ans;
}
