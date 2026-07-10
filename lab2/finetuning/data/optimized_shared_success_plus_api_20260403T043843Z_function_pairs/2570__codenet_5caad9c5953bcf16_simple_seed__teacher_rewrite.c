/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2570
 * Dataset record id: teacher::codenet_5caad9c5953bcf16_simple_seed::grounded_direct_v1
 * sample_id: codenet_5caad9c5953bcf16_simple_seed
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
void simple_seed_dp(const int *restrict v, int v_len, int N, int *restrict arr) {
    arr[0] = 0;
    for (int k = 0; k < v_len; ++k) {
        int vi = v[k];
        for (int i = 0; i < N; ++i) {
            if (i - vi >= 0 && arr[i - vi] != 1000) {
                int candidate = arr[i - vi] + 1;
                arr[i] = (arr[i] < candidate) ? arr[i] : candidate;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp(const int *restrict v, int v_len, int N, int *restrict arr)
{
    arr[0] = 0;

    for (int k = 0; k < v_len; ++k) {
        int vi = v[k];

        if (vi > 0 && vi < N) {
            for (int base = vi; base < N; base += vi) {
                int active = N - base;
                if (active > vi) {
                    active = vi;
                }

                for (int r = 0; r < active; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(active - r));

                    const int idx_prev = base - vi + r;
                    const int idx_cur = base + r;

                    vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(arr + idx_prev), vl);
                    vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(arr + idx_cur), vl);
                    vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vprev, 1000, vl);
                    vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
                    vint32m1_t vmin = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
                    vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vcur, vmin, m, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(arr + idx_cur), vout, vl);

                    r += (int)vl;
                }
            }
        } else {
            for (int i = 0; i < N; ++i) {
                if (i - vi >= 0 && arr[i - vi] != 1000) {
                    int candidate = arr[i - vi] + 1;
                    arr[i] = (arr[i] < candidate) ? arr[i] : candidate;
                }
            }
        }
    }
}
