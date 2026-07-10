/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5428
 * Dataset record id: teacher::codenet_d8012cf90b5e89ed_simple_seed::grounded_direct_v1
 * sample_id: codenet_d8012cf90b5e89ed_simple_seed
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
void relax_dp_with_tet(int lim, const int *restrict tet, int tet_len, int *restrict dp)
{
    for (int j = 0; j < lim; ++j) {
        int cand = dp[j] + 1;
        for (int i = 1; i < tet_len && j + tet[i] < lim; ++i) {
            int idx = j + tet[i];
            dp[idx] = (dp[idx] > cand) ? cand : dp[idx];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_dp_with_tet(int lim, const int *restrict tet, int tet_len,
                       int *restrict dp)
{
    if (lim <= 0 || tet_len <= 1) return;

    int min_step = lim;
    for (int i = 1; i < tet_len; ++i) {
        int t = tet[i];
        if (t > 0 && t < min_step) min_step = t;
    }
    if (min_step <= 0) min_step = 1;

    for (int base = 0; base < lim; ) {
        size_t avl = (size_t)(lim - base);
        if ((size_t)min_step < avl) avl = (size_t)min_step;

        size_t vl = __riscv_vsetvl_e32m1(avl);
        vint32m1_t vsrc =
            __riscv_vle32_v_i32m1((const int32_t *)(dp + base), vl);
        vsrc = __riscv_vadd_vx_i32m1(vsrc, 1, vl);

        for (int i = 1; i < tet_len; ++i) {
            int offset = tet[i];
            int dest_base = base + offset;
            if ((unsigned)dest_base >= (unsigned)lim) continue;

            size_t maxvl = (size_t)(lim - dest_base);
            size_t vl2 = vl;
            if (vl2 > maxvl) vl2 = maxvl;

            vint32m1_t vdst =
                __riscv_vle32_v_i32m1((const int32_t *)(dp + dest_base), vl2);
            vdst = __riscv_vmin_vv_i32m1(vdst, vsrc, vl2);
            __riscv_vse32_v_i32m1((int32_t *)(dp + dest_base), vdst, vl2);
        }

        base += (int)vl;
    }
}
