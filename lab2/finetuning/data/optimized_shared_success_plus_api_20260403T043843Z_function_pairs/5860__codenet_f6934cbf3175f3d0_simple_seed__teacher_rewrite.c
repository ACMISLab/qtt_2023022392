/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5860
 * Dataset record id: teacher::codenet_f6934cbf3175f3d0_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6934cbf3175f3d0_simple_seed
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
int mark_done_in_min_order(const int *d, int *done, int V) {
    int picked = 0;
    while (1) {
        int v = -1;
        for (int u = 0; u < V; u++) {
            if (!done[u] && (v == -1 || d[u] < d[v])) {
                v = u;
            }
        }
        if (v == -1) break;
        done[v] = 1;
        picked++;
    }
    return picked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_done_in_min_order(const int *d, int *done, int V)
{
    int picked = 0;

    while (1) {
        int best_idx = -1;
        int best_val = 0;

        for (int base = 0; base < V; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(V - base));

            vint32m1_t vdone = __riscv_vle32_v_i32m1((const int32_t *)(done + base), vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + base), vl);

            vbool32_t mask_not_done = __riscv_vmseq_vx_i32m1_b32(vdone, 0, vl);
            vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
            vint32m1_t v_sel = __riscv_vmerge_vvm_i32m1(v_inf, vd, mask_not_done, vl);

            vint32m1_t v_min = __riscv_vredmin_vs_i32m1_i32m1(v_sel, v_inf, vl);
            int32_t minval;
            __riscv_vse32_v_i32m1(&minval, v_min, 1);

            if (minval != 0x7fffffff) {
                vbool32_t mask_eq = __riscv_vmseq_vx_i32m1_b32(vd, minval, vl);
                vbool32_t mask_pick = __riscv_vmand_mm_b32(mask_not_done, mask_eq, vl);
                long idx_in_vec = __riscv_vfirst_m_b32(mask_pick, vl);
                if (idx_in_vec >= 0) {
                    int idx = base + (int)idx_in_vec;
                    if (best_idx == -1 || minval < best_val) {
                        best_idx = idx;
                        best_val = minval;
                    }
                }
            }

            base += (int)vl;
        }

        if (best_idx == -1) break;
        done[best_idx] = 1;
        picked++;
    }

    return picked;
}
